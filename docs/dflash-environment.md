# DFlash 的 CUDA 与 Metal 优化

投机策略由 `--dflash-strategy tree|linear` 选择。CLI 在 Metal GPU 上默认使用 `tree`，在 CUDA 和 CPU 上默认使用 `linear`。QSA KV 格式默认为 FP16，CUDA 和 Metal 支持通过 `--kv-q8 1` 启用 Q8。本文记录 CLI 配置、内置优化及适用条件。

树模式通过 `--draft-tokens N` 指定 1 到 7 个草稿位置，每轮最多选取 N 个候选。目标验证所有选中的节点及根节点，不按耗时或概率裁剪。支持的小批量 GPU 状态提交会异步排队，同一 GPU 缓冲区中的独立字段可以批量提交。

这些优化并非全部树投机专用，仍按模型类型、量化格式、行数和硬件能力选择。默认启用不代表每个场景都能命中或加速，当前实现主要位于 Metal 后端。

## CUDA

- 使用 `--dflash-strategy tree --draft-tokens 4` 时，最多计算 4 个草稿位置，目标最多验证 5 行（含根节点）。已接受路径决定提交的状态和下一轮的动态词表。
- 线性 DFlash2 在上下文充足、没有外部截断回调且已有对应计算图时，输出尾部复用因果草稿图，只提交剩余长度允许的候选。内核校准在同一流中交错排队，最后一次同步后读取各样本的计时。
- 在满足形状和共享专家条件时，HC 前馈混合会同时生成浮点激活与 Q8 激活。专家缓存调度使用块内归约统计未命中数与可替换槽数，完全命中时跳过换入排序和同步。
- CUDA AF4 需要单独转换，格式及用法见 [Qwen4 DFlash2](dflash2-qwen4.md)。默认转换格式保持 Q8_0。

## Metal 的树分支状态与草稿路径

树 GDN 默认使用 TAPE：保留原始 K/V、衰减和 beta 记录，在需要时物化已接受状态。门控与归一化、状态读取流水、树卷积 Q/K 归一化和卷积融合均自动使用，仍检查张量形状与存储条件。树会话进入 chunked Prefill 前会恢复待提交的 TAPE 记录；普通 MTP/线性会话不因此额外执行恢复步骤。TRANSFORM kernel 源码保留，但运行时不创建或选择其 pipeline。

DFlash2 的 Metal 草稿计算默认包含以下功能；树与线性策略均按适用条件使用：

- 支持相应矩阵 kernel、且草稿全层放在 GPU 时，将兼容的 BF16 投影转换为 AF4G64，包括上下文特征投影及 context K/V。原始 GGUF 不改写；AF4 会改变计算精度。
- 已被 AF4 替代的原始 BF16 投影不再上传 GPU，量化后回收不用的文件映射页。其他源格式、部分 GPU 放置或硬件不支持时保留原始权重路径。
- AF4 权重可用时优先使用；其余符合条件的 BF16 少行投影使用 MPP 矩阵 kernel。
- 大批量上下文投影使用 64 行块复用读取，并融合兼容的特征 gather/拼接与 BF16 打包。
- 8 行草稿直接读取 ring KV，并复用联合 QKV 的行跨度，减少拼接和复制；其他形状保留通用 attention。
- 树 proposal/verify/commit 和小批量 DFlash2 Inject 保持较大的图窗口，避免跨桶反复重建。
- DFlash2 配 Qwen4 HC 目标时延迟收缩专家池。

未指定提案数时，在初始化阶段选择默认宽度。显式指定的 `--draft-tokens` 优先。树模式的概率校准仅影响分支排序。

入口：[推理循环](../src/runtime/generate.cpp)、[草稿网络及树提交](../src/graph/dflash.cpp)、[图构建](../src/graph/graph.cpp)、[权重准备](../src/model/model.cpp)、[kernel 条件](../src/backend/metal/round.cpp)、[kernel 选择](../src/backend/metal/encode.mm)。

## 内置的专家缓存、读取和调度

专家优化按以下默认行为运行：

- DFlash2 Decode 且 CPU 专家额度为 0 时使用 ARC 回收专家槽，保护在途和本轮专家。
- Decode 默认按系统页对齐读取。非对齐直接读取的实现保留但关闭；已对齐的直接读取和读取失败时的完整读回退仍保留。
- 支持的格式、维度和 Metal MPP 设备默认使用无损 planes；其他配置使用原生专家布局。缓存目录固定为模型文件所在目录的 `.slave-expert-planes-v1`。复用有效缓存，缺失或过期时分片生成；通过锁和临时文件原子发布，原 GGUF 保持不变，CPU 专家计算读取原格式。
- 专家池扩容默认使用页面 remap；移除全任务并行 remap 阶段，保留有界的每次两个矩阵处理及失败时的复制回退。
- 直接专家路径和命中计算/缺失读取重叠覆盖 1–8 行，共用去重逻辑；独立的 8 行去重分支已移除。
- 默认启用直接输入、任务合并、间接 dispatch、分组中间结果、列拆分、专化 kernel 和成对行读取流水。格式、形状、缓冲区及 kernel 可用性检查保留。
- 原生量化专家 gate/up 与 down 的 lane 数固定为 **8**。planes kernel 保持自己的线程组织。
- 小批量专家交接使用 HostStep，在 CPU 发布数据后提交消费者 command buffer。旧的独立拆分/等待调度路径已删除；HostStep 需要的有界等待内核、发布计数和通用事件回退保留。

入口：[专家缓存与 I/O](../src/offload/metal_experts.cpp)、[planes 缓存准备](../src/model/expert_planes.cpp)、[任务组织](../src/backend/metal/round.cpp)、[线程布局](../src/backend/metal/gate_up.hpp)、[提交交接](../src/backend/metal/device.inc)。

## 内置的目标模型、HC、QSA 和 Prefill 路径

以下功能默认启用，同时适用于符合条件的树、线性、MTP 或无草稿路径：

- 支持相应 Metal kernel 时，输出 head、联合 QKV/gate、attention/SSM 输出、query 和 HC up/down/inject 的兼容 Q8_0/Q6_K 权重默认转换为无损 planes。仍保留投影种类、类型、维度和设备检查，硬件不支持时加载原始 GPU 权重。
- 小批量 HC 生成 FP32 结果时附带 BF16 打包，复用到后续矩阵计算；HC down 使用四路 K 分块，并在兼容的归约中融合激活等收尾操作。专家输出合并与 HC 后续处理按形状连接。
- 目标验证中的 indexer query（至少 3 行）、PLE key/value（8 行）及 router（至少 3 行）默认尝试保持 FP32 激活的矩阵路径，不适用时使用通用投影。
- 稀疏 attention 在 GQA 比例为 8 的适用分支中共享 KV 读取；小批量分组 Decode 同时适用于受支持的 FP16 和 Q8 KV。Q8 路径自动使用紧凑的 split/reduce 中间结果。
- 驻留 HC Prefill 按实际 attention 分块估算图节点容量；PLE/NGram I/O 使用动态工作领取粒度，让读取任务更均衡。
- 使用外部草稿、跳过内置 MTP、且 embedding 与 head 分离的 HC 目标，将 embedding 留在主机映射，只上传选中行。普通内置 MTP 不满足这一入口条件。

入口：[权重放置与 I/O](../src/model/model.cpp)、[目标图与 attention](../src/graph/graph.cpp)、[HC/专家连接](../src/graph/qwen4.cpp)、[小批量 kernel 条件](../src/backend/metal/round.cpp)。

## QSA KV 格式

使用 CLI `--kv-q8 0|1`，默认 `0`。此配置与投机策略和草稿权重精度独立，适用于目标与 MTP 的 QSA 层。

| 参数 | 存储和计算路径 |
|---|---|
| `0` | 仅 FP16 K/V；Prefill 和 Decode 读取 FP16，不生成临时 Q8 KV。 |
| `1` | 仅 INT8 K/V，每 token/head 的 K、V 各配一个 FP32 scale；Metal 直接读取 Q8，CUDA 按层临时解量化当前窗口供注意力计算。 |

Q8 模式不保留常驻的 FP16 QSA KV 副本。扩容与树提交同时搬运量化值和比例因子。QSA 索引特征、GDN 状态、DFlash 自身的 ring attention 不属于此开关。
Q8 支持 CUDA 和 Metal，要求 head dimension 256、GQA 8。纯 CPU、CPU KV 放置和 QSA KV SSD 组合会明确报错。NGram SSD 卸载不受影响。
