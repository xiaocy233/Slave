# Qwen4 DFlash2

通过 `--draft` 选择 Qwen4-35B-A3B 的 DFlash2 草稿。未指定外部草稿时，目标模型的内置 MTP 保持可用。使用外部草稿会跳过目标模型不用的 MTP 张量及其 CPU/GPU 预算；embedding 和输出 head 仍与目标共享。

## 转换与使用

转换器读取本地 `config.json` 和 `model.safetensors`，需要 Python、NumPy 和 llama.cpp 的 `gguf-py`。默认投影格式为 Q8_0；`--quant bf16` 逐位保留原始 BF16 投影，`--quant f16` 转为 FP16。norm 和卷积权重扩展为 F32，selector codebook 保留 BF16。

```sh
python3 tools/convert_dflash2.py /path/to/DFlash2 /path/to/dflash2-bf16.gguf \
  --gguf-python /path/to/llama.cpp/gguf-py --quant bf16

./build/qwenedge-cli generate \
  --model /path/to/Qwen4-35B-A3B.gguf \
  --draft /path/to/dflash2-bf16.gguf --dflash-strategy tree \
  --prompt '请计算 1+1，并简短解释。' --chat \
  --draft-tokens 7 --tokens 256 --ctx 550 --ubatch 2048
```

模型分片时，`--model` 指向第一片。转换器拒绝覆盖已有输出，在发布 GGUF 前检查张量范围和 128 字节对齐。引擎检查转换版本、词表、目标架构、特征层和草稿维度。

CUDA 可在转换时指定 `--quant af4`，把原始 BF16 投影按每 64 个权重一组打包为 32 字节的 4 位编码和 4 字节的 BF16 缩放、偏置。该文件使用 QwenEdge 转换版本 2，要求 CUDA 和 GPU 上的草稿投影。Metal 的运行时 AF4 转换仍使用 BF16 文件。AF4 会改变数值和草稿序列，建议用单独的文件名保留原版。

`--dflash-strategy tree|linear` 选择投机策略。CLI 在 Metal GPU 上常驻 KV 时默认使用 `tree`，启用 [SSD KV](metal-ssd-kv.md) 时使用 `linear`。CUDA 和 CPU 默认使用 `linear`。线性验证可用 `--draft-tokens` 选择 1—7 个提案，用 `--draft-min-p` 设置累计置信度截断阈值，设为 0 时关闭截断。MTP 不受此策略参数影响。

树模式使用 `--draft-tokens N` 同时设置草稿位置数和候选节点上限，N 取 1 到 7。每轮并行计算 N 个位置，按得分扩展至多 N 个节点，再将整棵树和根节点一起交给目标模型。候选可能位于不同分支，实际接受长度取决于命中的路径。`--draft-min-p` 只在线性模式下生效。

例如 `--dflash-strategy tree --draft-tokens 4` 最多验证 4 个候选，加上根节点共 5 行。改成 `--draft-tokens 5` 则最多验证 6 行。接近输出上限时按剩余可提案数缩小草稿计算。遇到停止词或没有更多有效候选时，实际节点数也可能更少。

CUDA 线性投机的配置示例为 `--draft-tokens 7 --draft-min-p 0.57 --mtp-vocab-tiles 512 --ubatch 2048`。CUDA 可用动态分块缩小草稿词表。DFlash2 不接受用 `--mtp-vocab-tiles 0` 或覆盖整个词表的分块数强制全词表。详见 [CUDA 性能策略](automatic-performance-policy.md)。

兼容的 Metal 草稿默认启用 AF4（含上下文投影）、MPP、特征打包、ring attention 和驻留优化。专家缓存、调度及目标模型优化也已内置，QSA KV 格式由 `--kv-q8 0|1` 单独选择；完整适用条件见 [默认优化说明](dflash-environment.md)。线性路径不再逐轮自适应切换 3/7 提案；未指定宽度时，仅在初始化阶段按内存条件选择默认值。

C++ Session 的 `GenerationOptions::dflash_strategy` 默认为 `DFlashStrategy::Default`，按 CLI 相同的后端规则选择。调用方也可指定 `Tree` 或 `Linear`。已有 C API 的 ABI 和线性默认行为保持不变。

## 草稿与目标验证

- 捕获目标层 19/23/27/31/35 的下一层 HC attention mix，经上下文投影和两 tap 分组卷积作为草稿条件特征。
- 草稿 attention 按各行位置独立应用 2048 个位置的滑动窗口，包含当前行。底层环形缓存可额外预留回滚空间。Metal 专用 attention 直接读取 ring，CUDA 路径收集历史 KV 后按行应用掩码。
- Metal 在支持相应 kernel 且草稿全层放在 GPU 时，将兼容的 BF16 草稿及上下文投影转换为 AF4G64 planes。MPP 矩阵内核在多行之间复用权重读取，原始 GGUF 保持不变。
- CUDA 树模式在设备上求候选和转移分数，再由主机进行单请求贪心扩树。目标按树深度使用位置编码，注意力只允许查看历史和祖先。卷积和 GDN 按父节点读取状态。提交时沿接受路径整理 KV、循环状态、特征及动态词表分块。开启动态词表时，只有已提交行的分数参与下一轮分块选择。
- selector 计算逐位置 top-16、前驱和后继码本评分并构建 best-first 树，可合并 lookup 提案。历史接受情况只用于候选排序，整棵树按前序排列后验证。
- 同一 C++ Session 内连续调用 `append()` 会沿用历史匹配索引和两组候选接受率统计。首次进入树验证时创建索引，此后只补入新提示和已提交的输出。被拒的候选不会写入索引。`Session::reset()` 释放索引，将草稿候选和历史匹配候选的接受率都恢复到新会话的初始值，防止上次对话影响新对话的选树。
- 目标 attention 使用分支掩码和深度位置；GDN 默认使用 TAPE，自动应用兼容的门控/归一化、状态流水和卷积融合；进入 chunked Prefill 前恢复待提交记录。commit 选择接受路径，更新 KV、循环状态和草稿特征。小批量树提交默认按同一 GPU 队列异步排队；共享 GPU 状态缓冲区内的独立字段默认批量提交，其他存储保留逐字段路径。
- Metal 和 CPU 的草稿 head 可根据最近 64 个 token 使用静态词表子集。都在子集内时，只计算 `[0,148288)` 和 `[248000,248320)`，否则使用完整 248320 列。候选映射回原始 token ID，目标验证始终使用完整词表。

## 内存与支持范围

`--memory-report` 在加载、Prefill 和 Decode 阶段输出 `QWENEDGE_MEMORY`，包含 Metal 已分配字节数、观察到的峰值及跳过的内置 MTP 字节数。Metal 分配包含映射权重，不等于精确物理驻留量。预算监控应同时记录 Metal 分配、进程 footprint、系统内存压力和 swap。

树模式需要 CUDA 或 Metal 和内部专家放置。仅 Metal FP16 QSA 快速路径支持显式启用 SSD 树验证，其他树模式要求 GPU 常驻 KV。CUDA 还要求 Qwen4 的紧凑 GDN 状态和受支持的 PLE 卷积形状。使用 CPU、`host_kv`、`place` 或仅处理前缀的 `keep` 回调时应选择 `--dflash-strategy linear`。专家和 NGram 卸载与 SSD KV 是不同功能。分支布局、验证宽度、专家分流和量化精度可能影响浮点结果，输出不保证与线性策略逐 token 一致。

### QSA KV format

`--kv-q8 0` (default) stores and reads FP16 QSA KV. `--kv-q8 1` stores only
INT8 K/V with separate FP32 scales per token/head, including chunked Prefill,
Decode, MTP seed and tree commit. This does not change draft weight precision
or DFlash's own ring attention. Q8 requires CUDA or Metal QSA (head dimension
256, GQA 8), without CPU KV placement or QSA KV SSD offload. Metal reads
Q8 directly. CUDA unpacks one temporary FP16 attention window at a time,
reusing the graph workspace across layers.

On Metal, resident Q8 can share streamed experts across physical Prefill
chunks. The scheduler keeps each chunk's original attention window,
including groups that cross from dense to sparse QSA. Each feature tap
copies its part of the group's suffix into the existing buffer. When a
physical chunk holds fewer rows than the draft needs, the scheduler limits
the group so that all required rows are injected before the buffer is reused.
The draft and target keep their usual Q8-session Decode paths.
