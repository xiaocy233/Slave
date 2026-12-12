# Qwen4 DFlash2

通过 `--draft` 选择 Qwen4-35B-A3B 的 DFlash2 草稿。未指定外部草稿时，目标模型的内置 MTP 保持可用。使用外部草稿会跳过目标模型不用的 MTP 张量及其 CPU/GPU 预算；embedding 和输出 head 仍与目标共享。

## 转换与使用

转换器读取本地 `config.json` 和 `model.safetensors`，需要 Python、NumPy 和 llama.cpp 的 `gguf-py`。默认投影格式为 Q8_0；`--quant bf16` 逐位保留原始 BF16 投影，`--quant f16` 转为 FP16。norm 和卷积权重扩展为 F32，selector codebook 保留 BF16。

```sh
python3 tools/convert_dflash2.py /path/to/DFlash2 /path/to/dflash2-bf16.gguf \
  --gguf-python /path/to/llama.cpp/gguf-py --quant bf16

./build/slave-cli generate \
  --model /path/to/Qwen4-35B-A3B.gguf \
  --draft /path/to/dflash2-bf16.gguf --dflash-strategy tree \
  --prompt '请计算 1+1，并简短解释。' --chat \
  --draft-tokens 7 --tokens 256 --ctx 550 --ubatch 2048
```

模型分片时，`--model` 指向第一片。转换器拒绝覆盖已有输出，在发布 GGUF 前检查张量范围和 128 字节对齐。引擎检查转换版本、词表、目标架构、特征层和草稿维度。

`--dflash-strategy tree|linear` 选择投机策略。CLI 在 Metal GPU 上默认使用 `tree`，在 CUDA 和 CPU 上默认使用 `linear`。线性验证可用 `--draft-tokens` 选择 1—7 个提案，用 `--draft-min-p` 设置累计置信度截断阈值，设为 0 时关闭截断。树验证固定并行生成 7 个位置的候选，自适应选择最多 8 行目标验证（含 anchor）。接近上下文或输出上限时回到线性验证。MTP 不受此策略参数影响。

CUDA 线性投机的配置示例为 `--draft-tokens 7 --draft-min-p 0.57 --mtp-vocab-tiles 512 --ubatch 2048`。CUDA 可用动态分块缩小草稿词表，`--draft-full-vocab` 会禁用草稿词表缩减。详见 [CUDA 性能策略](automatic-performance-policy.md)。

兼容的 Metal 草稿默认启用 AF4（含上下文投影）、MPP、特征打包、ring attention 和驻留优化。专家缓存、调度及目标模型优化也已内置，QSA KV 格式由 `--kv-q8 0|1` 单独选择；完整适用条件见 [默认优化说明](dflash-environment.md)。线性路径不再逐轮自适应切换 3/7 提案；未指定宽度时，仅在初始化阶段按内存条件选择默认值。

C++ Session 的 `GenerationOptions::dflash_strategy` 默认为 `DFlashStrategy::Default`，按 CLI 相同的后端规则选择。调用方也可指定 `Tree` 或 `Linear`。已有 C API 的 ABI 和线性默认行为保持不变。

## 草稿与目标验证

- 捕获目标层 19/23/27/31/35 的下一层 HC attention mix，经上下文投影和两 tap 分组卷积作为草稿条件特征。
- 草稿 attention 按各行位置独立应用 2048 个位置的滑动窗口，包含当前行。底层环形缓存可额外预留回滚空间。Metal 专用 attention 直接读取 ring，CUDA 路径收集历史 KV 后按行应用掩码。
- 在支持相应 kernel 且草稿全层放在 GPU 时，兼容的 BF16 草稿及上下文投影默认转换为 AF4G64 planes；MPP 矩阵内核在多行之间复用权重读取，不改写原始 GGUF。被替代的原始 BF16 投影不上传 GPU；不适用的格式、放置或硬件保留原始路径。
- selector 计算逐位置 top-16、前驱/后继码本评分并构建 best-first 树，可合并 lookup 提案。验收标签更新概率校准，实测轮耗时决定验证行数预算。
- 树验证在有效行不足 8 时自动裁掉占位行，达到 8 行时保留原路径；当前物理验证容量上限为 8 行。
- 树成本拟合默认排除新 GGML 图首次构建的耗时样本，但仍让这些已完成轮次推进探索计数。
- 目标 attention 使用分支掩码和深度位置；GDN 默认使用 TAPE，自动应用兼容的门控/归一化、状态流水和卷积融合；进入 chunked Prefill 前恢复待提交记录。TRANSFORM kernel 保留但不选择。commit 选择接受路径，更新 KV、循环状态和草稿特征。小批量树提交默认按同一 GPU 队列异步排队；共享 GPU 状态缓冲区内的独立字段默认批量提交，其他存储保留逐字段路径。
- Metal 和 CPU 的草稿 head 可根据最近 64 个 token 使用静态词表子集。都在子集内时，只计算 `[0,148288)` 和 `[248000,248320)`，否则使用完整 248320 列。候选映射回原始 token ID，目标验证始终使用完整词表。`--draft-full-vocab` 可关闭子集选择。

移植来源、许可与适配说明见 [splash/ORIGIN.md](../src/graph/splash/ORIGIN.md)，随代码保留 Apache-2.0 声明。

## 内存与支持范围

`--memory-report` 在加载、Prefill 和 Decode 阶段输出 `SLAVE_MEMORY`，包含 Metal 已分配字节数、观察到的峰值及跳过的内置 MTP 字节数。Metal 分配包含映射权重，不等于精确物理驻留量。预算监控应同时记录 Metal 分配、进程 footprint、系统内存压力和 swap。

树模式目前需要 Metal、GPU KV 和内部专家放置，不支持 SSD KV 存储，以及 `host_kv`、`place` 或仅能处理前缀的 `keep` 回调。CPU/CUDA 上显式请求树模式会报错。Metal 上使用上述不兼容配置时应显式指定 `--dflash-strategy linear`。专家和 NGram 卸载与 SSD KV 是不同功能。目标状态布局和精度仍遵循 Slave，因此采用相同投机策略不意味着与 Splash 的候选、接受长度或吞吐完全一致。

### QSA KV format

`--kv-q8 0` (default) stores and reads FP16 QSA KV. `--kv-q8 1` stores only
INT8 K/V with separate FP32 scales per token/head, including chunked Prefill,
Decode, MTP seed and tree commit. This does not change draft weight precision
or DFlash's own ring attention. Q8 currently requires Metal QSA (head dimension
256, GQA 8), without CPU KV placement or QSA KV SSD offload.
