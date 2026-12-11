# Qwen4 DFlash2

通过 `--draft` 选择 Qwen4-35B-A3B 的 DFlash2 草稿。未指定外部草稿时，目标模型的内置 MTP 保持可用。使用外部草稿会跳过目标模型不用的 MTP 张量及其 CPU/GPU 预算；embedding 和输出 head 仍与目标共享。

## 转换与使用

转换器读取本地 `config.json` 和 `model.safetensors`，需要 Python、NumPy 和 llama.cpp 的 `gguf-py`。默认投影格式为 Q8_0；`--quant bf16` 逐位保留原始 BF16 投影，`--quant f16` 转为 FP16。norm 和卷积权重扩展为 F32，selector codebook 保留 BF16。

```sh
python3 tools/convert_dflash2.py /path/to/DFlash2 /path/to/dflash2-bf16.gguf \
  --gguf-python /path/to/llama.cpp/gguf-py --quant bf16

SLAVE_DFLASH_MPP=1 \
SLAVE_DFLASH_AF4=1 \
SLAVE_DFLASH_AF4_CONTEXT=1 \
SLAVE_DFLASH_AF4_ONLY=1 \
SLAVE_DFLASH_AF4_RESIDENCY=1 \
SLAVE_DFLASH_RING_ATTN=1 \
SLAVE_DFLASH_LIVE_ROWS=1 \
SLAVE_DFLASH_ASYNC_COMMIT=1 \
SLAVE_DFLASH_COMMIT_BATCH=1 \
SLAVE_DFLASH_COST_WARM_ONLY=1 \
./build/slave-cli generate \
  --model /path/to/Qwen4-35B-A3B.gguf \
  --draft /path/to/dflash2-bf16.gguf --dflash-strategy tree \
  --prompt '请计算 1+1，并简短解释。' --chat \
  --draft-tokens 7 --tokens 256 --ctx 550 --ubatch 2048
```

模型分片时，`--model` 指向第一片。转换器拒绝覆盖已有输出，在发布 GGUF 前检查张量范围和 128 字节对齐。引擎检查转换版本、词表、目标架构、特征层和草稿维度。

`--dflash-strategy tree|linear` 选择投机策略，默认 `tree`，不再读取 `SLAVE_DFLASH_TREE`。`linear` 使用线性验证，`--draft-tokens` 可选择 1—7 个提案。`tree` 固定并行生成 7 个位置的候选，自适应选择最多 8 行目标验证（含 anchor）；接近上下文或输出上限时回到线性验证。MTP 不受此参数影响。

上述环境变量仍控制草稿执行优化，不包含所有目标模型和专家缓存优化。选择树策略本身不会自动开启这些优化。完整作用与适用范围见 [环境变量说明](dflash-environment.md)。

C++ Session 调用者通过 `GenerationOptions::dflash_strategy` 选择 `DFlashStrategy::Tree` 或 `Linear`，默认 Tree。此次保持已有 C API 结构体和按值返回的默认选项函数 ABI 不变；已有 C API 入口保持原来的线性默认行为。桌面测试驱动使用 C++ Session，支持同一策略参数。

## 草稿与目标验证

- 捕获目标层 19/23/27/31/35 的下一层 HC attention mix，经上下文投影和两 tap 分组卷积作为草稿条件特征。
- 草稿 KV 使用 2048 位循环缓存。专用 attention 直接读取 ring，按每行位置应用滑动窗口边界，省去每轮拼接历史 KV。
- BF16 草稿投影可在加载时转换为 AF4G64 planes；MPP 矩阵内核在多行之间复用权重读取，不改写原始 GGUF。AF4-only/residency 选项在替代权重可用时释放原始 GPU 投影；硬件能力检查保留通用执行回退。
- selector 计算逐位置 top-16、前驱/后继码本评分并构建 best-first 树，可合并 lookup 提案。验收标签更新概率校准，实测轮耗时决定验证行数预算。
- `SLAVE_DFLASH_COST_WARM_ONLY` 排除新 GGML 图首次构建的耗时样本，但仍让这些已完成轮次推进探索计数。
- 目标 attention 使用分支掩码和深度位置；GDN 与卷积保留分支状态记录。commit 选择接受路径，更新 KV、循环状态和草稿特征。小批量上下文注入及可选的批量提交依赖同一后端的队列顺序。
- 草稿 head 检查最近 64 个 token：都在词表子集时，只计算 `[0,148288)` 和 `[248000,248320)`，否则使用完整 248320 列。候选映射回原始 token ID，目标验证始终使用完整词表。`--draft-full-vocab` 可关闭子集选择。

移植来源、许可与适配说明见 [splash/ORIGIN.md](../src/graph/splash/ORIGIN.md)，随代码保留 Apache-2.0 声明。

## 内存与支持范围

`--memory-report` 在加载、Prefill 和 Decode 阶段输出 `SLAVE_MEMORY`，包含 Metal 已分配字节数、观察到的峰值及跳过的内置 MTP 字节数。Metal 分配包含映射权重，不等于精确物理驻留量。预算监控应同时记录 Metal 分配、进程 footprint、系统内存压力和 swap。

树模式目前需要 Metal、GPU KV 和内部专家放置，不支持 SSD KV 存储，以及 `host_kv`、`place` 或仅能处理前缀的 `keep` 回调。CPU/CUDA 或这些不兼容配置应显式使用 `--dflash-strategy linear`；不会静默切换策略。专家和 NGram 卸载与 SSD KV 是不同功能。目标状态布局和精度仍遵循 Slave，因此采用相同投机策略不意味着与 Splash 的候选、接受长度或吞吐完全一致。
