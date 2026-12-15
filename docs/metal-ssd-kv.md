# Metal 上的 SSD KV

指定 `--kv-ssd-dir` 才会创建 SSD 归档、共享事件、轮转缓冲和 I/O 工作线程。Qwen4 FP16 QSA 在常驻和卸载时共用分组调度、索引、注意力、专家及 DFlash2 内核。常驻模式直接读写分开的 K、V 张量，保留原有 DFlash2 默认策略。

## 支持范围

| 模型 | Prefill | Decode |
|---|---|---|
| Qwen4-35B-A3B，FP16 QSA | 按层轮转，首块可走稠密前缀，长前缀复用稀疏注意力 | 选块后从热槽和文件取数。支持主模型单独推理和 DFlash2 线性或树形验证 |
| Qwen3.5、Qwen3.5 MoE，FP16 全注意力与 GDN 混合 | 全注意力层轮转，GDN 保留递归状态 | 限主模型单独推理，每层仍读全部可见历史。只在 Qwen3.5-0.8B 上做过模型对照 |

QSA 快速路径要求头宽 256、GQA 8、索引维度 128、预算 2048、压缩比 4。混合模型要求全注意力头宽 256、KV 头数为偶数。均要求 Metal 设备和默认的内部层放置。滑动窗口、Q8 SSD 尚未接入。MTP 使用原有执行路径。

## 使用示例

以下命令将主模型的常驻 KV 热缓存限制在 502 MiB，另外为 DFlash2 的环形 KV 预留 10 MiB。

```sh
./build-kv/qwenedge-cli generate \
  --model /path/to/target-00001-of-00002.gguf \
  --draft /path/to/qwenedge-dflash2-bf16-v1.gguf \
  --draft-tokens 4 --dflash-strategy tree --greedy 1 \
  --prompt-file /path/to/prompt.txt --chat --reasoning-effort high \
  --ctx 209920 --ubatch 4096 --tokens 1024 \
  --kv-ssd-dir /path/to/cache --kv-q8 0 --kv-host-mb 502 --kv-gpu-mb 10 \
  --available-memory-gib 13.97 --memory-report
```

`--available-memory-gib` 设置引擎的规划预算，13.97 GiB 约为十进制的 15 GB。主模型热缓存按层和四行页向下取整。未完成的尾页会占用部分配额。索引、验证临时槽、预取与写回队列、计算图、两块轮转区和专家权重另占内存。即使关闭热缓存，尾页和当前计算的工作区仍需保留。

Qwen3.5 混合模型请去掉 `--draft` 和 `--dflash-strategy`，使用 `--draft-tokens 0 --ubatch 2048`。全注意力层访问完整前缀，文件读取量随上下文增长。

## Prefill

[分组配置](../src/runtime/session_setup.cpp)根据输入长度、图工作区、模型状态和专家预算选择每组块数。Qwen4 的 4096 行分块在首组使用 2048 行的物理块，后续一组最多有 4 个 4096 行块。DFlash2 只保留草稿窗口所需的尾部特征。若最后一块不够长，会从前一块补齐。

[分组计算图](../src/graph/metal_ssd.cpp)在每层内按位置依次处理各块，再进入下一层。常驻模式直接访问每层的 K 和 V。SSD 模式用两个共享缓冲交替服务不同层，历史数据只需为整组读取一次。Metal 共享事件协调工作线程和 GPU，保证读取完毕后再使用缓冲、写回接管新行后再复用缓冲。

[专家缓存](../src/offload/metal_experts.cpp)在同层各块之间复用暂存权重。符合条件的末组使用最后 256 个有效输入的路由频次预热 Decode 专家。自动规划会给 KV 文件缓存留出空间，手动指定专家槽数时不会自动扩容。

## Decode

[QSA](../src/graph/qsa.cpp)每行最多选择 512 个四行块，另有未满四行的尾部。当热槽能容纳整个窗口时，GPU 按原位置访问 K/V。其他情况下，[工作线程](../src/offload/metal_kv_store.inc)合并各验证行重复选择的页，保护命中槽，合并地址连续的读取，并按原顺序将逻辑页映射到物理槽。轮转过程中只把已接受的行提交到归档。

SSD KV 默认使用线性验证。显式指定 `--dflash-strategy tree` 时，同深度的兄弟节点使用相同的旋转位置编码和独立的物理行。验证结束后按根到叶的接受路径压紧 K/V 和递归状态。会话重置行为见 [DFlash2](dflash2-qwen4.md)。

主模型使用 FP16 K/V。两种验证策略的候选集合和计算分组可能不同，输出不保证跨策略逐个 token 一致。
