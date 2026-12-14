# Slave

Slave 是面向单用户、单序列的 Qwen GGUF 推理框架。C++20 执行器支持 DFlash 和 MTP 投机解码、CPU 专家计算、分层 KV 放置，以及 CUDA Graph 和 Metal 间接命令缓冲区重放。提供命令行和可复用的 C 会话接口，运行时无需 Python 或 PyTorch。

## 源码目录

| 目录 | 职责 |
|---|---|
| [cli/](cli/) | 命令行入口、参数解析、GGUF 检查和流式输出 |
| [tools/](tools/) | `slave-autotune`（`硬件感知调优`）独立工具入口与启动脚本 |
| [include/slave/](include/slave/) | 面向调用方的 C 接口、配置与回调 |
| [src/runtime/](src/runtime/) | C 接口实现、单用户会话、预填与生成循环、投机接受和回滚决策 |
| [src/model/](src/model/) | GGUF 权重映射、架构与形状解析、分词和聊天模板 |
| [src/graph/](src/graph/) | 目标与草稿计算图、KV 与递归状态、计划缓存与 GPU 命令重放 |
| [src/offload/](src/offload/) | 专家槽位与路由、图内 CPU 任务分派和 GPU 汇合 |
| [src/backend/cpu/](src/backend/cpu/) | CPU 专家线程池、权重打包和量化计算 |
| [src/backend/metal/](src/backend/metal/) | Apple GPU 投机、量化专家和 GDN 算子，间接命令重放与共享事件 |
| [src/backend/cuda/](src/backend/cuda/) | CUDA 算子注册、GDN 与投机算子。`linear/` 放稠密投影与预填算子，`moe/` 放驻 GPU 专家和路由算子 |

跟一次 MTP 请求可以从会话的 `append` 看草稿宽度、接受和提交，再到计算图的 `mtp_verify` 看设备上的草稿与验证如何衔接。[会话执行](src/runtime/generate.cpp) · [MTP 计算图](src/graph/graph.cpp)

## 构建

### Linux 与 Windows

Linux 使用 GCC 和 NVCC。Windows x64 在 Visual Studio 的 x64 Native Tools 命令行中使用 MSVC 和 NVCC。安装 CMake 3.25 或更新版本、Ninja 和支持目标显卡的 CUDA Toolkit。RTX 5060 和 RTX 5090 的默认构建目标均为 SM 120，Linux 实测使用 CUDA 13。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target slave-cli
```

Linux 产物是 `build/slave-cli`，Windows 产物是 `build/slave-cli.exe`。在 Linux 或 Windows 上构建纯 CPU 版本时，加 `-DSLAVE_ENABLE_CUDA=OFF`。在 macOS 上使用 `-DSLAVE_ENABLE_METAL=OFF`。其他 NVIDIA 架构可通过标准 CMake 变量 `CMAKE_CUDA_ARCHITECTURES` 指定。

首次配置会下载并校验固定版本的源码包，编译其中的 GGML 和 Unicode 表。离线构建可以传入 `-DFETCHCONTENT_SOURCE_DIR_SLAVE_KERNELS=/path/to/llama.cpp`，对应提交为 `d81235049384534c167caea52b85a694f6103d14`。GGML 静态链接到程序中，CUDA 构建运行时需要 NVIDIA 驱动及对应的 CUDA 和 cuBLAS 库。

### macOS · M5 与 M6

在 arm64 Mac 上使用 Xcode Command Line Tools、CMake 3.25 或更新版本。macOS 默认启用 Metal。着色器嵌入可执行文件，首次使用时由系统编译。使用系统自带的构建工具即可编译。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target slave-cli -j
./build/slave-cli generate --model "$HOME/Models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" \
  --draft "$HOME/Models/Qwen3.6-35B-A3B-DFlash-q8_0.gguf" \
  --chat --prompt "为什么我们总能看到月球的同一面？" --tokens 64
```

Qwen4-35B-A3B 的两片 GGUF 放在同一目录，传入第一片即可使用内置 MTP。下面的命令已在 24 GB M5 Pro 上验证，512-token 上下文的全部路由专家由 Metal 按 GGUF 原始量化格式计算。第二片的 PLE 查找表映射到主存，每个 token 只取用对应的行。省略 `--gpu-layers 99` 可改用自动专家放置。

```sh
./build/slave-cli generate \
  --model "$HOME/Models/gguf/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf" \
  --gpu-layers 99 --ctx 512 --chat --prompt "法国的首都是哪里？只回答城市名。" --tokens 16
```

全 GPU 的 Qwen3.5 混合注意力架构支持把 MTP 或 DFlash 草稿与目标验证连成一张图。Metal 按图的行数和 KV 窗口缓存间接命令。运行统计中的 `captured_passes` 是本次请求实际执行这些命令的验证次数。CPU KV 和需要 CPU 算子的多段图使用常规调度。

Metal 对满足分块条件的大词表 Q6_K MTP 草稿头先用四分之一隐藏维度筛选候选词，再用完整权重重算每个词表块的前四名。目标模型始终使用完整词表，默认贪心验证。这个优化直接读取 GGUF 中的权重。

MTP 的每轮草稿上限由 `--draft-tokens N` 指定，运行中保持固定。全 GPU 的稠密混合注意力模型在 4 至 8 行验证时可共用一次 K 量化权重解码，直接读取原有的 GGUF 块，包括目标词表的 Q6_K。

全 GPU 稠密模型在 Metal 上验证多行时，128 维 GDN 保存首行的完整 FP32 状态，以及后续各行的 key、更新量和衰减系数。下一轮只恢复实际接受的前缀。M6 的少行 K 量化矩阵乘每个工作组计算 8 个输出通道。

MoE 默认按 Metal 工作集选择放置。在 16 GB M6 上运行上述 35B 组合时，保留自动放置即可。固定专家直接映射 GGUF，使用动态放置回调时分配可更新的 GPU 槽位。CPU 路由任务通过 Metal 共享事件启动，GPU 可以继续执行驻留专家和共享专家，在合并结果时等待 CPU。

## 运行

下面的命令打开 Qwen3.6 的 IQ3_S 目标模型和配套 BF16 DFlash 草稿。路径可换成自己的 GGUF 文件。

```sh
build/slave-cli generate --model Qwen3.6-35B-A3B-UD-IQ3_S.gguf --draft Qwen3.6-35B-A3B-DFlash-bf16.gguf --chat --prompt "为什么总能看到月球的同一面？" --tokens 96
```

| 用途 | 参数 |
|---|---|
| 按显存分配专家 | CUDA 根据每层专家张量的实际字节数，以及预填充、解码和上下文扩容的峰值，选择能放入预算的最大槽数。Metal 按工作集选择全 GPU 或混合放置。`--gpu-experts N` 可直接指定容量，`0` 将全部路由专家放在 CPU。 |
| 指定可用显存 | `--available-memory-gib 8` 指定加载权重前可用于推理的设备内存，单位为 GiB，支持小数。Metal 预留 256 MiB，CUDA 预留 200 MiB。指定时从该值扣除预留，已分配内存计入总预算。省略时从设备读取可用内存并扣除同一后端的预留。Metal 在自动探测模式下 还会在选槽时按设备和主机的实时可用内存限制余额。CUDA 在读取模型后按实际上下文、微批和设备后端规划工作区，并按阶段计入 MTP 缓存的释放和恢复。启动日志给出所选 slots 和各阶段预算峰值（字节）。预算小到无法容纳零专家槽位的运行配置时，初始化会报错。该选项与 `--gpu-experts` 互斥。 |
| 让目标、草稿、专家和 KV 全部驻留 GPU | 对上例模型传入 `--gpu-layers 99`，省略 `--gpu-experts` 和 `--cpu-kv`。512 上下文时，RTX 5090 上实测显存增量约 14.5 GiB。 |
| 限制 KV 用量 | `--kv-gpu-mb N` 和 `--kv-host-mb N` 分别指定显存和主存预算，单位 MiB。默认 `-1` 自动，`0` 禁用该侧的常驻 KV。 |
| 将 KV 放在主存 | `--cpu-kv` 将注意力 KV 和使用它的注意力计算放到 CPU。 |
| 使用 MTP | 有内置 MTP 头时省略 `--draft`，独立 MTP 头通过 `--draft FILE` 指定。缺少草稿权重和内置头时使用历史文本提议。 |
| 控制投机宽度 | `--draft-tokens N` 设置每轮草稿上限。支持的驻 GPU 或混合专家路径上，DFlash 默认在 Metal 提议 2 个、在 CUDA 提议 5 个，[Qwen4 DFlash2](docs/dflash2-qwen4.md) 默认提议 7 个。 |

`slave-cli inspect MODEL.gguf` 查看架构、张量与量化类型。分片模型传入首个分片。`slave-cli generate --help` 列出生成参数。

### 采样和投机验证

`slave-cli generate` 默认为 `--greedy 1`。要从目标模型的概率分布抽样，可使用以下命令。

```bash
slave-cli generate --model MODEL.gguf --prompt "你好" --greedy 0 --temperature 0.8 --top-k 40 --min-p 0.05 --top-p 0.95 --repeat-penalty 1.1 --seed 42
```

- 省略 `--greedy` 时，设置温度、top-k、min-p、top-p 中任意一项会启用采样。显式 `--greedy 1` 或温度为 0 时执行贪心。单独传入种子或重复惩罚不切换模式。
- `--repeat-penalty` 默认 1，对最近 64 个 token 中每个不同的 ID 施加一次惩罚，包含输入与已接受的输出。贪心模式也支持该参数。
- 采样时先按 `--top-k` 保留最高分候选，默认 0 表示不限。按温度计算相对权重，`--min-p` 过滤低于最大权重指定比例的词，`--top-p` 在剩余候选中取达到指定累计概率的最小前缀。温度、min-p 和 top-p 默认分别为 1、0、1。`--seed` 接受无符号 64 位整数，省略时随机初始化。
- CUDA 在 GPU 上处理目标 logits，每个目标验证行仅回传一个 32 位 token ID。随机数由会话种子产生。同一棵树上相同深度共用一个目标随机数，各行只计算自己路径上的重复惩罚。CPU 和 Metal 保留主机采样路径。
- CUDA 非贪心模式下，线性 DFlash2 和 MTP 使用拒绝采样。草稿从 16 个候选构成的条件分布 `q` 抽样，使用相同的温度和重复惩罚。目标分布 `p` 单独应用上述采样参数。提案 `x` 的接受概率为 `min(1, p(x)/q(x))`。拒绝时从归一化后的 `max(p-q, 0)` 抽样，保留所有目标独有词。全部通过时从目标模型采样奖励 token。
- `--draft-min-p` 只控制线性 DFlash 的草稿长度。使用拒绝采样时，截断依据是各位置抽样前最大概率的累计乘积。树、确定性后缀和历史匹配按目标分布抽样，命中已有分支时沿该分支继续。切换验证算法可能改变同一种子下的生成文本。
- `--debug` 将实际配置、采样种子和 CUDA 验证方式打印到标准错误。普通贪心继续走原来的快速路径。

### KV 预算和默认值

`generate` 与 `autotune` 默认 `--ubatch 2048`。GPU 主干默认使用 1 个 CPU 线程，纯 CPU 或显式 `--cpu-kv` 默认 8 个。CUDA 混合专家路径按 CPU 核心数量估算专家线程数，手动配置优先。CUDA DFlash2 解码图按需创建并缓存。

普通 KV 按 `--ctx` 规划，目标和草稿共用预算。按层优先放到 GPU，放不下的整层转到主存。DFlash2 环形 KV 按实际环形容量计费。主存也不足时会报错。预算包括常驻 K/V 和量化比例因子，不包括索引、GDN 状态、计算图工作区或模型权重。只有 QSA 支持 `--kv-ssd-dir` 分页，此时先扣除常驻 KV，其余预算用于 GPU 槽和主存页缓存。树验证及 Q8 QSA 要求相应 KV 驻留 GPU。详见 [QSA KV 格式](docs/dflash2-qwen4.md#qsa-kv-format)。

## 接入其他模型

- 引擎按 GGUF 的 `general.architecture` 选择架构。权重文件名、参数量和量化后缀不参与分派。使用同一计算图和张量布局的其他尺寸从 GGUF 读取层数、隐藏维度、注意力头数、专家数量、每个 token 选用的专家数和循环层布局。[架构表与 GGUF 元数据解析](src/model/architecture.cpp)
- 接入新的架构标识时，在架构表中指定 block 类型、查询门控、FFN 归一化权重、路由专家权重名和聊天格式。已有三类图分别处理普通混合注意力、带超连接的目标模型和 DFlash 特征草稿。新架构如果改变了层内计算、缓存或回滚规则，需要实现相应的图和状态逻辑。[架构描述](src/model/architecture.hpp) · [计算图](src/graph/graph.cpp) · [超连接实现](src/graph/qwen4.cpp)
- 分词按 `tokenizer.ggml.model` 和 `tokenizer.ggml.pre` 选择。当前字节级 BPE 支持 `qwen2`、`qwen35` 和 `qwen4`。Qwen4 优先匹配词表中的完整预分词片段，文本聊天默认关闭思考，可用 `--thinking` 启用。原始文本模式可以使用缺少聊天标记的词表。[分词与对话编码](src/model/vocab.cpp)
- 增加专用 CUDA 算子时，在算子边界声明它接受的形状和权重类型，保留通用图用于其他形状。例如驻 GPU 的 IQ2 专家内核支持隐藏维度 2048、专家中间维度 512、top‑8，其他组合走通用专家矩阵乘。接入验收应使用相同提示逐 token 对比目标单步与投机输出，并覆盖拒绝草稿后的续写。[IQ 专家形状约束](src/backend/cuda/moe/iq_moe.h) · [权重匹配与调用](src/backend/cuda/moe/gpu_moe.cpp)

## CUDA 专家卸载

动态专家热点缓存与跨层预取在启用专家拆分时默认始终开启（显存充裕时会自动常驻第 0 层全部专家）。`--gpu-experts` 指定各动态层的专家缓存槽数，`--expert-prefetch` 限制每层预测搬运的专家数，`--cpu-expert-cap` 限制交给 CPU 的冷门专家数，`--expert-threads` 设置专家计算线程数。实际路由决定每个 token 参与计算的专家，预取只影响权重何时进入缓存。

下面的 PowerShell 命令为 Qwen3.6 配置专家缓存和 MTP。CLI 在标准错误中分别报告 Prefill 和 Decode 耗时。

```powershell
& .\build\release\slave-cli.exe generate `
  --model 'D:\models\Qwen3.6-35B-A3B-MTP-UD-IQ3_S.gguf' `
  --prompt 'Explain why the square root of two is irrational.' --chat --thinking `
  --ctx 10240 --ubatch 2048 --tokens 512 --draft-tokens 3 `
  --threads 1 --expert-threads 6 --gpu-experts 83 `
  --expert-prefetch 6 --cpu-expert-cap 9
```

GPU MTP 草稿头词表 Tile 裁剪默认自动开启（CUDA 默认选取 256 个 128-token tile，Metal 默认选取 288 个 256-token tile），也可通过 `--mtp-vocab-tiles N` 自定义数量或传 `--mtp-vocab-tiles 0` 关闭（回退草稿头全词表计算）。目标模型在所有模式下都始终验证完整词表。

## Qwen4 分片与专家卸载

Qwen4-35B-A3B 的 `qwen4exp` 路径支持四路超连接、Gated DeltaNet、稀疏注意力、PLE 和内置 MTP，并将草稿与验证合并为单张 CUDA Graph 重放。将两片 GGUF 放在同一目录，只传入第一片。下面是在 8 GiB RTX 5060 Laptop 上运行内置 MTP 与动态专家缓存的示例。

```powershell
& .\build\release\slave-cli.exe generate `
  --model 'D:\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf' `
  --prompt 'Explain why the square root of two is irrational.' --chat --thinking `
  --ctx 10240 --ubatch 2048 --tokens 512 --draft-tokens 3 `
  --threads 1 --expert-threads 6 `
  --gpu-experts 83 --expert-prefetch 6 --cpu-expert-cap 9
```

## 硬件感知调优与在线参数搜索

草稿置信度截断默认关闭。使用 DFlash2 时可通过 `--draft-min-p P` 指定累计置信度阈值，详见[自动性能策略](docs/automatic-performance-policy.md)。动态专家缓存的离线和在线调优共同选择显存槽位布局与 $(p, c) = (\text{跨层预取数}, \text{CPU 冷未命中分流上限})$。

1. **离线硬件感知调优（`slave-autotune` / `slave-cli autotune` / `tools/硬件感知调优.ps1`）**：加载一次模型后自动探测可用显存与 CPU 核心数，扣除指定 `--ctx` 的 KV/递归状态与计算图安全余量自动测算 `--pin-expert-layers` 和 `--gpu-experts`；随后通过单次轨迹与硬件微探针采样标定设备耗时模型，在毫秒级有状态 C++ 缓存模拟器上穷举二维 $(p, c)$ 网格，并自动展示预测排名前 10 项。调优器选取最多 3 个候选，加上 `(0, 0)` 和初始策略，去重后在同一进程中分别生成最多 160 个 token 复验，导出调优配置 JSON。
2. **两级在线参数搜索**。CUDA 动态专家缓存默认开启在线搜索。使用 `--no-online-tune` 可以固定当前参数。运行时在 CUDA Graph 内采样跨流硬件时钟，更新成本模型。当 $c = 0$ 时，程序定期检查 CPU 争用是否缓解。请求间或请求内吞吐下降 $\ge 30\%$ 时，程序会触发有状态重放，并更新设备端的 $(p, c)$。

```powershell
cmake --build build\release --target slave-autotune slave-cli

& .\tools\硬件感知调优.ps1 `
  --model 'D:\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf' `
  --ctx 10240 --output 'build\release\hardware-tune.json'

& .\build\release\slave-cli.exe generate `
  --model 'D:\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf' `
  --tune-profile 'build\release\hardware-tune.json' --ctx 10240 `
  --prompt 'Explain why the square root of two is irrational.' --chat --tokens 256
```

## C 接口

公开入口在 [inference.h](include/slave/inference.h)。用 `slave_default_options()` 初始化参数，通过 `slave_session_open` 打开模型，连续调用 `slave_session_append` 可以复用已提交的 KV、递归状态和计算图，最后调用 `slave_session_close`。token 回调同时提供 ID 和 UTF-8 字节，放置和草稿截断策略通过回调接入。只生成一次可调用 `slave_generate`。CMake 链接目标为 `slave_inference`。

从开发版迁移时，CLI 的 `--cpu-experts` 和 C 配置的 `cpu_experts` 分别改为 `--gpu-experts 0` 和 `gpu_experts = 0`。
