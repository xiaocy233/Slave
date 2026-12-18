# QwenEdge

QwenEdge 是面向单用户、单序列的 Qwen GGUF 推理框架。C++20 执行器支持 DFlash 和 MTP 投机解码、CPU 专家计算、分层 KV 放置，以及 CUDA Graph 和 Metal 间接命令缓冲区重放。提供命令行和可复用的 C 会话接口，运行时无需 Python 或 PyTorch。

[执行路径与扩展指南](docs/architecture.md)介绍模型接入、图计划复用、KV 归档和专家调度的修改位置。

## 源码目录

| 目录 | 职责 |
|---|---|
| [cli/](cli/) | 命令行入口、参数解析、GGUF 检查和流式输出 |
| [tools/](tools/) | `qwenedge-autotune`（`硬件感知调优`）独立工具入口与启动脚本 |
| [include/qwenedge/](include/qwenedge/) | 面向调用方的 C 接口、配置与回调 |
| [src/runtime/](src/runtime/) | C 接口实现、单用户会话、预填与生成循环、投机接受和回滚决策 |
| [src/model/](src/model/) | GGUF 权重映射、架构与形状解析、分词和聊天模板 |
| [src/graph/](src/graph/) | 目标与草稿计算图、KV 与递归状态、计划缓存与 GPU 命令重放 |
| [src/offload/](src/offload/) | SSD 页归档、异步读写、专家槽位与路由、图内 CPU 任务分派和 GPU 汇合 |
| [src/backend/cpu/](src/backend/cpu/) | CPU 专家线程池、权重打包和量化计算 |
| [src/backend/metal/](src/backend/metal/) | Apple GPU 投机、量化专家和 GDN 算子，间接命令重放与共享事件 |
| [src/backend/cuda/](src/backend/cuda/) | CUDA 算子注册、GDN 与投机算子。`linear/` 放稠密投影与预填算子，`moe/` 放驻 GPU 专家和路由算子 |

跟踪 MTP 请求时，从[会话入口](src/runtime/generate.cpp)进入[解码循环](src/runtime/decode.cpp)，再看[设备上的 MTP 提议与验证](src/graph/mtp.cpp)。

## 构建

### Linux 与 Windows

Linux 使用 GCC 和 NVCC。Windows x64 在 Visual Studio 的 x64 Native Tools 命令行中使用 MSVC 和 NVCC。安装 CMake 3.25 或更新版本、Ninja 和支持目标显卡的 CUDA Toolkit。RTX 5060 和 RTX 5090 的默认构建目标均为 SM 120，Linux 实测使用 CUDA 13。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target qwenedge-cli
```

Linux 产物是 `build/qwenedge-cli`，Windows 产物是 `build/qwenedge-cli.exe`。在 Linux 或 Windows 上构建纯 CPU 版本时，加 `-DQWENEDGE_ENABLE_CUDA=OFF`。在 macOS 上使用 `-DQWENEDGE_ENABLE_METAL=OFF`。其他 NVIDIA 架构可通过标准 CMake 变量 `CMAKE_CUDA_ARCHITECTURES` 指定。

首次配置会下载并校验固定版本的源码包，编译其中的 GGML 和 Unicode 表。离线构建可以传入 `-DFETCHCONTENT_SOURCE_DIR_QWENEDGE_KERNELS=/path/to/llama.cpp`，对应提交为 `d81235049384534c167caea52b85a694f6103d14`。GGML 静态链接到程序中，CUDA 构建运行时需要 NVIDIA 驱动及对应的 CUDA 和 cuBLAS 库。

### macOS · M5 与 M6

在 arm64 Mac 上使用 Xcode Command Line Tools、CMake 3.25 或更新版本。macOS 默认启用 Metal。着色器嵌入可执行文件，首次使用时由系统编译。使用系统自带的构建工具即可编译。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target qwenedge-cli -j
./build/qwenedge-cli generate --model "$HOME/Models/Qwen3.6-35B-A3B-UD-IQ3_S.gguf" \
  --draft "$HOME/Models/Qwen3.6-35B-A3B-DFlash-q8_0.gguf" \
  --chat --prompt "为什么我们总能看到月球的同一面？" --tokens 64
```

Qwen4-35B-A3B 的两片 GGUF 放在同一目录，传入第一片即可使用内置 MTP。下面的命令已在 24 GB M5 Pro 上验证，512-token 上下文的全部路由专家由 Metal 按 GGUF 原始量化格式计算。第二片的 PLE 查找表映射到主存，每个 token 只取用对应的行。省略 `--gpu-layers 99` 可改用自动专家放置。

```sh
./build/qwenedge-cli generate \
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
build/qwenedge-cli generate --model Qwen3.6-35B-A3B-UD-IQ3_S.gguf --draft Qwen3.6-35B-A3B-DFlash-bf16.gguf --chat --prompt "为什么总能看到月球的同一面？" --tokens 96
```

| 用途 | 参数 |
|---|---|
| 按显存分配专家 | CUDA 根据每层专家张量的实际字节数，以及预填充、解码和上下文扩容的峰值，选择能放入预算的最大槽数。Metal 按工作集选择全 GPU 或混合放置。`--gpu-experts N` 可直接指定容量，`0` 将全部路由专家放在 CPU。 |
| 指定可用显存 | `--available-memory-gib 8` 指定加载权重前可用于推理的设备内存，单位为 GiB，支持小数。Metal 预留 256 MiB，CUDA 预留 200 MiB。指定时从该值扣除预留，已分配内存计入总预算。省略时从设备读取可用内存并扣除同一后端的预留。Metal 在自动探测模式下 还会在选槽时按设备和主机的实时可用内存限制余额。CUDA 在读取模型后按实际上下文、微批和设备后端规划工作区，并按阶段计入 MTP 缓存的释放和恢复。启动日志给出所选 slots 和各阶段预算峰值（字节）。预算小到无法容纳零专家槽位的运行配置时，初始化会报错。该选项与 `--gpu-experts` 互斥。 |
| 让目标、草稿、专家和 KV 全部驻留 GPU | 对上例模型传入 `--gpu-layers 99`，省略 `--gpu-experts` 和 `--cpu-kv`。512 上下文时，RTX 5090 上实测显存增量约 14.5 GiB。 |
| 限制 KV 用量 | `--kv-gpu-mb N|auto` 和 `--kv-host-mb N|auto` 分别指定显存和主存预算，单位 MiB。默认 `auto`（自动最优/安全上限），`-1` 不限上限，`0` 禁用该侧 KV。 |
| 将 KV 放在主存 | `--cpu-kv` 将注意力 KV 和使用它的注意力计算放到 CPU。 |
| 使用 MTP | 有内置 MTP 头时省略 `--draft`，独立 MTP 头通过 `--draft FILE` 指定。缺少草稿权重和内置头时使用历史文本提议。 |
| 控制投机宽度 | `--draft-tokens N` 设置每轮草稿上限。支持的驻 GPU 或混合专家路径上，DFlash 默认在 Metal 提议 2 个、在 CUDA 提议 5 个，[Qwen4 DFlash2](docs/dflash2-qwen4.md) 默认提议 7 个。 |

`qwenedge-cli inspect MODEL.gguf` 查看架构、张量与量化类型。分片模型传入首个分片。`qwenedge-cli generate --help` 列出生成参数。

### 采样和投机验证

`qwenedge-cli generate` 默认为 `--greedy 1`。要从目标模型的概率分布抽样，可使用以下命令。

```bash
qwenedge-cli generate --model MODEL.gguf --prompt "你好" --greedy 0 --temperature 0.8 --top-k 40 --min-p 0.05 --top-p 0.95 --repeat-penalty 1.1 --seed 42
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

Metal 上的 Qwen4 FP16 QSA 可在常驻 KV 和 SSD KV 下共用分组 Prefill。使用 DFlash2 或单主模型时，`generate` 还支持 `--ubatch 4096`。首组按 2048 行切分，后续每组最多 4 × 4096 行。常驻模式直接读写各层 K、V，按预算测量图工作区和专家槽。

Metal 上使用 `--kv-q8 1` 和专家卸载时，兼容的 Qwen4 模型也会按预算把多个物理块放入同一张图，逐层复用本次加载的专家。Q8 保留原来的物理分块、注意力窗口和解码算子。使用 DFlash2 或单主模型、上下文和工作区可容纳至少两块时，也可以指定 `--ubatch 4096`。较小分块的尾部会根据草稿窗口自动缩短分组。

普通 KV 按 `--ctx` 规划，目标和草稿共用预算。按层优先放到 GPU，放不下的整层转到主存。DFlash2 环形 KV 按实际环形容量计费。主存也不足时会报错。预算包括常驻 K/V 和量化比例因子，不包括索引、GDN 状态、计算图工作区或模型权重。

`--kv-ssd-dir` 支持 QSA 分页和 Metal 上的 Qwen3.5 单主模型全注意力层。Metal FP16 路径将多个 Prefill 块放进同一张图，按层轮转历史 K/V，QSA 验证按需读取选中页。Metal QSA SSD 默认线性验证，可显式选择 DFlash2 树。Q8 QSA 仍要求 GPU 常驻。详见 [Metal SSD KV](docs/metal-ssd-kv.md) 和 [QSA KV 格式](docs/dflash2-qwen4.md#qsa-kv-format)。

## 接入其他模型

- 引擎按 GGUF 的 `general.architecture` 选择架构。权重文件名、参数量和量化后缀不参与分派。使用同一计算图和张量布局的其他尺寸从 GGUF 读取层数、隐藏维度、注意力头数、专家数量、每个 token 选用的专家数和循环层布局。[架构表与 GGUF 元数据解析](src/model/architecture.cpp)
- 接入新的架构标识时，在架构表中指定 block 类型、查询门控、FFN 归一化权重、路由专家权重名和聊天格式。已有三类图分别处理普通混合注意力、带超连接的目标模型和 DFlash 特征草稿。新架构如果改变了层内计算、缓存或回滚规则，需要实现相应的图和状态逻辑。[架构描述](src/model/architecture.hpp) · [计算图](src/graph/plan.cpp) · [超连接实现](src/graph/qwen4.cpp)
- 分词按 `tokenizer.ggml.model` 和 `tokenizer.ggml.pre` 选择。当前字节级 BPE 支持 `qwen2`、`qwen35` 和 `qwen4`。Qwen4 优先匹配词表中的完整预分词片段，文本聊天默认关闭思考，可用 `--thinking` 启用。原始文本模式可以使用缺少聊天标记的词表。[分词与对话编码](src/model/vocab.cpp)
- 增加专用 CUDA 算子时，在算子边界声明它接受的形状和权重类型，保留通用图用于其他形状。例如驻 GPU 的 IQ2 专家内核支持隐藏维度 2048、专家中间维度 512、top‑8，其他组合走通用专家矩阵乘。接入验收应使用相同提示逐 token 对比目标单步与投机输出，并覆盖拒绝草稿后的续写。[IQ 专家形状约束](src/backend/cuda/moe/iq_moe.h) · [权重匹配与调用](src/backend/cuda/moe/gpu_moe.cpp)

## CUDA 专家卸载

动态专家热点缓存与跨层预取在启用专家拆分时默认始终开启（显存充裕时会自动常驻第 0 层全部专家）。`--gpu-experts` 指定各动态层的专家缓存槽数，`--expert-prefetch` 限制每层预测搬运的专家数，`--cpu-expert-cap` 限制交给 CPU 的冷门专家数，`--expert-threads` 设置专家计算线程数。实际路由决定每个 token 参与计算的专家，预取只影响权重何时进入缓存。

下面的 PowerShell 命令为 Qwen3.6 配置专家缓存和 MTP。CLI 在标准错误中分别报告 Prefill 和 Decode 耗时。

```powershell
& .\build\release\qwenedge-cli.exe generate `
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
& .\build\release\qwenedge-cli.exe generate `
  --model 'D:\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf' `
  --prompt 'Explain why the square root of two is irrational.' --chat --thinking `
  --ctx 10240 --ubatch 2048 --tokens 512 --draft-tokens 3 `
  --threads 1 --expert-threads 6 `
  --gpu-experts 83 --expert-prefetch 6 --cpu-expert-cap 9
```

## 硬件感知调优与在线参数搜索

草稿置信度截断默认关闭。使用 DFlash2 时可通过 `--draft-min-p P` 指定累计置信度阈值，详见[自动性能策略](docs/automatic-performance-policy.md)。动态专家缓存的离线和在线调优共同选择显存槽位布局与 $(p, c) = (\text{跨层预取数}, \text{CPU 冷未命中分流上限})$。

1. **离线硬件感知调优（`qwenedge-autotune` / `qwenedge-cli autotune` / `tools/硬件感知调优.ps1`）**：加载一次模型后自动探测可用显存与 CPU 核心数，扣除指定 `--ctx` 的 KV/递归状态与计算图安全余量自动测算 `--pin-expert-layers` 和 `--gpu-experts`；随后通过单次轨迹与硬件微探针采样标定设备耗时模型，在毫秒级有状态 C++ 缓存模拟器上穷举二维 $(p, c)$ 网格，并自动展示预测排名前 10 项。调优器选取最多 3 个候选，加上 `(0, 0)` 和初始策略，去重后在同一进程中分别生成最多 160 个 token 复验，导出调优配置 JSON。
2. **两级在线参数搜索**。CUDA 动态专家缓存默认开启在线搜索。使用 `--no-online-tune` 可以固定当前参数。运行时在 CUDA Graph 内采样跨流硬件时钟，更新成本模型。当 $c = 0$ 时，程序定期检查 CPU 争用是否缓解。请求间或请求内吞吐下降 $\ge 30\%$ 时，程序会触发有状态重放，并更新设备端的 $(p, c)$。

```powershell
cmake --build build\release --target qwenedge-autotune qwenedge-cli

& .\tools\硬件感知调优.ps1 `
  --model 'D:\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf' `
  --ctx 10240 --output 'build\release\hardware-tune.json'

& .\build\release\qwenedge-cli.exe generate `
  --model 'D:\models\Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf' `
  --tune-profile 'build\release\hardware-tune.json' --ctx 10240 `
  --prompt 'Explain why the square root of two is irrational.' --chat --tokens 256
```

## C 接口

公开入口在 [inference.h](include/qwenedge/inference.h)。用 `qwenedge_default_options()` 初始化参数，通过 `qwenedge_session_open` 打开模型，连续调用 `qwenedge_session_append` 可以复用已提交的 KV、递归状态和计算图，最后调用 `qwenedge_session_close`。token 回调同时提供 ID 和 UTF-8 字节，放置和草稿截断策略通过回调接入。只生成一次可调用 `qwenedge_generate`。使用 CMake 的项目可以按以下方式链接，在 C 或 C++ 源文件中包含 `<qwenedge/inference.h>`。

```cmake
add_subdirectory(path/to/QwenEdge qwenedge)
target_link_libraries(my_app PRIVATE QwenEdge::inference)
```

切换到本分支时请使用新的构建目录，并更新命令、头文件、`qwenedge_` 函数和 `QWENEDGE_` 配置项。已有目标与草稿 GGUF 可以沿用原路径。需要 Metal 专家缓存时，引擎会在模型分片旁的 `.qwenedge-expert-planes-v1` 目录中按需生成缓存。首次运行需预留写入时间和磁盘空间。

C 调用方请使用新头文件重新编译。扩展配置用 `qwenedge_default_runtime_options()` 初始化，显式设置 `gpu_experts = 0` 即可关闭 GPU 专家常驻。

## 第三方代码与许可

QwenEdge 参考和修改了 [Splash](https://github.com/incoai/splash/tree/fff7d4e0e6ad34ffb47ed743f824c5727e7915dd) 的部分实现，适用 [Apache License 2.0](cmake/LICENSE.Apache-2.0.txt)。下表列出来源和 QwenEdge 的主要改动。

| 模块 | 参考实现与本地改动 |
|---|---|
| [DFlash 树验证](src/graph/dflash_tree_abi.h) | 将执行几何、验证行和选择器参数整理为单序列布局。主机和设备共用行结构，按前序验证，按深度计算位置。 |
| [历史匹配](src/graph/dflash_lookup.cpp)与[接受率估计](src/graph/dflash_acceptance.cpp) | 从 `LookupProposals` 和 `VerifyBudget` 提取匹配和校准逻辑。会话只索引新增的已提交 token，重置时清空。 |
| [Metal 选择器](src/backend/metal/dflash_tree.metal)与[CUDA 选树](src/graph/cuda_tree.hpp) | 参考 `sampling.metal`、`DraftSelector::shards` 和 Qwen 草稿词表子集。Metal 依据 GPU 核心数划分工作，使用 FP32 隐状态。CUDA 在设备上计算候选和边分数，在主机上扩树。 |
| [草稿注意力](src/backend/metal/dflash_attention.metal) | 参考 `draft.metal` 和 `dense_attention.metal` 的滑动窗口、分块与归约，实现按 token 排列的 FP16 环形缓存与 FP32 输出。 |
| [权重打包](src/model/dflash_affine.hpp)与[投影](src/backend/metal/dflash_mpp.metal) | 参考 AF4G64、`gguf_repack.metal`、`gguf_matrix_tile.h`、`gguf_float.metal` 和 `sgmatrix.h`。适配 BF16 草稿投影、Q8_0 和 Q6_K 无损重排、少行矩阵乘及 FP32 路由。 |
| [专家权重](src/model/expert_quant_layout.h)与[Metal 解码](src/backend/metal/expert_planes.metal) | 参考量化表、分块反量化和分组专家输出。保留六种专家格式，IQ3_S 每 256 个权重仍占 110 字节，计算采用 FP16 操作数和 FP32 输出。 |
| [专家槽位](src/offload/slot_recycler.cpp) | 将 `SlotRecycler` 的自适应替换策略接入固定容量的物理缓存池，保护当前路由和预取中的槽位，沿用预填阶段的容量下限。 |
| [预填](src/backend/metal/prefill_mpp.metal)、[稀疏注意力](src/backend/metal/qsa_grouped.metal)与 [GDN](src/backend/metal/round.metal) | 参考权重分块、`sparse_attention_tile.h`、GDN 行分区与延迟状态合并。使用 QwenEdge 的 GGUF 布局、FP32 状态和接受路径记录。 |
| [Metal 命令重放](src/backend/metal/replay.mm) | 参考 `host_step_wait`、`HostSteps::stepReturned` 和 `HostStepRunner` 的同步顺序，在提交消费命令后释放等待。 |

专家解码表还使用了 llama.cpp 的量化数据。[构建脚本](cmake/gguf.cmake)将其 MIT 许可复制到构建目录的 `LICENSE.ggml.txt`。

<details>
<summary>上游文件与 SHA-256 校验值</summary>

以下校验值对应移植前的原始文件，版本为 `fff7d4e0e6ad34ffb47ed743f824c5727e7915dd`。

```text
runtime/metal/abi/ExecutionGeometry.h  ed99fe61bce8ac34252cad1abe999027a19ae6d0d0782691501570df4654b77c
runtime/metal/abi/VerifyTree.h  80227c4940b120ceba5dc6424ee9132b88f52b8b0074409a3c8efb77947c1011
runtime/metal/abi/Sampling.h  d97c7b0b5444b620ce92cdea28e024bd7ea599ce655c226fef448b154731a471
runtime/ops/LaneRows.hpp  11ea36febdeaf6e9844a882b752974f761a200965fd680770f8a773550d1fdb5
runtime/model/VerifyBudget.hpp  36c4fe2c6509d7bea8f47108899ab696d42f0df1c1c472bcd7f2bd2132b3339e
runtime/model/VerifyBudget.cpp  6b38d4408c6ded64327d1a94b4e6468bb023be4dfeab5942e63b84dc2a695404
runtime/model/LookupProposals.hpp  a0364dadc90ef2ef7025d2370c6e9e1a2298662c7cd21c730468308cd6275e00
runtime/model/LookupProposals.cpp  1c2e53def9d301745d3594e624f188a9159793a0d5a61369695c14da87af081b
runtime/metal/kernels/decode/sampling.metal  4b227af8dd57e67ac741f31b02668aee75d45f6ca39c53f5ce30d28b2390821a
runtime/model/GgufPreparation.cpp  7c352256f46a71af794a618b81aeb0ca757930bc3fa0af52db80f7abe1a6cf65
runtime/model/Bfloat16.hpp  948d6faad0caee521de9e2520928973a89d2596d0406124d54bedaff6416dae4
runtime/metal/abi/QuantFormat.h  86a677d1f4d03f347c19dfd24e345c374636af7979930b66961c001dcb4c95aa
runtime/metal/kernels/shared/gguf_repack.metal  2f07b44e81c963d3896407a314b2faab60e20a6ae9bdc22c797c56a1c5ede0d2
runtime/metal/kernels/common/gguf_matrix_tile.h  02078aeb77fbb5dab2643ef1d2d3b11e8ec3c2bde70852c2e1933fdbe11a0c1d
runtime/metal/kernels/common/gguf_staged.h  aac5c5a8345e166ed434d55fc8a4764c65d628455d4ceb1b5b99a069340296fe
runtime/metal/kernels/decode/linear_gguf_matrix.metal  ef0dd7b989223c8c7240995aa2078ba00d5df7e4d7cc4033e2197628adff162f
runtime/metal/kernels/decode/draft.metal  aafb0c0ff766313299650f4b6206dff1d6883ea363dd2f18332546616eac2db9
runtime/metal/kernels/shared/dense_attention.metal  66bd04160f26fa0fd4890668c4f84141a629efdbe3384fdee0dbffb2fadbe7a0
runtime/metal/kernels/decode/gdn.metal  f0eb16dc92f61cce68fa01a35167ae5606b225b9b0ce6da773d36247f530e381
runtime/metal/kernels/common/moe_gguf_expert_tile.h  65d909ab03a66096af804504c57f62d543180865ab704b8e9e19d8d908c3d165
runtime/metal/abi/QuantTables.h  ad136b1119b63ec59470a447c08a286ca8d6a6f4d6fdc00c9cfce159a2cd449e
runtime/metal/kernels/common/quant_formats.h  6316b5105d495bf7662037af1d3f5f992116c8ade3d9d16df24bd08350d1f64c
runtime/model/SlotRecycler.hpp  a78a362c61888e0b2da743fccad4f8be3e3d21a628bdcd46223217ae752d4dc2
runtime/model/SlotRecycler.cpp  fbdb4f1e24480d53f990b3f3de07cfd3a3b21508aa0018e0dd20b6280d907d24
```

</details>
