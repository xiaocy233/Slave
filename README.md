# Slave

Slave 是面向单用户、单序列的 Qwen GGUF 推理框架。C++20 执行器支持 DFlash 和 MTP 投机解码、CPU 专家计算、分层 KV 放置和 CUDA Graph 复用。提供命令行和可复用的 C 会话接口，运行时无需 Python 或 PyTorch。

## 源码目录

| 目录 | 职责 |
|---|---|
| [cli/](cli/) | 命令行入口、参数解析、GGUF 检查和流式输出 |
| [include/slave/](include/slave/) | 面向调用方的 C 接口、配置与回调 |
| [src/runtime/](src/runtime/) | C 接口实现、单用户会话、预填与生成循环、投机接受和回滚决策 |
| [src/model/](src/model/) | GGUF 权重映射、架构与形状解析、分词和聊天模板 |
| [src/graph/](src/graph/) | 目标与草稿计算图、KV 与递归状态、计划缓存和 CUDA Graph 重放 |
| [src/offload/](src/offload/) | 专家槽位与路由、图内 CPU 任务分派和 GPU 汇合 |
| [src/backend/cpu/](src/backend/cpu/) | CPU 专家线程池、权重打包和量化计算 |
| [src/backend/cuda/](src/backend/cuda/) | CUDA 算子注册、GDN 与投机算子。`linear/` 放稠密投影与预填算子，`moe/` 放驻 GPU 专家和路由算子 |

跟一次 MTP 请求可以从会话的 `append` 看草稿宽度、接受和提交，再到计算图的 `mtp_verify` 看设备上的草稿与验证如何衔接。[会话执行](src/runtime/generate.cpp) · [MTP 计算图](src/graph/graph.cpp)

## 构建

Linux 使用 GCC 和 NVCC。Windows x64 在 Visual Studio 的 x64 Native Tools 命令行中使用 MSVC 和 NVCC。安装 CMake 3.25 或更新版本、Ninja 和支持目标显卡的 CUDA Toolkit。RTX 5060 和 RTX 5090 的默认构建目标均为 SM 120，Linux 实测使用 CUDA 13。

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target slave-cli
```

Linux 产物是 `build/slave-cli`，Windows 产物是 `build/slave-cli.exe`。只需要 CPU 后端时，在配置命令末尾加 `-DSLAVE_ENABLE_CUDA=OFF`。其他 NVIDIA 架构可通过标准 CMake 变量 `CMAKE_CUDA_ARCHITECTURES` 指定。

首次配置会下载并校验固定版本的源码包，编译其中的 GGML 和 Unicode 表。离线构建可以传入 `-DFETCHCONTENT_SOURCE_DIR_SLAVE_KERNELS=/path/to/llama.cpp`，对应提交为 `d81235049384534c167caea52b85a694f6103d14`。GGML 静态链接到程序中，CUDA 构建运行时需要 NVIDIA 驱动及对应的 CUDA 和 cuBLAS 库。

## 运行

下面的命令打开 Qwen3.6 的 IQ3_S 目标模型和配套 BF16 DFlash 草稿。路径可换成自己的 GGUF 文件。

```sh
build/slave-cli generate --model Qwen3.6-35B-A3B-UD-IQ3_S.gguf --draft Qwen3.6-35B-A3B-DFlash-bf16.gguf --chat --prompt "为什么总能看到月球的同一面？" --tokens 96
```

| 用途 | 参数 |
|---|---|
| 按显存分配专家 | 默认每层最多 16 个 GPU 专家槽位。`--gpu-experts N` 更改容量，`0` 将全部路由专家放在 CPU。 |
| 让目标、草稿、专家和 KV 全部驻留 GPU | 对上例模型传入 `--gpu-layers 99`，省略 `--gpu-experts` 和 `--cpu-kv`。512 上下文时，RTX 5090 上实测显存增量约 14.5 GiB。 |
| 将 KV 放在主存 | `--cpu-kv` 将注意力 KV 和使用它的注意力计算放到 CPU。 |
| 使用 MTP | 有内置 MTP 头时省略 `--draft`，独立 MTP 头通过 `--draft FILE` 指定。缺少草稿权重和内置头时使用历史文本提议。 |
| 控制投机宽度 | `--draft-tokens N` 设置每轮最多提议的 token 数。全 GPU 的受支持 IQ 模型使用 DFlash 时默认 5。 |

`slave-cli inspect MODEL.gguf` 查看架构、张量与量化类型。分片模型传入首个分片。`slave-cli generate --help` 列出生成参数。

## 接入其他模型

- 引擎按 GGUF 的 `general.architecture` 选择架构。权重文件名、参数量和量化后缀不参与分派。使用同一计算图和张量布局的其他尺寸从 GGUF 读取层数、隐藏维度、注意力头数、专家数量、每个 token 选用的专家数和循环层布局。[架构表与 GGUF 元数据解析](src/model/architecture.cpp)
- 接入新的架构标识时，在架构表中指定 block 类型、查询门控、FFN 归一化权重、路由专家权重名和聊天格式。已有三类图分别处理普通混合注意力、带超连接的目标模型和 DFlash 特征草稿。新架构如果改变了层内计算、缓存或回滚规则，需要实现相应的图和状态逻辑。[架构描述](src/model/architecture.hpp) · [计算图](src/graph/graph.cpp) · [超连接实现](src/graph/qwen4.cpp)
- 分词按 `tokenizer.ggml.model` 和 `tokenizer.ggml.pre` 选择。当前字节级 BPE 支持 `qwen35` 和 `qwen2` 预分词规则。聊天格式由架构描述提供，原始文本模式可以使用缺少聊天标记的词表。接入采用不同聊天模板的 checkpoint 时，需要提供对应的提示格式。[分词与对话编码](src/model/vocab.cpp)
- 增加专用 CUDA 算子时，在算子边界声明它接受的形状和权重类型，保留通用图用于其他形状。例如驻 GPU 的 IQ2 专家内核支持隐藏维度 2048、专家中间维度 512、top‑8，其他组合走通用专家矩阵乘。接入验收应使用相同提示逐 token 对比目标单步与投机输出，并覆盖拒绝草稿后的续写。[IQ 专家形状约束](src/backend/cuda/moe/iq_moe.h) · [权重匹配与调用](src/backend/cuda/moe/gpu_moe.cpp)

## C 接口

公开入口在 [inference.h](include/slave/inference.h)。用 `slave_default_options()` 初始化参数，通过 `slave_session_open` 打开模型，连续调用 `slave_session_append` 可以复用已提交的 KV、递归状态和计算图，最后调用 `slave_session_close`。token 回调同时提供 ID 和 UTF-8 字节，放置和草稿截断策略通过回调接入。只生成一次可调用 `slave_generate`。CMake 链接目标为 `slave_inference`。

从开发版迁移时，CLI 的 `--cpu-experts` 和 C 配置的 `cpu_experts` 分别改为 `--gpu-experts 0` 和 `gpu_experts = 0`。
