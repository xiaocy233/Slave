# QwenEdge 执行路径与扩展指南

## 一次请求经过哪些模块

| 阶段 | 入口 | 持有或更新的状态 |
|---|---|---|
| 建立会话 | [C 接口](../src/runtime/api.cpp) → [会话初始化](../src/runtime/session_setup.cpp) | 设备、权重、词表、草稿兼容性、KV 预算与目标和草稿执行器 |
| 规划内存 | [专家放置](../src/runtime/placement.cpp) · [工作区](../src/runtime/workspace.cpp) | 固定或自动专家槽位、预填峰值、解码峰值、上下文扩容 |
| 追加输入 | [Session::State::append](../src/runtime/generate.cpp) | 解析请求参数，校验上下文，追加输入，记录计时和回调 |
| 预填 | [PrefillSchedule](../src/runtime/prefill_schedule.hpp) · [prefill](../src/runtime/prefill.cpp) | 本组行数、物理块宽度、下一组预取、目标特征与草稿初始化 |
| 解码 | [提议与线性验证](../src/runtime/decode.cpp) · [树形验证](../src/runtime/tree_decode.cpp) | 实际验证行数、接受路径、回滚距离与下轮待处理的 token |
| 执行计算图 | [Runner](../src/graph/runner.cpp) → [Plan](../src/graph/plan.cpp) → [执行与重放](../src/graph/execute.cpp) | 按窗口、执行阶段、行数和分组形状复用图，提交设备工作，读取结果 |

[会话状态](../src/runtime/session_state.hpp)保存跨轮数据。一次请求的输出文本、流式解析器和计时归属该请求。用户回调中止后，已经返回的最后一个 token 可能尚未写入 KV。下一次追加要从已提交位置继续，直接把历史长度当作 KV 长度会跳过这个 token。

### 树形验证和重置

树形验证对所有物理节点做一次目标前向，再沿父子关系选择接受路径。只把路径上的行写回连续的 KV、递归状态和特征缓冲。候选节点数、路径长度和实际返回给用户的 token 数有不同含义。比较吞吐时同时记录验证轮数和每轮产出。

重置时先等预取和设备工作完成，再排空 SSD 写回并清理执行器状态。查询索引、DFlash 接受率和历史匹配统计归同一个 `TreeHistory` 所有，重置时一起丢弃。新增会改变候选选择的会话统计也应遵循这个生命周期。可用同一输入、同一策略、贪心采样在同一会话中反复重置，逐个比较回调的 token ID。

## 新增模型或算子

1. 在[架构表和形状解析](../src/model/architecture.cpp)登记 GGUF 元数据。草稿与目标的匹配由 `validate_draft` 检查。层号从当前图的零开始，嵌入式 MTP 通过 `Shape::first_layer` 映射到模型层号。
2. 在 `Plan::build_model` 选择模型主体。现有实现包括[混合注意力](../src/graph/hybrid.cpp)、[超连接](../src/graph/qwen4.cpp)和 [DFlash2](../src/graph/dflash.cpp)。联合验证和普通验证共用该选择逻辑。MTP 的头和种子更新见 [mtp.cpp](../src/graph/mtp.cpp)。
3. 优先复用[投影](../src/graph/projection.cpp)、[注意力](../src/graph/attention.cpp)、[QSA](../src/graph/qsa.cpp)、[递归层](../src/graph/recurrent.cpp)、[FFN](../src/graph/ffn.cpp)和 [PLE](../src/graph/ple.cpp)。专用算子在对应的构图处检查设备、形状、量化类型和布局，其他输入保留通用路径。
4. 新增持久状态时同步检查 [Memory 的分配、复制、重置](../src/graph/memory.cpp)和验证后的提交逻辑。修改 GPU 图的绑定地址前先释放引用它的计划。改变图结构的选项需要参与计划匹配或触发缓存失效。

## 修改卸载策略

| 任务 | 修改位置 | 要保持的约束 |
|---|---|---|
| 改变 KV 常驻与归档范围 | [Shape](../src/model/architecture.hpp) · [KvBudget](../src/graph/memory.cpp) | 目标与草稿共享预算。计入常驻的行不能再次分给归档热槽 |
| 改变分块或分组 | [调度](../src/runtime/prefill_schedule.hpp) · [Metal 分组图](../src/graph/metal_ssd.cpp) | 预取和执行用相同边界，留足尾块的草稿特征，保持首组稠密前缀和最后一组的路由语义。分组用 `MetalBatch::active()` 判断，FP16 专用算子用 `fp16_kernels` 判断 |
| 改变读写与缓存 | [页归档](../src/offload/kv/archive.hpp) · [层写入](../src/offload/kv/layer.cpp) · [读取](../src/offload/kv/gather.cpp) | 未完成的页、异步写回和覆盖后的旧页都要按提交顺序处理 |
| 改变设备同步 | [Metal 事件工作线程](../src/offload/metal_kv_store.cpp) · [CUDA 邮箱](../src/offload/kv/mailbox.cpp) | 设备读取前发布就绪信号。取消或 I/O 失败时唤醒等待方，并把错误带回调用者 |
| 改变专家池 | [公共配置与接口](../src/offload/experts.hpp) · [Metal 容量](../src/offload/metal/capacity.cpp) · [CUDA 专家](../src/offload/experts.cu) | 规划和分配使用一致的对齐、暂存与峰值估算。移动权重时同步更新图中引用 |

[设备初始化](../src/backend/devices.cpp)确定当前会话实际使用的设备。CPU 始终可作为通用计算后端，Metal 和 CUDA 在构建时二选一，也可以同时关闭。两个 GPU 后端在会话建立阶段接收 `ExpertConfig`，通过 `Experts` 提供调度能力。Metal 侧的[槽位布局](../src/offload/metal/layout.cpp)、[淘汰与预取](../src/offload/metal/cache.cpp)、[预填暂存](../src/offload/metal/prefill.cpp)、[工作线程](../src/offload/metal/jobs.cpp)和[图绑定](../src/offload/metal/bindings.cpp)可以分别定位。

## 验证改动

固定模型分片、提示、上下文、采样、投机策略和内存预算，分别检查常驻与 SSD 路径。Prefill 用输入 token 数除以首个输出前的耗时，Decode 用后续输出数除以解码耗时。记录首轮缓存重建、内存压力和交换写出，避免把它们混入算子耗时。热缓存预算只覆盖常驻 K/V，进程内还有索引、读写缓冲和计算工作区。
