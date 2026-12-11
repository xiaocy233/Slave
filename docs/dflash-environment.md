# DFlash 与 Metal 优化开关

投机策略由 `--dflash-strategy tree|linear` 选择，默认 `tree`。旧环境变量 `SLAVE_DFLASH_TREE` 已移除，不会覆盖 CLI 或 Session 配置。这里记录其余 61 个 Slave 自有环境变量，不含 ggml 依赖的配置。

它们不是全部树投机专用，也不是可以任意组合的独立优化。下表的“共用”表示代码不要求树结构，仍需满足模型类型、量化格式、行数、硬件能力和依赖开关；不代表每个场景都能命中或加速。当前这些实现主要位于 Metal 后端。布尔选项建议只设置 `1` 或 `0`。除表中注明外，未设置即关闭；两个 lanes 参数默认为 32，目录参数有独立默认值。

## 树策略及分支状态

| 环境变量 | 含义与边界 |
|---|---|
| `SLAVE_DFLASH_LIVE_ROWS` | 按树实际有效节点数运行目标验证，裁掉占位行；仅树路径。 |
| `SLAVE_DFLASH_COST_WARM_ONLY` | 自适应行数的成本拟合排除新图构建轮次，但仍推进探索计数；仅树策略。 |
| `SLAVE_DFLASH_ASYNC_COMMIT` | 小批量树状态提交异步排队，避免立即等待；仅 `CommitTree`。草稿上下文注入已有另一套异步条件，不由这个变量控制。 |
| `SLAVE_DFLASH_COMMIT_BATCH` | 将多个独立状态字段的树提交合为批量 GPU dispatch；仅树提交。 |
| `SLAVE_GDN_TREE_TRANSFORM` | 树 GDN 使用变换后的查询/键计算分支结果，减少重复处理完整状态；仅有树行元数据时选择。 |
| `SLAVE_GDN_TREE_TAPE` | 树 GDN 保留增量记录、延迟状态物化；也参与后续 Prefill 的待提交记录恢复，不能视为只影响一个独立 kernel。优先于 TREE_TRANSFORM 路径。 |
| `SLAVE_GDN_TREE_GATE` | 合并树 GDN、输出门控及归一化；依赖 TREE_TAPE。 |
| `SLAVE_GDN_TREE_CONV_NORM` | 在树卷积中合并 Q/K 归一化。普通大批量 Prefill 的融合另有条件，不靠此变量启用。 |
| `SLAVE_GDN_STATE_PIPELINE` | 选择融合树 GDN/gate 内核的状态读取流水实现；只在 `SM_GDN_TREE_GATE` 命中，启用更完整的卷积融合后可能不走此内核。 |
| `SLAVE_GDN_CONV_FUSION` | 合并树卷积、GDN、门控，使用独立的已提交历史槽；依赖相应树融合条件。 |

入口：[策略与成本](../src/runtime/generate.cpp)、[树提交](../src/graph/dflash.cpp)、[图构建](../src/graph/graph.cpp)、[kernel 选择](../src/backend/metal/encode.mm)。

## DFlash 草稿计算与状态管理

| 环境变量 | 含义与适用范围 |
|---|---|
| `SLAVE_DFLASH_ADAPTIVE` | 在线性 DFlash2 中自适应选择 3/7 个提案；树策略会关闭这个线性策略。 |
| `SLAVE_DFLASH_AF4` | 把 BF16 草稿投影准备为 AF4G64 权重并使用对应矩阵计算；树、线性均可用，会改变草稿量化精度。 |
| `SLAVE_DFLASH_MPP` | BF16 草稿投影使用少行 MPP 矩阵内核；树、线性共用。已有 AF4 权重时优先走 AF4，不由此开关总控。 |
| `SLAVE_DFLASH_AF4_CONTEXT` | 将上下文特征投影及 context K/V 投影也纳入 AF4；两种策略的上下文注入共用。 |
| `SLAVE_DFLASH_AF4_ONLY` | 不再保留已被 AF4 替代的原始 BF16 草稿 GPU 投影；依赖 AF4，树/线性均适用。 |
| `SLAVE_DFLASH_AF4_RESIDENCY` | 配合 AF4_ONLY 和 AF4_CONTEXT，进一步免除原始 context/联合 QKV 的 GPU 驻留；两种策略共用。 |
| `SLAVE_DFLASH_AF4_CONTEXT_REUSE` | 大批量特征注入使用 64 行 AF4 矩阵块复用读取；两种策略共用，主要影响 Prefill 后的上下文初始化。 |
| `SLAVE_DFLASH_FEATURE_PACK` | 特征 gather/拼接与 BF16 打包合并，供 AF4 投影消费；两种策略的特征注入共用。 |
| `SLAVE_DFLASH_RING_ATTN` | 直接从循环 KV 读取草稿 attention；两种策略均可，但专用 kernel 目前要求 8 行（anchor + 7 提案），其他形状回退。 |
| `SLAVE_DFLASH_STRIDED_QKV` | 8 行草稿直接使用联合 QKV 的行跨度，减少复制；树和 7 提案线性路径均可。 |
| `SLAVE_DFLASH_STABLE_WINDOW` | 树 proposal/verify/commit 保留较大的图窗口，避免跨桶反复重建；也作用于小批量 DFlash2 Inject，因此不是严格树专用。 |
| `SLAVE_DEFER_POOL_SHRINK` | DFlash2 配 Qwen4 HC 目标时延迟收缩专家池；树/线性共用。**未设置默认开启**。 |

入口：[草稿网络](../src/graph/dflash.cpp)、[投影与计划缓存](../src/graph/graph.cpp)、[权重准备](../src/model/model.cpp)、[矩阵/attention 条件](../src/backend/metal/round.cpp)。

## 专家缓存、读取和调度

| 环境变量 | 含义与适用范围 |
|---|---|
| `SLAVE_EXPERT_ARC` | 使用 Splash 的自适应专家槽回收策略，固定在途和本轮专家；当前入口只在 DFlash2 Decode 且 CPU 专家额度为 0 时启用，树/线性均可，内置 MTP 不进入该入口。 |
| `SLAVE_EXPERT_DIRECT_READ` | Decode 从文件直接读到共享专家槽，省去 bounce 复制；当前同样由 DFlash2 的 decode_io 状态控制。**未设置默认开启**。 |
| `SLAVE_EXPERT_ALIGNED_IO` | DFlash2 Decode 按系统页大小对齐专家读取，覆盖 DIRECT_READ 的非对齐直读选择；树/线性共用。 |
| `SLAVE_EXPERT_PLANES` | 为受支持的专家量化格式建立无损 plane 布局缓存，并使用匹配内核；不是树专用，仍受格式、硬件和专家放置条件限制。 |
| `SLAVE_EXPERT_PLANES_DIR` | 上述缓存目录；默认在模型目录下的 `.slave-expert-planes-v1`，不是开关。 |
| `SLAVE_EXPERT_REMAP_POOL` | 扩大专家池时共享映射已有页，减少整池复制；符合池布局的 MTP、线性、树路径均可。 |
| `SLAVE_EXPERT_REMAP_BATCH` | 并行处理独立的专家池映射扩容任务；依赖可用 remap，失败仍走有界复制。 |
| `SLAVE_EXPERT_DIRECT8` | 把直接专家路径的行数范围从 1—4 扩到 8 行；按形状选择，不要求树。 |
| `SLAVE_EXPERT_DEDUP8` | 在已有 4 行处理之外允许 8 行专家任务去重；不要求树。 |
| `SLAVE_EXPERT_OVERLAP8` | 将命中专家计算/缺失专家读取重叠路径扩展到全部 1—8 行；不要求树。 |
| `SLAVE_EXPERT_DIRECT_INPUT` | 专家 kernel 直接消费输入行或分组中间结果，减少重排/复制；不要求树。 |
| `SLAVE_EXPERT_MERGE_ROWS` | 合并四行组的专家任务，在 gate/up/down 之间复用；依赖直接输入等条件，不要求树。 |
| `SLAVE_EXPERT_INDIRECT` | GPU 生成有效工作量并通过间接 dispatch 启动，减少空任务；依赖任务合并。 |
| `SLAVE_EXPERT_GROUPED_MID` | gate/up 与 down 共用按专家分组的中间结果；依赖合并后的间接任务。 |
| `SLAVE_EXPERT_COLUMN_SPLIT` | 对适合的专家量化格式/形状分开处理列任务，采用相应分区 kernel；依赖 indirect/grouped 等条件。 |
| `SLAVE_EXPERT_DIRECT_SPECIALIZE` | 为直接输入路径选择编译专化的专家 kernel；不要求树。 |
| `SLAVE_EXPERT_ROW_PIPELINE` | 使用成对行的专家读取/计算流水 kernel；依赖合并任务和直接输入。 |
| `SLAVE_EXPERT_GATE_LANES` | 原生量化专家 gate/up 点积的 lane 数：1/2/4/8/16/32，默认 32；plane kernel 有独立线程组织，不全受此参数控制。 |
| `SLAVE_EXPERT_DOWN_LANES` | 原生量化专家 down 点积的 lane 数，同上。 |
| `SLAVE_EXPERT_SPLIT_CB` | 在专家 CPU/GPU 交接处拆分 command buffer；按运行路径/行数选择，不要求树。 |
| `SLAVE_EXPERT_AWAKE` | 专家交接期间使用有界 GPU 等待，减少 GPU 休眠；保留共享事件回退，不要求树。 |
| `SLAVE_EXPERT_HOST_STEP` | CPU 发布专家数据后提交依赖它的 GPU command buffer，并发布唤醒计数；不要求树，MTP 也可使用。 |

入口：[专家缓存与 I/O](../src/offload/metal_experts.cpp)、[任务组织](../src/backend/metal/round.cpp)、[线程布局](../src/backend/metal/gate_up.hpp)、[提交交接](../src/backend/metal/device.inc)。

## 目标模型、HC、QSA 和 Prefill

下列路径按目标张量和行数选择，不能因为在 DFlash 测试脚本中开启就称为“草稿优化”。它们通常也可能影响 MTP 或无草稿目标推理，具体仍以形状条件为准。

| 环境变量 | 含义与适用范围 |
|---|---|
| `SLAVE_HEAD_PLANES` | 输出词表 head 的 Q8_0/Q6_K 权重无损重排为 planes；目标 head 也被 DFlash 共享。 |
| `SLAVE_QKV_PLANES` | 目标联合 QKV/gate 权重使用 plane 布局；不是草稿 QKV 开关。 |
| `SLAVE_ATTN_PLANES` | 目标 attention/SSM 输出及 query 等受支持投影使用 plane 布局。 |
| `SLAVE_HC_UP_PLANES` | HC up 投影使用 plane 布局。 |
| `SLAVE_HC_DOWN_PLANES` | HC down/inject 投影使用 plane 布局；小批量使用四路 K 分块。 |
| `SLAVE_HC_BF16_PACK` | 小批量 HC 在生成 FP32 结果时附带 BF16 打包，供后续矩阵运算复用。 |
| `SLAVE_HC_DOWN_EPILOGUE` | HC down 的 split-K 归约中合并激活等收尾操作，减少独立 dispatch。 |
| `SLAVE_HC_EXPERT_PACK` | 把专家输出合并与 HC 后续处理连接，减少中间张量往返。 |
| `SLAVE_BACKBONE_F32_MMA` | 目标验证中的 indexer query（至少 3 行）和 PLE key/value（8 行）采用保持 FP32 激活的矩阵路径。 |
| `SLAVE_ROUTER_F32_MMA` | 目标验证至少 3 行时，router 采用保持 FP32 激活的矩阵路径。 |
| `SLAVE_QSA_HEADS8` | 稀疏 attention 中 8 个 query head 共享 KV 读取；不依赖树。 |
| `SLAVE_QSA_GROUP_DECODE` | 小批量 QSA 使用分组查询的 attention 路径；启用 Q8 KV 时另有自动入口，不依赖此开关。 |
| `SLAVE_QSA_Q8_DECODE` | 为受支持的目标 QSA 创建并维护 INT8 KV/scale 缓存，供 Decode 使用；改变 KV 精度和内存，不是树专用。 |
| `SLAVE_QSA_PACKED_PARTIALS` | Q8 QSA 使用紧凑的 split/reduce 中间结果；依赖 Q8 KV 路径。 |
| `SLAVE_COMPACT_PREFILL_GRAPH` | 按实际 attention 分块估算 Prefill 图节点容量，减少图元数据预留；与投机策略无关。 |
| `SLAVE_PLE_BALANCED_IO` | 调整 PLE/NGram 页读取的工作领取粒度，让多个 I/O worker 更均衡；不要求树。 |
| `SLAVE_EMBEDDING_ROWS` | 在外部草稿导致目标跳过内置 MTP、且 embedding 与 head 分离时，将 embedding 留在主机映射，只上传选中行；不是树专用，也不会自动用于普通内置 MTP。 |

入口：[权重放置](../src/model/model.cpp)、[目标图与 attention](../src/graph/graph.cpp)、[HC/专家连接](../src/graph/qwen4.cpp)、[小批量 kernel 条件](../src/backend/metal/round.cpp)。
