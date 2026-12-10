# Qwen4 DFlash2

Slave 支持 Qwen4-35B-A3B 对应的 DFlash2 草稿模型。通过 `--draft` 显式选择；未指定草稿时，目标模型原有的 MTP 入口保持可用。运行结果中的 `mode=dflash2` 表示已使用 DFlash2。

## 转换与使用

转换器读取本地 `config.json` 和 BF16 `model.safetensors`，需要 Python、NumPy 和 llama.cpp 的 `gguf-py`。投影默认转换为 Q8_0，norm/卷积基核保留 F32，selector codebook 保留 BF16；embedding 和输出 head 共享目标权重。

```sh
python3 tools/convert_dflash2.py /path/to/DFlash2 /path/to/dflash2-q8_0.gguf \
  --gguf-python /path/to/llama.cpp/gguf-py

./build/slave-cli generate \
  --model /path/to/Qwen4-35B-A3B.gguf \
  --draft /path/to/dflash2-q8_0.gguf \
  --prompt '请计算 1+1，并简短解释。' --chat \
  --draft-tokens 7 --tokens 256 --ctx 550 --ubatch 2048
```

模型分片时，`--model` 指向第一片。DFlash2 最多提出 7 个候选，加上 anchor 对应训练 block size 8；可用 `--draft-tokens 1` 到 `7` 调整。转换器拒绝覆盖已有输出，采用 128 字节对齐，并在发布 GGUF 前检查各 tensor 的范围与对齐。引擎校验转换版本、目标架构、词表、特征和草稿结构。

## 实现

- 捕获目标层 19/23/27/31/35 的下一层 HC attention mix，作为草稿条件特征。
- attention 和 MLP 使用 prepare/finish 两阶段动态卷积，2 个 tap、group size 16。
- 历史 KV 使用最多 2048 位循环缓存；长 prompt 仅初始化最后 2047 个历史位置。
- GPU 完成分片 top-16 和前驱/后继 codebook 条件重排，每轮回传候选 token ID。
- 仅注入目标验证后接受的前缀，复用 GDN 紧凑回滚记录。
- Metal 草稿管线按需编译，特征拼接和大批量上下文投影复用 GPU 融合路径。

当前实现为单链 greedy 投机验证，没有移植 Splash 的自适应多分支树策略。激活精度也与 Splash 的 BF16 路径不同，因此不保证草稿 token、接受率或速度相同。

## 验证边界

2026-12-10：本地 Release 构建和选定 Metal 管线编译通过；Q8_0 草稿转换、short 生成、4k 输入的取消/续写及 reset 状态检查通过。短生成确认为 `dflash2`，包含成功接受的草稿 token。尚未做完整性能对比，不能据此宣称超过 MTP 或 Splash。
