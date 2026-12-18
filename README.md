# WindGird 模型仓库

WindGird Plus / Availtr 引擎的模型权重、ONNX 推理模型、训练脚本与指标记录。

仓库里有两条训练线，互不覆盖：

- **根目录（Windows 本机线）**：`availtr_v3.1_ultra*`、`availtr_v3.2_ultra*`，基于 V3.1 + theZoo 增量对抗训练，说明见 `V3.2-RELEASE.md`。
- **`models/`（云主机线）**：`models/v3/`（1220 维特征）与 `models/v3.1-ember2024/`（1537 维 EMBER2024 特征），完整指标见 `MODELS.md`、`MANIFEST.json`。

## 目录结构

```
models/
  v3/                     # 1220 维特征 MLP（需要 1220 维特征提取器）
    availtr_v3_best.pt / _last.pt / _int8.pt / .onnx
    availtr_v3_mini_best.pt / _last.pt / _int8.pt / .onnx
    backups/  logs/
  v3.1-ember2024/         # 1537 维 EMBER2024 特征族分支模型
    availtr_v3.1_ultra_* / availtr_v3.1_max_* / availtr_v3.1_* / availtr_v3.1_lite_*
    backups/  logs/
training/                 # 全量训练脚本（特征提取 / 训练 / 蒸馏 / 量化 / ONNX 导出 / 校验）
datasets/thezoo/          # theZoo PE 特征矩阵（1930x1537 float16），供增量训练与评估
scripts/                  # theZoo 样本处理与特征打包脚本
tools/build_manifest.py   # 重新生成 MANIFEST.json 与 MODELS.md
```

## 模型一览

| 模型 | 维度 | AUC | TPR@FPR=1e-3 | 体积 |
|---|---|---|---|---|
| V3.1 Ultra | 1537 | 0.99800 | 0.8827 | 23.7 MB |
| V3.1 Max | 1537 | 0.99788 | 0.8748 | 23.7 MB |
| V3.1 | 1537 | 0.99782 | 0.8697 | 23.7 MB |
| V3.1 Lite | 1537 | 0.99827 | 0.8782 | 1.9 MB（int8） |
| V3 | 1220 | 0.99583 | 0.7195 | 0.74 MB（int8） |
| V3 mini | 1220 | 0.99506 | 0.6935 | 0.25 MB（int8） |

完整文件级清单（含 sha256、每个文件的 AUC）见 [`MODELS.md`](MODELS.md) 与 [`MANIFEST.json`](MANIFEST.json)。

## 推理接入

所有 `.onnx` 统一接口，输入输出与维度无关地一致：

```
input  : features  float32[batch, dim]     # v3 = 1220，v3.1 = 1537
output : score     float32[batch, 1]       # 已过 sigmoid，直接是恶意概率
```

C# 侧：

```csharp
using var session = new InferenceSession("Assets/availtr_v3.1_ultra.onnx");
var input = new DenseTensor<float>(flat, new[] { 1, 1537 });
var results = session.Run(new[] { NamedOnnxValue.CreateFromTensor("features", input) });
float score = results.First().AsTensor<float>()[0];
```

预处理差异（**必须匹配，否则分数失效**）：

- `v3.1*`（1537 维）：直接喂 `training/features.py` 抽出的原始浮点特征，不做归一化。
- `v3*`（1220 维）：先 `log1p(max(x, 0))`，再转 float32 喂入（训练时以 float16 存缓存，推理用 float32 无影响）。

## 复现训练

```bash
# 1. EMBER2024 三套训练集（Win64 / Win32 / PDF）
python3 download_ember.py

# 2. 特征缓存（1537 维）
python3 training/build_dataset_ember.py --root datasets/Win64_train --out cache/win64 --workers 2

# 3. V3.1 三档：Ultra(100%) / Max(80%) / V3.1(60%)
bash run_tiers.sh

# 4. V3.1 Lite 蒸馏 + 量化
python3 training/distill.py --name v3.1_lite --teacher models/ember/v3.1_ultra_best.pt \
    --init models/ember/v3.1_max_best.pt --cache cache/win64 --epochs 3
python3 training/quantize_ember.py --ckpt models/ember/v3.1_lite_best.pt --cache cache/win64 \
    --out models/ember/v3.1_lite_int8.pt

# 5. 导出 / 校验 ONNX
python3 training/export_onnx_all.py --ckpt models/ember/v3.1_lite_best.pt --out export/availtr_v3.1_lite.onnx
python3 training/verify_onnx.py --ckpt models/ember/v3.1_lite_best.pt \
    --onnx export/availtr_v3.1_lite.onnx --cache cache/win64
```

1220 维 V3 线的训练入口是 `training/train_v3.py`（`--teacher` 做蒸馏），量化用 `training/quantize_v3.py`。

## 根目录旧产物 SHA256

```
5199f0e376e2439a9976cd6551502b80c22033273ab15ae3952968c6512dcd9d  availtr_v3.1_ultra_best.pt
7fbde8ceb4667dbe4289be210fa3bf56d2503c065e021a20415ae1ebc453489c  availtr_v3.1_ultra_int8.pt
b4de85f38b9e7dde51a1d3a4afbd0ec3d4c8b96aebc173779387b3ace9a537ff  availtr_v3.1_ultra.onnx
91f6ccc4398920abac716049121ea25e711f972b83a82557359e5830b01572b4  availtr_v3.2_ultra_best.pt
8662c9a25e1bc73c5ef05057de9f6d4f1bd40d35101ea6d26d38d3695d3a4a52  availtr_v3.2_ultra_int8.pt
6d4ba856cef6b6073828478ac527d661fbcf933a6f1df3b99ef801ea50ac46bc  availtr_v3.2_ultra.onnx
8d36f64751eb9c991acd1dd26f190ce9c716971b7e68490af057fff1a6e6ad28  last.pt
```

## 说明

- 训练集（EMBER2024、1220 维原始数据集）体积 100+ GB，不入库；EMBER2024 可用 `download_ember.py` 从 HuggingFace 重新拉取。
- `backups/` 是每 5 个 epoch 的断点备份，用于过拟合回滚，不是发布产物。
- `logs/` 保留逐 epoch 的 AUC / TPR / loss 曲线，便于复核指标来源。