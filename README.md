# WindGird 模型仓库

WindGird Plus / Availtr 引擎的模型权重、ONNX 推理模型、训练脚本与指标记录。

仓库里有两条训练线，互不覆盖：

- **根目录（Windows 本机线）**：`availtr_v3.1_ultra*`、`availtr_v3.2_ultra*`，基于 V3.1 + theZoo 增量对抗训练，说明见 `V3.2-RELEASE.md`（旧产物，保留归档）。
- **`models/`（云主机线，当前主线）**：`models/v3/`（1220 维特征）、`models/v3.1-ember2024/`、`models/v3.2-ember2024/`、`models/m1/`（1537 维 EMBER2024 特征），完整指标见 `MODELS.md`、`MANIFEST.json`。

> **选型速查（详见 [`docs/FP_AUDIT_2026-12-21.md`](docs/FP_AUDIT_2026-12-21.md) 误报审计报告）**
> - 端侧 / 全模态（PE + PDF）默认：**`availtr_v3.2_speedy_int8.pt`**（2 MB）或 `availtr_v3.2_speedy.onnx`
> - 只要 PE、要高精度：**`availtr_v3.2_max.onnx`** / `availtr_v3.2_ultra.onnx`
> - 低误报优先：**`availtr_m1.onnx`**
> - ⚠ `v3.1*` 只训过 64 位 PE，扫 32 位 PE 误报 13%–17%；⚠ `v3.2_ultra / v3.2_max / v3.2` 未训 PDF，扫 PDF 误报 93%–99.5%。
> - ⚠ 真实 PE 特征必须用本仓库修复后的 `training/extract_ember.py`（或与之口径一致的客户端实现）提取，否则分数失效。

## 目录结构

```
models/
  v3/                     # 1220 维特征 MLP（需要 1220 维特征提取器）
    availtr_v3_best.pt / _last.pt / _int8.pt / .onnx
    availtr_v3_mini_best.pt / _last.pt / _int8.pt / .onnx
    backups/  logs/
  v3.1-ember2024/         # 1537 维 EMBER2024 Win64 线（仅 64 位 PE）
    availtr_v3.1_ultra_* / availtr_v3.1_max_* / availtr_v3.1_* / availtr_v3.1_lite_*
    backups/  logs/
  v3.2-ember2024/         # 1537 维 EMBER2024 Win64+Win32 线（392 万条）+ 蒸馏/混合集版本
    availtr_v3.2_ultra_* / availtr_v3.2_turbo_* / availtr_v3.2_max_init_* / availtr_v3.2_max_*
    availtr_v3.2_* / availtr_v3.2_speedy_*（含 _int8） + 对应 .onnx
    backups/  logs/
  m1/                     # 1537 维九教师混合蒸馏（v32_all），含 int8 与 .onnx
    availtr_m1_best.pt / _last.pt / _int8.pt / .onnx   logs/
training/                 # 全量训练脚本（特征提取 / 训练 / 蒸馏 / 量化 / ONNX 导出 / 校验）
docs/                     # 误报审计报告（FP_AUDIT_2026-12-21.md / .html）
datasets/thezoo/          # theZoo PE 特征矩阵（1930x1537 float16）；⚠ 旧版提取器产物，见审计报告 §6.4
scripts/                  # theZoo 样本处理与特征打包脚本
tools/build_manifest.py   # 重新生成 MANIFEST.json 与 MODELS.md
```

## 模型一览

| 模型 | 维度 | 训练数据 | AUC | TPR@FPR=1e-3 | 体积 | 真实 PE 误报* |
|---|---|---|---|---|---|---|
| V3.2 Speedy | 1537 | Turbo→Speedy 蒸馏（全模态） | 0.99937 | 0.9421 | 23.7 MB / 2.0 MB（int8） | 0 / 3,454 |
| V3.2 Turbo | 1537 | v32_all（Win64+Win32+PDF+theZoo） | 0.99500 | 0.8980 | 23.7 MB | 0 / 3,454 |
| V3.2 Max | 1537 | Ultra→Max 蒸馏 | 0.99720 | 0.8255 | 23.7 MB | 0 / 3,454 |
| V3.2 Ultra | 1537 | Win64+Win32 全量 392 万 | 0.99662 | 0.7906 | 23.7 MB | 0 / 3,454 |
| V3.2 Max (init) | 1537 | 80% 分层抽样（Max 初始化） | 0.99638 | 0.7998 | 23.7 MB | 0 / 3,454 |
| V3.2 | 1537 | Win64+Win32 60% 分层抽样 | 0.99593 | 0.7815 | 23.7 MB | 0 / 3,454 |
| M1 | 1537 | v32_all 九教师混合蒸馏 | 0.98271 | 0.8205 | 23.7 MB / 2.0 MB（int8） | 0 / 3,454 |
| V3.1 Ultra | 1537 | Win64 全量 96 万 | 0.99800 | 0.8827 | 23.7 MB | 10 / 3,454 |
| V3.1 Max | 1537 | Win64 80% 抽样 | 0.99788 | 0.8748 | 23.7 MB | 0 / 3,454 |
| V3.1 | 1537 | Win64 60% 抽样 | 0.99782 | 0.8697 | 23.7 MB | 0 / 3,454 |
| V3.1 Lite | 1537 | Ultra→Lite 蒸馏 | 0.99827 | 0.8782 | 23.7 MB / 1.9 MB（int8） | 2–3 / 3,454 |
| V3 | 1220 | V3 数据集（14.9 万） | 0.99583 | 0.7195 | 0.74 MB（int8） | —（1220 维） |
| V3 mini | 1220 | V3 蒸馏 | 0.99506 | 0.6935 | 0.25 MB（int8） | —（1220 维） |

\* 真实 PE 误报 = 3,063 个 .NET 程序集 + 391 个 Windows wheel 原生 PE 上 score ≥ 0.5 的个数（FP 审计，2026-12-21）。

> **指标口径提醒**：V3.2 Turbo、M1 的训练集 v32_all 包含 Win64/Win32 验证周，Speedy 的教师 Turbo 见过这两列——因此这三款在 EMBER Win64/Win32 val 上的 AUC / TPR 偏乐观，其泛化表现以 PDF val 与真实 PE 误报为准（见审计报告 §6.3）。

完整文件级清单（含 sha256、每个文件的 AUC）见 [`MODELS.md`](MODELS.md) 与 [`MANIFEST.json`](MANIFEST.json)。

## 推理接入

所有 `.onnx` 统一接口，输入输出与维度无关地一致：

```
input  : features  float32[batch, dim]     # v3 = 1220，v3.1 / v3.2 / m1 = 1537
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

- `v3.1* / v3.2* / m1`（1537 维）：直接喂 `training/features.py` 抽出的原始浮点特征（与 EMBER2024 官方记录口径一致，见 `training/extract_ember.py`），不做归一化。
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