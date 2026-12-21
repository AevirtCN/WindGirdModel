# 模型清单（VM / EMBER2024 训练线）

本表由 `tools/build_manifest.py` 扫描生成，完整 sha256 见 `MANIFEST.json`。

| 文件 | 维度 | 大小 | AUC | TPR@FPR=1e-3 | 说明 |
|---|---|---|---|---|---|
| `models/m1/availtr_m1.onnx` | 1537 | 7.55 MB | 0.98271 | — | ONNX 校验（v32_all，8000 样本），与 torch 最大差 2.98e-07 |
| `models/m1/availtr_m1_best.pt` | 1537 | 22.63 MB | 0.98271 | 0.8205 | M1 / 9 教师混合蒸馏（Max_init 初始化）/ 训练集含 Win64/Win32 验证周，指标偏乐观；误报审计显示真实 PE 0 误报 |
| `models/m1/availtr_m1_int8.pt` | 1537 | 1.92 MB | 0.98288 | 0.7955 | M1 动态 int8，2.0 MB |
| `models/m1/availtr_m1_last.pt` | — | 22.63 MB | — | — |  |
| `models/m1/logs/metrics_m1.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3/availtr_v3.onnx` | 1220 | 2.90 MB | 0.99556 | — | ONNX 校验（1.5 万验证样本），与 torch 最大差 1.37e-06 |
| `models/v3/availtr_v3_best.pt` | 1220 | 8.69 MB | 0.99583 | 0.7195 | V3 base / 1220 维 log1p 特征 / 8 epoch |
| `models/v3/availtr_v3_int8.pt` | 1220 | 0.74 MB | 0.99536 | 0.7312 | V3 动态 int8 |
| `models/v3/availtr_v3_last.pt` | — | 8.69 MB | — | — |  |
| `models/v3/availtr_v3_mini.onnx` | 1220 | 0.97 MB | 0.99480 | — | ONNX 校验，与 torch 最大差 1.79e-06 |
| `models/v3/availtr_v3_mini_best.pt` | 1220 | 2.92 MB | 0.99506 | 0.6935 | V3 mini（V3 蒸馏学生，253,633 参数） |
| `models/v3/availtr_v3_mini_int8.pt` | 1220 | 0.25 MB | 0.99470 | 0.6832 | V3 mini 动态 int8 |
| `models/v3/availtr_v3_mini_last.pt` | — | 2.92 MB | — | — |  |
| `models/v3/backups/v3_ep005_auc_0.99480.pt` | — | 8.69 MB | — | — |  |
| `models/v3/backups/v3_mini_ep005_auc_0.99408.pt` | — | 2.92 MB | — | — |  |
| `models/v3/logs/metrics_v3.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3/logs/metrics_v3_mini.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.1-ember2024/availtr_v3.1.onnx` | 1537 | 7.55 MB | 0.99779 | — | ONNX 校验，与 torch 最大差 7.15e-07 |
| `models/v3.1-ember2024/availtr_v3.1_best.pt` | 1537 | 22.63 MB | 0.99782 | 0.8697 | V3.1 / 60% 分层抽样 |
| `models/v3.1-ember2024/availtr_v3.1_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.1-ember2024/availtr_v3.1_lite.onnx` | 1537 | 7.55 MB | 0.99827 | — | ONNX 校验，与 torch 最大差 1.13e-06 |
| `models/v3.1-ember2024/availtr_v3.1_lite_best.pt` | 1537 | 22.63 MB | 0.99827 | 0.8782 | V3.1 Lite / Ultra→Lite 蒸馏（Max 初始化），蒸馏后反超教师 |
| `models/v3.1-ember2024/availtr_v3.1_lite_int8.pt` | 1537 | 1.92 MB | 0.99822 | 0.8778 | V3.1 Lite 动态 int8，掉点 0.00005，提速 1.26x |
| `models/v3.1-ember2024/availtr_v3.1_lite_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.1-ember2024/availtr_v3.1_max.onnx` | 1537 | 7.55 MB | 0.99793 | — | ONNX 校验，与 torch 最大差 7.75e-07 |
| `models/v3.1-ember2024/availtr_v3.1_max_best.pt` | 1537 | 22.63 MB | 0.99788 | 0.8748 | V3.1 Max / 80% 分层抽样 |
| `models/v3.1-ember2024/availtr_v3.1_max_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.1-ember2024/availtr_v3.1_ultra.onnx` | 1537 | 7.55 MB | 0.99799 | — | ONNX 校验，与 torch 最大差 1.31e-06 |
| `models/v3.1-ember2024/availtr_v3.1_ultra_best.pt` | 1537 | 22.63 MB | 0.99800 | 0.8827 | V3.1 Ultra / EMBER2024 Win64 全量 104 万条 / 6 epoch 早停 |
| `models/v3.1-ember2024/availtr_v3.1_ultra_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.1-ember2024/backups/v3.1_ep005_auc_0.99761.pt` | — | 22.63 MB | — | — |  |
| `models/v3.1-ember2024/backups/v3.1_max_ep005_auc_0.99781.pt` | — | 22.63 MB | — | — |  |
| `models/v3.1-ember2024/backups/v3.1_ultra_ep005_auc_0.99774.pt` | — | 22.63 MB | — | — |  |
| `models/v3.1-ember2024/logs/metrics_v3.1.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.1-ember2024/logs/metrics_v3.1_lite.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.1-ember2024/logs/metrics_v3.1_max.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.1-ember2024/logs/metrics_v3.1_ultra.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.1-ember2024/logs/train_v3.1.csv` | — | 0.00 MB | — | — |  |
| `models/v3.1-ember2024/logs/train_v3.1_max.csv` | — | 0.00 MB | — | — |  |
| `models/v3.1-ember2024/logs/train_v3.1_ultra.csv` | — | 0.00 MB | — | — |  |
| `models/v3.1-ember2024/logs/train_v3.2_ultra.csv` | — | 0.00 MB | — | — |  |
| `models/v3.2-ember2024/availtr_v3.2.onnx` | 1537 | 7.55 MB | 0.99589 | — | ONNX 校验（8000 样本），与 torch 最大差 1.37e-06 |
| `models/v3.2-ember2024/availtr_v3.2_best.pt` | 1537 | 22.63 MB | 0.99593 | 0.7815 | V3.2 / 60% 分层抽样 |
| `models/v3.2-ember2024/availtr_v3.2_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/availtr_v3.2_max.onnx` | 1537 | 7.55 MB | 0.99703 | — | ONNX 校验（8000 样本），与 torch 最大差 1.52e-06 |
| `models/v3.2-ember2024/availtr_v3.2_max_best.pt` | 1537 | 22.63 MB | 0.99720 | 0.8255 | V3.2 Max / Ultra→Max 知识蒸馏（Max_init 初始化） |
| `models/v3.2-ember2024/availtr_v3.2_max_init_best.pt` | 1537 | 22.63 MB | 0.99638 | 0.7998 | V3.2 Max 蒸馏初始化中间产物（80% 分层抽样），不单独使用 |
| `models/v3.2-ember2024/availtr_v3.2_max_init_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/availtr_v3.2_max_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/availtr_v3.2_speedy.onnx` | 1537 | 7.55 MB | 0.99941 | — | ONNX 校验（8000 样本），与 torch 最大差 1.55e-06 |
| `models/v3.2-ember2024/availtr_v3.2_speedy_best.pt` | 1537 | 22.63 MB | 0.99937 | 0.9421 | V3.2 Speedy / Turbo→Speedy 蒸馏；验证指标偏乐观（教师见过验证集），以误报审计为准 |
| `models/v3.2-ember2024/availtr_v3.2_speedy_int8.pt` | 1537 | 1.92 MB | 0.99927 | 0.9357 | V3.2 Speedy 动态 int8，掉点 0.00010，提速 1.61x，2.0 MB |
| `models/v3.2-ember2024/availtr_v3.2_speedy_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/availtr_v3.2_turbo.onnx` | 1537 | 7.55 MB | 0.99500 | — | ONNX 校验（v32_all，8000 样本），与 torch 最大差 6.56e-07 |
| `models/v3.2-ember2024/availtr_v3.2_turbo_best.pt` | 1537 | 22.63 MB | 0.99500 | 0.8980 | V3.2 Turbo / 全模态混合集 v32_all（Win64+Win32+PDF+theZoo）/ 注意训练集含 Win64/Win32 验证周，指标偏乐观 |
| `models/v3.2-ember2024/availtr_v3.2_turbo_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/availtr_v3.2_ultra.onnx` | 1537 | 7.55 MB | 0.99669 | — | ONNX 校验（8000 样本），与 torch 最大差 1.85e-06 |
| `models/v3.2-ember2024/availtr_v3.2_ultra_best.pt` | 1537 | 22.63 MB | 0.99662 | 0.7906 | V3.2 Ultra / Win64+Win32 全量 / 4 epoch 早停 |
| `models/v3.2-ember2024/availtr_v3.2_ultra_last.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/backups/v3.2_ep005_auc_0.99573.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/backups/v3.2_max_init_ep005_auc_0.99638.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/backups/v3.2_turbo_ep005_auc_0.99474.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/backups/v3.2_ultra_ep005_auc_0.99662.pt` | — | 22.63 MB | — | — |  |
| `models/v3.2-ember2024/logs/metrics_v3.2.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.2-ember2024/logs/metrics_v3.2_max.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.2-ember2024/logs/metrics_v3.2_max_init.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.2-ember2024/logs/metrics_v3.2_speedy.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.2-ember2024/logs/metrics_v3.2_turbo.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.2-ember2024/logs/metrics_v3.2_ultra.jsonl` | — | 0.00 MB | — | — |  |
| `models/v3.2-ember2024/logs/train_v3.2.csv` | — | 0.01 MB | — | — |  |
| `models/v3.2-ember2024/logs/train_v3.2_max_init.csv` | — | 0.01 MB | — | — |  |
| `models/v3.2-ember2024/logs/train_v3.2_turbo.csv` | — | 0.02 MB | — | — |  |
| `models/v3.2-ember2024/logs/train_v3.2_ultra.csv` | — | 0.02 MB | — | — |  |
