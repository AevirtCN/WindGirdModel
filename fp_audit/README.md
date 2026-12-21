# fp_audit · 误报审计脚本（2026-12-21）

对全部 1537 维 checkpoint 在「良性样本」上的误报率做回归测试，报告见 `docs/FP_AUDIT_2026-12-21.md`。

| 文件 | 作用 |
|---|---|
| `run_fp_audit.py` | 读取 `fp_results.json` 中的切片特征（EMBER 缓存 + 真实 PE 特征），对 18 个 checkpoint 打分并写回 `fp_results.json` 与逐样本 `*.npy` |
| `score_winpe.py` | 追加 Windows wheel 原生 PE 切片（391 个）的打分 |
| `extract_pe.py` / `extract_winpe.py` | 用 `training/extract_ember.py` 从真实 PE 提取 1537 维特征（**必须用修复版提取器**） |
| `make_report.py` | 由 `fp_results.json` 生成 HTML / Markdown 报告 |
| `fp_results.json` | 审计结果（各切片分布、多阈值计数、top 命中） |
| `verify_onnx.log` | 6 个新 ONNX 的校验记录（AUC 与 torch 最大差） |

数据文件（`pe_pool.json`、`win_pe_pool.json`、`*.npy` 分数矩阵、原始 PE 文件）未入库，体积较大；EMBER 特征来自训练缓存 `cache/`。
