"""扫描 models/ 目录，生成 MANIFEST.json（sha256/大小/指标）与 MODELS.md 表格。

用法（在仓库根执行）：python3 tools/build_manifest.py
"""
from __future__ import annotations

import hashlib
import json
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 已知指标（来源：训练日志 metrics_*.jsonl / quant_*.log / verify_onnx.py）
METRICS = {
    "models/v3/availtr_v3_best.pt": {"dim": 1220, "auc": 0.99583, "tpr@1e-3": 0.7195, "note": "V3 base / 1220 维 log1p 特征 / 8 epoch"},
    "models/v3/availtr_v3_int8.pt": {"dim": 1220, "auc": 0.99536, "tpr@1e-3": 0.7312, "note": "V3 动态 int8"},
    "models/v3/availtr_v3_mini_best.pt": {"dim": 1220, "auc": 0.99506, "tpr@1e-3": 0.6935, "note": "V3 mini（V3 蒸馏学生，253,633 参数）"},
    "models/v3/availtr_v3_mini_int8.pt": {"dim": 1220, "auc": 0.99470, "tpr@1e-3": 0.6832, "note": "V3 mini 动态 int8"},
    "models/v3/availtr_v3.onnx": {"dim": 1220, "auc": 0.99556, "note": "ONNX 校验（1.5 万验证样本），与 torch 最大差 1.37e-06"},
    "models/v3/availtr_v3_mini.onnx": {"dim": 1220, "auc": 0.99480, "note": "ONNX 校验，与 torch 最大差 1.79e-06"},
    "models/v3.1-ember2024/availtr_v3.1_ultra_best.pt": {"dim": 1537, "auc": 0.99800, "tpr@1e-3": 0.8827, "note": "V3.1 Ultra / EMBER2024 Win64 全量 104 万条 / 6 epoch 早停"},
    "models/v3.1-ember2024/availtr_v3.1_max_best.pt": {"dim": 1537, "auc": 0.99788, "tpr@1e-3": 0.8748, "note": "V3.1 Max / 80% 分层抽样"},
    "models/v3.1-ember2024/availtr_v3.1_best.pt": {"dim": 1537, "auc": 0.99782, "tpr@1e-3": 0.8697, "note": "V3.1 / 60% 分层抽样"},
    "models/v3.1-ember2024/availtr_v3.1_lite_best.pt": {"dim": 1537, "auc": 0.99827, "tpr@1e-3": 0.8782, "note": "V3.1 Lite / Ultra→Lite 蒸馏（Max 初始化），蒸馏后反超教师"},
    "models/v3.1-ember2024/availtr_v3.1_lite_int8.pt": {"dim": 1537, "auc": 0.99822, "tpr@1e-3": 0.8778, "note": "V3.1 Lite 动态 int8，掉点 0.00005，提速 1.26x"},
    "models/v3.1-ember2024/availtr_v3.1_ultra.onnx": {"dim": 1537, "auc": 0.99799, "note": "ONNX 校验，与 torch 最大差 1.31e-06"},
    "models/v3.1-ember2024/availtr_v3.1_max.onnx": {"dim": 1537, "auc": 0.99793, "note": "ONNX 校验，与 torch 最大差 7.75e-07"},
    "models/v3.1-ember2024/availtr_v3.1.onnx": {"dim": 1537, "auc": 0.99779, "note": "ONNX 校验，与 torch 最大差 7.15e-07"},
    "models/v3.1-ember2024/availtr_v3.1_lite.onnx": {"dim": 1537, "auc": 0.99827, "note": "ONNX 校验，与 torch 最大差 1.13e-06"},
    # ---- V3.2 线（EMBER2024 Win64+Win32，392 万条训练 / 24 万条验证）----
    "models/v3.2-ember2024/availtr_v3.2_ultra_best.pt": {"dim": 1537, "auc": 0.99662, "tpr@1e-3": 0.7906, "note": "V3.2 Ultra / Win64+Win32 全量 / 4 epoch 早停"},
    "models/v3.2-ember2024/availtr_v3.2_turbo_best.pt": {"dim": 1537, "auc": 0.99500, "tpr@1e-3": 0.8980, "note": "V3.2 Turbo / 全模态混合集 v32_all（Win64+Win32+PDF+theZoo）/ 注意训练集含 Win64/Win32 验证周，指标偏乐观"},
    "models/v3.2-ember2024/availtr_v3.2_max_best.pt": {"dim": 1537, "auc": 0.99720, "tpr@1e-3": 0.8255, "note": "V3.2 Max / Ultra→Max 知识蒸馏（Max_init 初始化）"},
    "models/v3.2-ember2024/availtr_v3.2_max_init_best.pt": {"dim": 1537, "auc": 0.99638, "tpr@1e-3": 0.7998, "note": "V3.2 Max 蒸馏初始化中间产物（80% 分层抽样），不单独使用"},
    "models/v3.2-ember2024/availtr_v3.2_best.pt": {"dim": 1537, "auc": 0.99593, "tpr@1e-3": 0.7815, "note": "V3.2 / 60% 分层抽样"},
    "models/v3.2-ember2024/availtr_v3.2_speedy_best.pt": {"dim": 1537, "auc": 0.99937, "tpr@1e-3": 0.9421, "note": "V3.2 Speedy / Turbo→Speedy 蒸馏；验证指标偏乐观（教师见过验证集），以误报审计为准"},
    "models/v3.2-ember2024/availtr_v3.2_speedy_int8.pt": {"dim": 1537, "auc": 0.99927, "tpr@1e-3": 0.9357, "note": "V3.2 Speedy 动态 int8，掉点 0.00010，提速 1.61x，2.0 MB"},
    "models/v3.2-ember2024/availtr_v3.2_ultra.onnx": {"dim": 1537, "auc": 0.99669, "note": "ONNX 校验（8000 样本），与 torch 最大差 1.85e-06"},
    "models/v3.2-ember2024/availtr_v3.2_turbo.onnx": {"dim": 1537, "auc": 0.99500, "note": "ONNX 校验（v32_all，8000 样本），与 torch 最大差 6.56e-07"},
    "models/v3.2-ember2024/availtr_v3.2_max.onnx": {"dim": 1537, "auc": 0.99703, "note": "ONNX 校验（8000 样本），与 torch 最大差 1.52e-06"},
    "models/v3.2-ember2024/availtr_v3.2.onnx": {"dim": 1537, "auc": 0.99589, "note": "ONNX 校验（8000 样本），与 torch 最大差 1.37e-06"},
    "models/v3.2-ember2024/availtr_v3.2_speedy.onnx": {"dim": 1537, "auc": 0.99941, "note": "ONNX 校验（8000 样本），与 torch 最大差 1.55e-06"},
    # ---- M1 混合蒸馏 ----
    "models/m1/availtr_m1_best.pt": {"dim": 1537, "auc": 0.98271, "tpr@1e-3": 0.8205, "note": "M1 / 9 教师混合蒸馏（Max_init 初始化）/ 训练集含 Win64/Win32 验证周，指标偏乐观；误报审计显示真实 PE 0 误报"},
    "models/m1/availtr_m1_int8.pt": {"dim": 1537, "auc": 0.98288, "tpr@1e-3": 0.7955, "note": "M1 动态 int8，2.0 MB"},
    "models/m1/availtr_m1.onnx": {"dim": 1537, "auc": 0.98271, "note": "ONNX 校验（v32_all，8000 样本），与 torch 最大差 2.98e-07"},
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    entries = []
    for dirpath, _dirnames, filenames in os.walk(os.path.join(ROOT, "models")):
        for fn in sorted(filenames):
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, ROOT)
            meta = dict(METRICS.get(rel, {}))
            entry = {
                "path": rel,
                "bytes": os.path.getsize(full),
                "sha256": sha256(full),
                "kind": "onnx" if fn.endswith(".onnx") else "torch",
            }
            entry.update(meta)
            entries.append(entry)

    manifest = {
        "repo": "https://gitee.com/aevirtcn/windgird-model",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "feature_dims": {"v3": 1220, "v3.1": 1537, "v3.2": 1537, "m1": 1537},
        "onnx_io": {"input": "features float32[batch, dim]", "output": "score float32[batch,1] (sigmoid)"},
        "files": entries,
    }
    with open(os.path.join(ROOT, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[manifest] {len(entries)} files")

    lines = [
        "# 模型清单（VM / EMBER2024 训练线）",
        "",
        "本表由 `tools/build_manifest.py` 扫描生成，完整 sha256 见 `MANIFEST.json`。",
        "",
        "| 文件 | 维度 | 大小 | AUC | TPR@FPR=1e-3 | 说明 |",
        "|---|---|---|---|---|---|",
    ]
    for e in entries:
        size = e["bytes"] / 1024 ** 2
        auc = f"{e['auc']:.5f}" if "auc" in e else "—"
        tpr = f"{e['tpr@1e-3']:.4f}" if "tpr@1e-3" in e else "—"
        lines.append(f"| `{e['path']}` | {e.get('dim', '—')} | {size:.2f} MB | {auc} | {tpr} | {e.get('note', '')} |")
    with open(os.path.join(ROOT, "MODELS.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("[manifest] MODELS.md written")


if __name__ == "__main__":
    main()