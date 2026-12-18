"""校验导出的 ONNX 与 PyTorch 权重在验证集上是否一致（AUC 对比）。

用法：python3 training/verify_onnx.py --ckpt models/v3/v3_best.pt --onnx export/availtr_v3.onnx --cache cache/v3_1220 --sample 20000
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import roc_auc_score

from export_onnx_all import load_model


def val_rows(cache: str) -> tuple[int, int, np.ndarray, np.ndarray]:
    with open(os.path.join(cache, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    files = meta["files"]
    val_files = 1 if len(files) <= 4 else 4
    start = int(files[-val_files]["offset"])
    dim = int(meta["dim"])
    feat = np.load(os.path.join(cache, "features.f16"), mmap_mode="r")
    lab = np.load(os.path.join(cache, "labels.u8"), mmap_mode="r")
    return start, dim, feat, lab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--sample", type=int, default=20000)
    args = ap.parse_args()

    start, dim, feat, lab = val_rows(args.cache)
    idx = np.arange(start, feat.shape[0])
    if len(idx) > args.sample:
        idx = np.random.default_rng(0).choice(idx, args.sample, replace=False)
        idx.sort()
    X = np.asarray(feat[idx], dtype=np.float32)
    y = np.asarray(lab[idx], dtype=np.int64)

    model, mdim = load_model(args.ckpt)
    assert mdim == dim, (mdim, dim)
    with torch.no_grad():
        p_torch = torch.sigmoid(model(torch.from_numpy(X))).numpy()

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    p_onnx = sess.run(None, {"features": X})[0].reshape(-1)

    diff = float(np.abs(p_torch - p_onnx).max())
    print(
        f"{os.path.basename(args.onnx)}: n={len(y)} auc_torch={roc_auc_score(y, p_torch):.5f} "
        f"auc_onnx={roc_auc_score(y, p_onnx):.5f} max|diff|={diff:.2e}"
    )


if __name__ == "__main__":
    main()