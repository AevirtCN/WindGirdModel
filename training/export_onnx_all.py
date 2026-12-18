"""统一导出 ONNX：同时支持 V3 / V3 mini（1220 维）与 V3.1 各档（1537 维）。

用法：
    python3 training/export_onnx_all.py --ckpt models/v3/v3_best.pt --out out/v3.onnx
自动从 checkpoint 的 config 里判断模型族与维度。
"""
from __future__ import annotations

import argparse
import os

import torch


class _Wrap(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(x)).unsqueeze(1)


def load_model(ckpt: str) -> tuple[torch.nn.Module, int]:
    from model import AvailtrV31Ultra
    from model_v3 import build_v3

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    dim = int(cfg.get("dim", 1537))
    if cfg.get("model_name", "").startswith("v3") and dim == 1220:
        model = build_v3(cfg.get("kind", "base"))
    else:
        model = AvailtrV31Ultra(width=cfg["width"], hidden=cfg["hidden"], mid=cfg["mid"])
    model.load_state_dict(ck["model"])
    model.eval()
    return model, dim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, dim = load_model(args.ckpt)
    wrapper = _Wrap(model).eval()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.onnx.export(
        wrapper,
        torch.zeros(2, dim, dtype=torch.float32),
        args.out,
        input_names=["features"],
        output_names=["score"],
        dynamic_axes={"features": {0: "batch"}, "score": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    size_mb = os.path.getsize(args.out) / 1024 ** 2
    print(f"[onnx] {args.out}  dim={dim}  {size_mb:.2f} MB")


if __name__ == "__main__":
    main()