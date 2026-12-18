#!/usr/bin/env python3
"""Knowledge distillation for Availtr V3.1 / V3.2 family.

Teacher (fp32) -> student (same architecture, optionally initialized from a
tier checkpoint), using soft targets + hard labels. Supports one or more
feature caches (Win64 / Win32 / PDF / external), time-sliced validation and
periodic backups every --backup-every epochs (pruned to --max-backups).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

from features import FEATURE_DIM
from model import AvailtrV31Ultra, count_params
from train_ember import binary_metrics, roc_auc


class Cache:
    def __init__(self, path: str):
        with open(os.path.join(path, "meta.json"), "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        self.feat = np.load(os.path.join(path, "features.f16"), mmap_mode="r")
        self.lab = np.load(os.path.join(path, "labels.u8"), mmap_mode="r")
        assert self.feat.shape[1] == FEATURE_DIM, self.feat.shape
        self.n = int(self.lab.shape[0])

    def batch(self, idx: np.ndarray):
        return (torch.from_numpy(np.asarray(self.feat[idx], dtype=np.float32)),
                torch.from_numpy(np.asarray(self.lab[idx], dtype=np.float32)))


class MultiData:
    def __init__(self, paths: list[str], val_files: int):
        self.caches = [Cache(p) for p in paths]
        self.offsets = []
        off = 0
        train_idx, val_idx = [], []
        for c in self.caches:
            self.offsets.append(off)
            files = c.meta["files"]
            vf = max(1, min(val_files, len(files) - 1))
            vs = int(files[-vf]["offset"])
            train_idx.append(np.arange(off, off + vs, dtype=np.int64))
            val_idx.append(np.arange(off + vs, off + c.n, dtype=np.int64))
            off += c.n
        self.n = off
        self.train_idx_all = np.concatenate(train_idx)
        self.val_idx = np.concatenate(val_idx)
        self.labels = np.concatenate([np.asarray(c.lab) for c in self.caches])

    def batch(self, idx: np.ndarray):
        xs, ys = [], []
        for c, base in zip(self.caches, self.offsets):
            m = (idx >= base) & (idx < base + c.n)
            if m.any():
                x, y = c.batch(idx[m] - base)
                xs.append(x); ys.append(y)
        if len(xs) == 1:
            return xs[0], ys[0]
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)


def load_model(ckpt_path: str, dropout: float | None = None):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    m = AvailtrV31Ultra(width=cfg.get("width", 256), hidden=cfg.get("hidden", 1024),
                        mid=cfg.get("mid", 512),
                        dropout=cfg.get("dropout", 0.15) if dropout is None else dropout)
    m.load_state_dict(ck["model"] if "model" in ck else ck)
    return m, ck


@torch.no_grad()
def predict(model, data: MultiData, idx: np.ndarray, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = np.empty(len(idx), dtype=np.float32)
    for s in range(0, len(idx), batch):
        x, _ = data.batch(idx[s:s + batch])
        out[s:s + len(x)] = torch.sigmoid(model(x)).numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--init", default="", help="student init checkpoint (optional)")
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--out-dir", default="models")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.7, help="soft-loss weight")
    ap.add_argument("--val-files", type=int, default=4)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--backup-every", type=int, default=5)
    ap.add_argument("--max-backups", type=int, default=750)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logs_dir = os.path.join(args.out_dir, "logs"); os.makedirs(logs_dir, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    threads = args.threads or min(8, os.cpu_count() or 4)
    torch.set_num_threads(threads)

    data = MultiData(args.cache, args.val_files)
    teacher, _ = load_model(args.teacher)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    if args.init:
        model, ick = load_model(args.init)
    else:
        model = AvailtrV31Ultra()
    print(f"[distill:{args.name}] teacher={args.teacher} init={args.init or 'scratch'} "
          f"params={count_params(model):,} rows={data.n} train={len(data.train_idx_all)} val={len(data.val_idx)}", flush=True)

    rng = np.random.default_rng(args.seed)
    if args.train_frac < 0.999:
        y = data.labels[data.train_idx_all]
        picked = []
        for cls in (0, 1):
            ci = data.train_idx_all[y == cls]
            k = max(1, int(round(len(ci) * args.train_frac)))
            picked.append(rng.choice(ci, size=k, replace=False))
        train_idx = np.sort(np.concatenate(picked))
    else:
        train_idx = data.train_idx_all

    # cache teacher soft targets once on train/val (saves ~40% per step)
    cache_file = os.path.join(args.out_dir, f".{args.name}_teacher_soft.npy")
    all_idx = np.concatenate([train_idx, data.val_idx])
    if os.path.exists(cache_file) and os.path.getsize(cache_file) == 4 * len(all_idx) + 64:
        soft = np.load(cache_file)
        print(f"[soft] loaded {cache_file}", flush=True)
    else:
        print("[soft] predicting teacher on train+val ...", flush=True)
        t0 = time.time()
        soft = predict(teacher, data, all_idx)
        np.save(cache_file, soft)
        print(f"[soft] done in {time.time()-t0:.0f}s", flush=True)
    n_tr = len(train_idx)
    soft_by_idx = {int(i): float(soft[k]) for k, i in enumerate(all_idx)} if len(all_idx) < 50_000 else None
    # faster: full array indexed by dataset row id (1M -> 4MB)
    full_soft = np.full(data.n, np.nan, dtype=np.float32)
    full_soft[all_idx] = soft

    def get_soft(idx: np.ndarray) -> np.ndarray:
        return full_soft[idx]

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, math.ceil(len(train_idx) / args.batch))
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps)))))
    bce = nn.BCEWithLogitsLoss()

    start_epoch = 0; best_auc = -1.0; no_improve = 0
    last_path = os.path.join(args.out_dir, f"{args.name}_last.pt")
    best_path = os.path.join(args.out_dir, f"{args.name}_best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1; best_auc = ck.get("best_auc", -1.0); no_improve = ck.get("no_improve", 0)
        print(f"[resume] epoch={start_epoch} best_auc={best_auc:.5f}", flush=True)

    T = args.temperature
    for epoch in range(start_epoch, args.epochs):
        model.train()
        perm = rng.permutation(train_idx)
        run = 0.0; t0 = time.time(); seen = 0
        for step, s in enumerate(range(0, len(perm), args.batch)):
            idx = perm[s:s + args.batch]
            x, y = data.batch(idx)
            tsoft = torch.from_numpy(get_soft(idx).astype(np.float32))
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            # soft-target BCE on teacher probabilities + hard-label BCE
            loss_soft = bce(logits, tsoft)
            loss_hard = bce(logits, y)
            loss = args.alpha * loss_soft + (1.0 - args.alpha) * loss_hard
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            seen += len(idx); run += loss.item()
            if (step + 1) % 100 == 0:
                elapsed = time.time() - t0
                print(f"[distill:{args.name}] ep{epoch+1}/{args.epochs} step {step+1}/{steps_per_epoch} "
                      f"loss={run/100:.4f} {seen/elapsed:.0f} smp/s eta={(len(perm)-seen)/max(1,seen/elapsed)/60:.1f}min", flush=True)
                run = 0.0
        scores = predict(model, data, data.val_idx)
        yv = data.labels[data.val_idx].astype(np.int8)
        metrics = binary_metrics(yv, scores)
        print(f"[eval:{args.name}] epoch {epoch+1} auc={metrics['auc']:.5f} acc={metrics['acc']:.4f} "
              f"f1={metrics['f1']:.4f} tpr@1e-3={metrics['tpr_at_fpr_1e3']:.4f}", flush=True)
        with open(os.path.join(logs_dir, f"metrics_{args.name}.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": args.name, "epoch": epoch + 1, **metrics}) + "\n")
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "epoch": epoch, "best_auc": max(best_auc, metrics["auc"]), "no_improve": no_improve,
              "metrics": metrics, "config": {"model_name": args.name, "dataset": "+".join(os.path.basename(p.rstrip('/')) for p in args.cache),
                "width": 256, "hidden": 1024, "mid": 512, "dropout": 0.15, "dim": FEATURE_DIM,
                "batch": args.batch, "lr": args.lr, "wd": args.wd, "seed": args.seed,
                "train_rows": len(train_idx), "val_rows": len(data.val_idx),
                "teacher": args.teacher, "init": args.init, "temperature": T, "alpha": args.alpha}}
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]; no_improve = 0; torch.save(ck, best_path)
            print(f"[ckpt:{args.name}] best auc={best_auc:.5f}", flush=True)
        else:
            no_improve += 1
        ck["no_improve"] = no_improve
        torch.save(ck, last_path)
        if args.backup_every > 0 and (epoch + 1) % args.backup_every == 0:
            bdir = os.path.join(args.out_dir, "backups"); os.makedirs(bdir, exist_ok=True)
            bp = os.path.join(bdir, f"{args.name}_ep{epoch+1:03d}_auc_{metrics['auc']:.5f}.pt")
            torch.save(ck, bp)
            bfs = sorted(os.listdir(bdir))
            for old in bfs[: max(0, len(bfs) - args.max_backups)]:
                os.remove(os.path.join(bdir, old))
            print(f"[backup:{args.name}] {bp}", flush=True)
        if no_improve >= args.patience:
            print(f"[early-stop:{args.name}] best={best_auc:.5f}", flush=True); break
    print(f"[done:{args.name}] best_auc={best_auc:.5f}", flush=True)


if __name__ == "__main__":
    main()
