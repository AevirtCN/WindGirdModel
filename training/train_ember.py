#!/usr/bin/env python3
"""Train Availtr V3.1 tier models on EMBER2024 Win64 cache.

Tiers (same 4-branch architecture, different stratified train fractions):
  - v3.1_ultra : 100% of Win64 train weeks (all malicious + benign)
  - v3.1_max   : 80% of each class from Win64 train weeks
  - v3.1       : 60% of each class from Win64 train weeks

Validation is always the last `--val-files` weekly files (full, unsampled) so
all tiers are directly comparable.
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

HERE = os.path.dirname(os.path.abspath(__file__))


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    n = len(xs)
    while i < n:
        j = i
        while j + 1 < n and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    n_pos = float((y == 1).sum())
    n_neg = float((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = _rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, max_fpr: float = 1e-3) -> float:
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    n_pos = max(1, (y == 1).sum())
    n_neg = max(1, (y == 0).sum())
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    fpr = fp / n_neg
    ok = fpr <= max_fpr
    if not ok.any():
        return 0.0
    return float((tp[ok] / n_pos).max())


def binary_metrics(y: np.ndarray, s: np.ndarray, thr: float = 0.5) -> dict:
    pred = (s >= thr).astype(np.int8)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    acc = (tp + tn) / max(1, len(y))
    return {
        "auc": roc_auc(y, s),
        "acc": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "tpr_at_fpr_1e3": tpr_at_fpr(y, s, 1e-3),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


class MemmapData:
    def __init__(self, feat_path: str, lab_path: str, dim: int):
        self.feat = np.load(feat_path, mmap_mode="r")
        self.lab = np.load(lab_path, mmap_mode="r")
        self.n = self.lab.shape[0]
        assert self.feat.shape == (self.n, dim), (self.feat.shape, self.n, dim)

    def batch(self, idx: np.ndarray):
        x = np.asarray(self.feat[idx], dtype=np.float32)
        y = np.asarray(self.lab[idx], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def evaluate(model, data: MemmapData, idx: np.ndarray, batch_size: int = 8192):
    model.eval()
    scores = np.empty(len(idx), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(idx), batch_size):
            part = idx[start:start + batch_size]
            x, _ = data.batch(part)
            scores[start:start + len(part)] = torch.sigmoid(model(x)).numpy()
    y = np.asarray(data.lab[idx]).astype(np.int8)
    return binary_metrics(y, scores), scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v3.1_ultra", help="output model name / tier")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out-dir", default=os.path.join(HERE, "checkpoints", "ember"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mid", type=int, default=512)
    ap.add_argument("--val-files", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit-batches", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261202)
    ap.add_argument("--backup-every", type=int, default=5)
    ap.add_argument("--max-backups", type=int, default=750)
    ap.add_argument("--patience", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logs_dir = os.path.join(args.out_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    threads = args.threads or min(8, os.cpu_count() or 4)
    torch.set_num_threads(threads)
    if threads >= 2:
        try:
            torch.set_num_interop_threads(max(1, threads // 2))
        except RuntimeError:
            pass

    with open(os.path.join(args.cache, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["dim"] == FEATURE_DIM

    data = MemmapData(
        os.path.join(args.cache, "features.f16"),
        os.path.join(args.cache, "labels.u8"),
        FEATURE_DIM,
    )

    files = meta["files"]
    val_files = max(1, min(args.val_files, len(files) - 1))
    val_start = files[-val_files]["offset"]
    full_train_idx = np.arange(0, val_start, dtype=np.int64)
    val_idx = np.arange(val_start, data.n, dtype=np.int64)

    if args.train_frac < 0.999:
        # EMBER2024 HF weekly files hold two ordered structural halves of the
        # same SHA-256 rows (static features + labels identical).  Sample at
        # the unique-file group level so both halves stay together.
        g_first: list[np.ndarray] = []
        g_second: list[np.ndarray] = []
        g_label: list[np.ndarray] = []
        paired_ok = True
        for f in files[:-val_files]:
            o, n = int(f["offset"]), int(f["rows"])
            if n % 2:
                paired_ok = False
                break
            h = n // 2
            lab_all = np.asarray(data.lab[o:o + n])
            lab1, lab2 = lab_all[:h], lab_all[h:]
            if not np.array_equal(lab1, lab2):
                paired_ok = False
                break
            g_first.append(o + np.arange(h, dtype=np.int64))
            g_second.append(o + h + np.arange(h, dtype=np.int64))
            g_label.append(lab1)
        rng = np.random.default_rng(args.seed)
        if paired_ok and g_first:
            g1 = np.concatenate(g_first)
            g2 = np.concatenate(g_second)
            gy = np.concatenate(g_label)
            picked = []
            total_groups = len(gy)
            for cls in (0, 1):
                cls_mask = np.nonzero(gy == cls)[0]
                n_keep = max(1, int(round(len(cls_mask) * args.train_frac)))
                pick = rng.choice(cls_mask, size=n_keep, replace=False)
                picked.append(g1[pick])
                picked.append(g2[pick])
                print(f"[sample] class={cls} groups={len(cls_mask)} keep_groups={n_keep} frac={args.train_frac}", flush=True)
            train_idx = np.sort(np.concatenate(picked)).astype(np.int64)
            print(f"[sample] paired SHA-duplicate halves kept together; groups={total_groups} "
                  f"rows={len(train_idx)}", flush=True)
        else:
            print("[sample] WARN: weekly halves are not paired; falling back to per-row sampling", flush=True)
            y_train_lab = np.asarray(data.lab[full_train_idx])
            picked = []
            for cls in (0, 1):
                cls_idx = full_train_idx[y_train_lab == cls]
                n_keep = max(1, int(round(len(cls_idx) * args.train_frac)))
                pick = rng.choice(cls_idx, size=n_keep, replace=False)
                picked.append(pick)
                print(f"[sample] class={cls} total={len(cls_idx)} keep={n_keep} frac={args.train_frac}", flush=True)
            train_idx = np.sort(np.concatenate(picked)).astype(np.int64)
    else:
        train_idx = full_train_idx

    print(f"[data] cache={args.cache} total={data.n} train={len(train_idx)} "
          f"(sample_frac={args.train_frac}) val={len(val_idx)} (最后 {val_files} 周作为验证集)", flush=True)
    print(f"[data] val_pos={int(np.asarray(data.lab[val_idx]).sum())}", flush=True)

    model = AvailtrV31Ultra(width=args.width, hidden=args.hidden, mid=args.mid, dropout=args.dropout)
    print(f"[model] {args.name} params={count_params(model):,} threads={threads}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch)
    if args.limit_batches:
        steps_per_epoch = min(steps_per_epoch, args.limit_batches)
    total_steps = steps_per_epoch * args.epochs

    def lr_lambda(step: int) -> float:
        if step < args.warmup:
            return max(1e-3, step / max(1, args.warmup))
        prog = (step - args.warmup) / max(1, total_steps - args.warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    start_epoch = 0
    best_auc = -1.0
    no_improve = 0
    global_step = 0
    last_path = os.path.join(args.out_dir, f"{args.name}_last.pt")
    best_path = os.path.join(args.out_dir, f"{args.name}_best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        best_auc = ck.get("best_auc", -1.0)
        global_step = ck.get("step", 0)
        no_improve = ck.get("no_improve", 0)
        print(f"[resume] epoch={start_epoch} best_auc={best_auc:.4f}", flush=True)

    loss_fn = nn.BCEWithLogitsLoss()
    log_path = os.path.join(logs_dir, f"train_{args.name}.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("step,epoch,loss,lr,elapsed_s\n")
    metrics_path = os.path.join(logs_dir, f"metrics_{args.name}.jsonl")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        perm = np.random.permutation(train_idx)
        running = 0.0
        t0 = time.time()
        seen = 0
        for step, start in enumerate(range(0, len(perm), args.batch)):
            if args.limit_batches and step >= args.limit_batches:
                break
            idx = perm[start:start + args.batch]
            x, y = data.batch(idx)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            global_step += 1
            seen += len(idx)
            running += loss.item()
            if (step + 1) % 50 == 0:
                avg = running / 50
                running = 0.0
                lr_now = sched.get_last_lr()[0]
                elapsed = time.time() - t0
                print(
                    f"[train:{args.name}] ep{epoch + 1}/{args.epochs} step {step + 1}/{steps_per_epoch} "
                    f"loss={avg:.4f} lr={lr_now:.2e} {seen / elapsed:.0f} smp/s "
                    f"eta={(steps_per_epoch - step - 1) * elapsed / (step + 1) / 60:.1f}min",
                    flush=True,
                )
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(f"{global_step},{epoch + 1},{avg:.6f},{lr_now:.8f},{elapsed:.1f}\n")

        metrics, _ = evaluate(model, data, val_idx)
        print(
            f"[eval:{args.name}] epoch {epoch + 1} auc={metrics['auc']:.5f} acc={metrics['acc']:.4f} "
            f"f1={metrics['f1']:.4f} recall={metrics['recall']:.4f} "
            f"tpr@fpr1e-3={metrics['tpr_at_fpr_1e3']:.4f} "
            f"cm=[tp={metrics['tp']} fp={metrics['fp']} tn={metrics['tn']} fn={metrics['fn']}]",
            flush=True,
        )
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"model": args.name, "epoch": epoch + 1, **metrics}) + "\n")

        ck = {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "epoch": epoch,
            "step": global_step,
            "best_auc": max(best_auc, metrics["auc"]),
            "metrics": metrics,
            "config": {
                "model_name": args.name, "dataset": "EMBER2024 Win64_train", "train_frac": args.train_frac,
                "width": args.width, "hidden": args.hidden, "mid": args.mid,
                "dropout": args.dropout, "dim": FEATURE_DIM, "batch": args.batch,
                "lr": args.lr, "wd": args.wd, "seed": args.seed,
                "train_rows": int(len(train_idx)), "val_rows": int(len(val_idx)),
                "val_files": val_files,
            },
        }
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            no_improve = 0
            ck["no_improve"] = 0
            torch.save(ck, best_path)
            print(f"[ckpt:{args.name}] best updated auc={best_auc:.5f} -> {best_path}", flush=True)
        else:
            no_improve += 1
            ck["no_improve"] = no_improve
            print(f"[watch:{args.name}] no improvement #{no_improve} (best={best_auc:.5f})", flush=True)
        torch.save(ck, last_path)
        if args.backup_every > 0 and (epoch + 1) % args.backup_every == 0:
            bdir = os.path.join(args.out_dir, "backups")
            os.makedirs(bdir, exist_ok=True)
            bpath = os.path.join(bdir, f"{args.name}_ep{epoch + 1:03d}_auc_{metrics['auc']:.5f}.pt")
            torch.save(ck, bpath)
            print(f"[backup:{args.name}] {bpath}", flush=True)
            bfiles = sorted(os.listdir(bdir))
            if len(bfiles) > args.max_backups:
                for old in bfiles[: len(bfiles) - args.max_backups]:
                    os.remove(os.path.join(bdir, old))
        if no_improve >= args.patience:
            print(f"[early-stop:{args.name}] no improvement for {no_improve} epochs; best_auc={best_auc:.5f}", flush=True)
            break

    print(f"[done:{args.name}] best_auc={best_auc:.5f} checkpoints -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()