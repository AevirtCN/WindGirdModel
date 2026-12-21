#!/usr/bin/env python3
"""M1：全引擎混合蒸馏（多教师取平均软标签）。

教师：同一 1537 维特征空间（EMBER2024 特征）里的全部 Availtr 引擎
      V3.1 / V3.1 Max / V3.1 Ultra / V3.1 Lite / V3.2 / V3.2 Max / V3.2 Ultra /
      V3.2 Turbo / V3.2 Speedy，各自在训练+验证全量上出概率，取算术平均作为软标签。
      注：V3 / V3 mini 是 1220 维 log1p 特征空间，无法对 1537 维样本打分，不参与本混合。

学生：AvailtrV31Ultra 结构，默认用 V3.2 Max 初始化，在 cache/v32_all
      (Win64 + Win32 + PDF + theZoo) 上做 BCE(硬标签) + BCE(平均软标签) 联合训练。

用法：
  python3 training/distill_mix.py --name m1 --cache cache/v32_all --out-dir models/ember \
      --teacher models/ember/v3.1_ultra_best.pt ... --init models/ember/v3.2_max_best.pt \
      --epochs 3 --lr 2e-4 --alpha 0.7 --temperature 2.0 --threads 2 --resume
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

from distill import MultiData, load_model, predict
from features import FEATURE_DIM
from model import AvailtrV31Ultra, count_params
from train_ember import binary_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="m1")
    ap.add_argument("--teacher", nargs="+", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--cache", nargs="+", required=True)
    ap.add_argument("--out-dir", default="models/ember")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.7, help="soft-loss weight")
    ap.add_argument("--val-files", type=int, default=4)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--backup-every", type=int, default=5)
    ap.add_argument("--max-backups", type=int, default=750)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logs_dir = os.path.join(args.out_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads or 2)

    data = MultiData(args.cache, args.val_files)
    teachers = []
    for tp in args.teacher:
        m, _ = load_model(tp)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        teachers.append((tp, m))
    print(f"[mix:{args.name}] teachers={len(teachers)} rows={data.n} "
          f"train={len(data.train_idx_all)} val={len(data.val_idx)}", flush=True)
    for tp, _ in teachers:
        print(f"[mix:{args.name}]   teacher: {tp}", flush=True)

    if args.init:
        model, _ = load_model(args.init)
    else:
        model = AvailtrV31Ultra()
    print(f"[mix:{args.name}] student init={args.init or 'scratch'} params={count_params(model):,}", flush=True)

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

    all_idx = np.concatenate([train_idx, data.val_idx])
    cache_file = os.path.join(args.out_dir, f".{args.name}_teacher_soft.npy")
    if os.path.exists(cache_file) and os.path.getsize(cache_file) == 4 * len(all_idx) + 64:
        soft = np.load(cache_file)
        print(f"[soft] loaded {cache_file}", flush=True)
    else:
        print(f"[soft] averaging {len(teachers)} teachers on {len(all_idx)} rows ...", flush=True)
        t0 = time.time()
        acc = np.zeros(len(all_idx), dtype=np.float64)
        for tp, tm in teachers:
            p = predict(tm, data, all_idx).astype(np.float64)
            acc += p
            print(f"[soft]   + {os.path.basename(tp)}  mean_p={p.mean():.4f}  ({time.time()-t0:.0f}s)", flush=True)
        soft = (acc / len(teachers)).astype(np.float32)
        np.save(cache_file, soft)
        print(f"[soft] done in {time.time()-t0:.0f}s", flush=True)
    full_soft = np.full(data.n, np.nan, dtype=np.float32)
    full_soft[all_idx] = soft

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = max(1, math.ceil(len(train_idx) / args.batch))
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps)))))
    bce = nn.BCEWithLogitsLoss()

    start_epoch = 0
    best_auc = -1.0
    no_improve = 0
    last_path = os.path.join(args.out_dir, f"{args.name}_last.pt")
    best_path = os.path.join(args.out_dir, f"{args.name}_best.pt")
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch = ck["epoch"] + 1
        best_auc = ck.get("best_auc", -1.0)
        no_improve = ck.get("no_improve", 0)
        print(f"[resume] epoch={start_epoch} best_auc={best_auc:.5f}", flush=True)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        perm = rng.permutation(train_idx)
        run = 0.0
        t0 = time.time()
        seen = 0
        for step, s in enumerate(range(0, len(perm), args.batch)):
            idx = perm[s:s + args.batch]
            x, y = data.batch(idx)
            tsoft = torch.from_numpy(full_soft[idx].astype(np.float32))
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = args.alpha * bce(logits, tsoft) + (1.0 - args.alpha) * bce(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            seen += len(idx)
            run += loss.item()
            if (step + 1) % 100 == 0:
                elapsed = time.time() - t0
                print(f"[mix:{args.name}] ep{epoch+1}/{args.epochs} step {step+1}/{steps_per_epoch} "
                      f"loss={run/100:.4f} {seen/elapsed:.0f} smp/s "
                      f"eta={(len(perm)-seen)/max(1,seen/elapsed)/60:.1f}min", flush=True)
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
              "metrics": metrics,
              "config": {"model_name": args.name, "dataset": "+".join(os.path.basename(p.rstrip("/")) for p in args.cache),
                         "width": 256, "hidden": 1024, "mid": 512, "dropout": 0.15, "dim": FEATURE_DIM,
                         "batch": args.batch, "lr": args.lr, "wd": args.wd, "seed": args.seed,
                         "train_rows": len(train_idx), "val_rows": len(data.val_idx),
                         "teachers": [os.path.basename(t) for t, _ in teachers],
                         "init": args.init, "temperature": args.temperature, "alpha": args.alpha,
                         "loss": "bce(hard)+bce(mean_teacher_prob)"}}
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]; no_improve = 0
            torch.save(ck, best_path)
            print(f"[ckpt:{args.name}] best auc={best_auc:.5f}", flush=True)
        else:
            no_improve += 1
        ck["no_improve"] = no_improve
        torch.save(ck, last_path)
        if args.backup_every > 0 and (epoch + 1) % args.backup_every == 0:
            bdir = os.path.join(args.out_dir, "backups")
            os.makedirs(bdir, exist_ok=True)
            bp = os.path.join(bdir, f"{args.name}_ep{epoch+1:03d}_auc_{metrics['auc']:.5f}.pt")
            torch.save(ck, bp)
            bfs = sorted(os.listdir(bdir))
            for old in bfs[: max(0, len(bfs) - args.max_backups)]:
                os.remove(os.path.join(bdir, old))
            print(f"[backup:{args.name}] {bp}", flush=True)
        if no_improve >= args.patience:
            print(f"[early-stop:{args.name}] best={best_auc:.5f}", flush=True)
            break
    print(f"[done:{args.name}] best_auc={best_auc:.5f}", flush=True)


if __name__ == "__main__":
    main()