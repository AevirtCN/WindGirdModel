#!/usr/bin/env python3
"""Download and extract the EMBER2024 training splits we train on."""
import argparse
import os
import shutil
import sys
import time
import zipfile

from huggingface_hub import hf_hub_download

ROOT = os.path.dirname(os.path.abspath(__file__))
DL = os.path.join(ROOT, "downloads")
DS = os.path.join(ROOT, "datasets")

ap = argparse.ArgumentParser()
ap.add_argument("file_type", choices=["Win64", "Win32", "PDF"])
args = ap.parse_args()

os.makedirs(DL, exist_ok=True)
target = os.path.join(DS, f"{args.file_type}_train")
os.makedirs(target, exist_ok=True)
zip_name = f"{args.file_type}_train.zip"

t0 = time.time()
print(f"[{args.file_type}] downloading {zip_name} ...", flush=True)
zp = hf_hub_download(
    repo_id="joyce8/EMBER2024",
    filename=zip_name,
    repo_type="dataset",
    local_dir=DL,
)
print(f"[{args.file_type}] downloaded {zp} size={os.path.getsize(zp)} in {time.time()-t0:.0f}s", flush=True)

jsonls = [f for f in os.listdir(target) if f.endswith(".jsonl")]
if len(jsonls) == 0:
    print(f"[{args.file_type}] extracting to {target} ...", flush=True)
    t1 = time.time()
    with zipfile.ZipFile(zp) as z:
        z.extractall(target)
    print(f"[{args.file_type}] extracted in {time.time()-t1:.0f}s", flush=True)
else:
    print(f"[{args.file_type}] already has {len(jsonls)} jsonl files, skip extraction", flush=True)

files = sorted(f for f in os.listdir(target) if f.endswith(".jsonl"))
total = sum(os.path.getsize(os.path.join(target, f)) for f in files)
print(f"[{args.file_type}] DONE files={len(files)} bytes={total} ({total/1024**3:.2f} GiB) elapsed={time.time()-t0:.0f}s", flush=True)