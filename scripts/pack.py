#!/usr/bin/env python3
"""把 pkl 每 5 个打成一个 zip，用 zip 支持的最小体积算法。"""
import os, json, zipfile, time
import numpy as np

BASE = "/home/user/thezoo-work"
PKL = f"{BASE}/pkl"
OUT = "/home/user/Doubao/chats/38457971179184386/thezoo-pkl-bundles"
os.makedirs(OUT, exist_ok=True)

index = json.load(open(f"{PKL}/index.json"))
index.sort(key=lambda r: r["family"].lower())

GROUPS = [index[i:i + 5] for i in range(0, len(index), 5)]
print(f"{len(index)} 个 pkl -> {len(GROUPS)} 个 zip")


def write_zip(path, members, method):
    with zipfile.ZipFile(path, "w", compression=method, allowZip64=True) as z:
        for p in members:
            z.write(p, arcname=os.path.basename(p), compress_type=method)


# 先用第一组实测三种算法，确认"最小"不是拍脑袋
probe = [os.path.join(PKL, r["pkl"]) for r in GROUPS[0]]
for name, m in [("deflate-9", zipfile.ZIP_DEFLATED), ("bzip2-9", zipfile.ZIP_BZIP2), ("lzma", zipfile.ZIP_LZMA)]:
    tmp = f"/tmp/probe_{name}.zip"
    if m == zipfile.ZIP_DEFLATED:
        with zipfile.ZipFile(tmp, "w", compression=m, compresslevel=9) as z:
            for p in probe:
                z.write(p, os.path.basename(p))
    else:
        write_zip(tmp, probe, m)
    print(f"  {name:10s} {os.path.getsize(tmp)/1024:8.1f} KB")

METHOD = zipfile.ZIP_LZMA
manifest = []
t0 = time.time()
for gi, group in enumerate(GROUPS, 1):
    members = [os.path.join(PKL, r["pkl"]) for r in group]
    name = f"thezoo-family-pkl-part{gi:02d}.zip"
    path = os.path.join(OUT, name)
    extra = []
    if gi == 1:
        extra = [f"{PKL}/index.json"]
        members = extra + members
    write_zip(path, members, METHOD)
    manifest.append({"zip": name, "families": [r["family"] for r in group],
                     "pkl_count": len(group), "bytes": os.path.getsize(path)})
    if gi % 10 == 0 or gi == len(GROUPS):
        print(f"[{gi}/{len(GROUPS)}] {name}  {os.path.getsize(path)/1024:.0f} KB  ({time.time()-t0:.0f}s)", flush=True)

json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1, ensure_ascii=False)
total = sum(m["bytes"] for m in manifest)
raw = sum(os.path.getsize(os.path.join(PKL, r["pkl"])) for r in index)
print(f"\n打包完成：{len(manifest)} 个 zip，合计 {total/1e6:.1f} MB（原始 pkl {raw/1e6:.1f} MB，压缩率 {total/raw*100:.1f}%）")
print("输出目录：", OUT)