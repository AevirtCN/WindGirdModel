#!/usr/bin/env python3
"""用 7-Zip 补齐 Python zipfile 解不了的家族（Deflate64 / PPMd 等）。"""
import os, glob, json, subprocess

BASE = "/home/user/thezoo-work"
SRC = f"{BASE}/theZoo/malware/Binaries"
DST = f"{BASE}/extracted"
SEVEN = f"{BASE}/bin/7zz"

targets = ["AndroRat_6Dec2013", "Coll.CozyBear", "Coll.DarkHydrus", "Dropper.Taleret", "NOBELIUM",
           "Proteus", "Raccoon.Stealer.v2", "Ransomware.Hive", "Ransomware.XData", "Ransomware.YggGuru",
           "Trojan.Tapaoux", "Win32.GreenBug", "Win32.Pay2Key.B", "Win32.Turla.V1", "Win32.ValeforBeta",
           "WinX.HiddenCobra.Supply", "WinX.SUNBURST", "WinX.SignSight"]

ok, bad = [], []
for fam in targets:
    fdir = os.path.join(SRC, fam)
    out = os.path.join(DST, fam)
    os.makedirs(out, exist_ok=True)
    pwd = "infected"
    pf = glob.glob(os.path.join(fdir, "*.pass"))
    if pf:
        pwd = open(pf[0]).read().strip() or "infected"
    arcs = sorted(glob.glob(os.path.join(fdir, "*.zip")) + glob.glob(os.path.join(fdir, "*.rar")))
    for arc in arcs:
        # 7z 对 zip 内的密码：-p。使用 -y 覆盖，-aoa
        r = subprocess.run([SEVEN, "x", arc, f"-o{out}", f"-p{pwd}", "-y", "-bso0", "-bsp0"],
                           capture_output=True, timeout=1800)
        if r.returncode != 0:
            bad.append((fam, os.path.basename(arc), r.returncode, r.stderr.decode("utf-8", "ignore")[-200:]))
        else:
            ok.append(fam)

for fam in targets:
    out = os.path.join(DST, fam)
    n = len([f for f in os.listdir(out) if os.path.isfile(os.path.join(out, f))]) if os.path.isdir(out) else 0
    print(f"{fam:28s} -> {n} files")

print("\n成功:", len(ok), "失败:", bad if bad else "无")