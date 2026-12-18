#!/usr/bin/env python3
"""解压 theZoo 全部家族样本（zip: 密码 infected；两个伪装成 .zip 的 RAR 走 unrar）。"""
import os, sys, glob, json, subprocess, zipfile, traceback

BASE = "/home/user/thezoo-work"
SRC = f"{BASE}/theZoo/malware/Binaries"
DST = f"{BASE}/extracted"
UNRAR = f"{BASE}/bin/rar/unrar"

os.makedirs(DST, exist_ok=True)
manifest = []
fails = []

families = sorted(d for d in os.listdir(SRC) if os.path.isdir(os.path.join(SRC, d)))
for i, fam in enumerate(families, 1):
    fdir = os.path.join(SRC, fam)
    out = os.path.join(DST, fam)
    os.makedirs(out, exist_ok=True)

    pwd = b"infected"
    pfile = glob.glob(os.path.join(fdir, "*.pass"))
    if pfile:
        try:
            pwd = open(pfile[0], "rb").read().strip() or b"infected"
        except Exception:
            pass

    archives = sorted(glob.glob(os.path.join(fdir, "*.zip")) + glob.glob(os.path.join(fdir, "*.rar")))
    files = []
    for arc in archives:
        head = open(arc, "rb").read(8)
        is_rar = head.startswith(b"Rar!")
        try:
            if is_rar:
                r = subprocess.run([UNRAR, "x", "-o+", "-p" + pwd.decode("utf-8", "ignore"), arc, out + "/"],
                                   capture_output=True, timeout=120)
                if r.returncode not in (0, 1):
                    raise RuntimeError(r.stdout.decode("utf-8", "ignore")[-300:] + r.stderr.decode("utf-8", "ignore")[-300:])
            else:
                with zipfile.ZipFile(arc) as z:
                    for info in z.infolist():
                        if info.is_dir():
                            continue
                        data = z.read(info, pwd=pwd)
                        name = os.path.basename(info.filename).replace("/", "_") or "sample"
                        # 重名加序号
                        target = os.path.join(out, name)
                        if os.path.exists(target):
                            target = os.path.join(out, f"{name}.{len(files)}")
                        with open(target, "wb") as fh:
                            fh.write(data)
        except Exception as e:
            fails.append({"family": fam, "archive": os.path.basename(arc), "error": str(e)[:300]})
            continue

    files = [f for f in sorted(os.listdir(out)) if os.path.isfile(os.path.join(out, f))]
    manifest.append({"family": fam, "files": len(files),
                     "bytes": sum(os.path.getsize(os.path.join(out, f)) for f in files)})
    if i % 20 == 0 or i == len(families):
        print(f"[{i}/{len(families)}] 累计文件 {sum(m['files'] for m in manifest)}", flush=True)

json.dump(manifest, open(f"{BASE}/manifest_extract.json", "w"), indent=1, ensure_ascii=False)
print("\n家族数:", len(manifest), "文件总数:", sum(m["files"] for m in manifest),
      "总字节:", sum(m["bytes"] for m in manifest))
print("空家族:", [m["family"] for m in manifest if m["files"] == 0])
print("失败:", json.dumps(fails, ensure_ascii=False, indent=1) if fails else "无")