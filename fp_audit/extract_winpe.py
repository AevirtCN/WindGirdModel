import json, os, sys, time, warnings
import numpy as np, pefile
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "training"))
from extract_ember import features_of
pool = json.load(open(os.path.join(HERE, "win_pe_pool.json")))
n = len(pool); X = np.zeros((n, 1537), dtype=np.float32); ok = np.zeros(n, dtype=bool)
cls = []
t0 = time.time()
for i, o in enumerate(pool):
    try:
        v = features_of(o["path"]); v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        X[i] = v; ok[i] = True
        try:
            pe = pefile.PE(o["path"], fast_load=True); pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_COM_DESCRIPTOR"]])
            dd = pe.OPTIONAL_HEADER.DATA_DIRECTORY[14]
            managed = bool(dd.VirtualAddress != 0 and dd.Size > 0); mach = pe.FILE_HEADER.Machine
            has_imports = False
            cls.append({"managed": managed, "x64": mach == 0x8664, "x86": mach == 0x14c}); pe.close()
        except Exception:
            cls.append({"managed": None, "x64": False, "x86": False})
    except Exception as e:
        print("ERR", o["path"], e, flush=True); cls.append({})
    if (i + 1) % 50 == 0: print(f"[winpe] {i+1}/{n} ok={int(ok.sum())} {time.time()-t0:.0f}s", flush=True)
np.save(os.path.join(HERE, "win_pe_X.npy"), X); np.save(os.path.join(HERE, "win_pe_ok.npy"), ok)
json.dump(cls, open(os.path.join(HERE, "win_pe_cls.json"), "w"))
print(f"[winpe] done ok={int(ok.sum())}/{n} {time.time()-t0:.0f}s", flush=True)
