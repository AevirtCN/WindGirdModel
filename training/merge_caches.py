#!/usr/bin/env python3
"""Merge existing EMBER feature caches into one time-ordered cache.

Train rows: all non-validation weekly files from each cache, in cache order
(and optional extra positive feature matrix), then validation rows: last 4
weekly files of each cache. Output is another features.f16/labels.u8/meta.json
cache consumable by train_ember.py / distill.py / quantize_ember.py.
"""
from __future__ import annotations

import argparse, json, os, shutil
import numpy as np
from features import FEATURE_DIM

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--caches', nargs='+', required=True)
    ap.add_argument('--extra-x', default='')
    ap.add_argument('--extra-label', type=int, default=1)
    ap.add_argument('--val-files', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plan = []  # (source, offset, rows, name, pos, split)
    for cp in a.caches:
        meta = json.load(open(os.path.join(cp, 'meta.json'), encoding='utf-8'))
        files = meta['files']
        vf = max(1, min(a.val_files, len(files) - 1))
        for f in files[:-vf]:
            plan.append((cp, int(f['offset']), int(f['rows']), f['file'], int(f['pos']), 'train'))
    extra = None
    if a.extra_x:
        ex = np.load(a.extra_x); assert ex.shape[1] == FEATURE_DIM, ex.shape
        extra = ex
        plan.append(('extra', 0, int(ex.shape[0]), os.path.basename(a.extra_x), int(ex.shape[0]), 'train'))
    for cp in a.caches:
        meta = json.load(open(os.path.join(cp, 'meta.json'), encoding='utf-8'))
        files = meta['files']; vf = max(1, min(a.val_files, len(files) - 1))
        for f in files[-vf:]:
            plan.append((cp, int(f['offset']), int(f['rows']), f['file'], int(f['pos']), 'val'))
    total = sum(p[2] for p in plan)
    feat = np.lib.format.open_memmap(os.path.join(a.out, 'features.f16'), mode='w+', dtype=np.float16, shape=(total, FEATURE_DIM))
    lab = np.lib.format.open_memmap(os.path.join(a.out, 'labels.u8'), mode='w+', dtype=np.uint8, shape=(total,))
    src = {cp: (np.load(os.path.join(cp, 'features.f16'), mmap_mode='r'), np.load(os.path.join(cp, 'labels.u8'), mmap_mode='r')) for cp in a.caches}
    out_files = []; off = 0
    for cp, o, n, name, pos, split in plan:
        if cp == 'extra':
            x = extra; y = np.full(n, a.extra_label, dtype=np.uint8)
        else:
            f, l = src[cp]; x = f[o:o+n]; y = l[o:o+n]
        feat[off:off+n] = x; lab[off:off+n] = y
        out_files.append({'file': name, 'rows': n, 'pos': int(y.sum()), 'offset': off, 'split': split})
        print(f'[merge] {split} {name[:48]:48s} rows={n} pos={int(y.sum())} off={off}', flush=True)
        off += n
    feat.flush(); lab.flush()
    meta = {'dim': FEATURE_DIM, 'total': int(total), 'positive': int(lab.sum()), 'files': out_files,
            'sources': a.caches + ([a.extra_x] if a.extra_x else []),
            'built_at': __import__('time').strftime('%Y-%m-%d %H:%M:%S')}
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(f'[merge] done total={total} pos={meta["positive"]}', flush=True)

if __name__ == '__main__': main()
