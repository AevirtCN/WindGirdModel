#!/usr/bin/env bash
set -euo pipefail
cd /home/user/Doubao/chats/38457971179184386/ember-work
STATUS=logs/pipeline_status.log
say(){ echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
# wait until the tier chain is finished (v3.1_max + v3.1)
while pgrep -f 'bash run_tiers.sh' >/dev/null 2>&1; do sleep 10; done
if ! grep -q 'ALL TIERS DONE' logs/run_tiers2.log; then say 'ERROR: tiers did not finish cleanly'; exit 1; fi

say 'STAGE v3.1_lite: distill Ultra -> Lite(init Max), 3 epochs'
python3 -u training/distill.py --name v3.1_lite --teacher models/ember/v3.1_ultra_best.pt \
  --init models/ember/v3.1_max_best.pt --cache cache/win64 --out-dir models/ember \
  --epochs 3 --lr 3e-4 --batch 1024 --threads 2 --alpha 0.7 --temperature 2.0 --resume > logs/distill_v31_lite.log 2>&1
python3 -u training/quantize_ember.py --ckpt models/ember/v3.1_lite_best.pt --cache cache/win64 \
  --out models/ember/v3.1_lite_int8.pt --sample 80000 > logs/quant_v31_lite.log 2>&1
say 'STAGE v3.1_lite done'

say 'STAGE build cache/win32'
python3 -u training/build_dataset_ember.py --root datasets/Win32_train --out cache/win32 --workers 2 > logs/build_win32.log 2>&1
say 'STAGE build cache/pdf'
python3 -u training/build_dataset_ember.py --root datasets/PDF_train --out cache/pdf --workers 2 > logs/build_pdf.log 2>&1
say 'STAGE merge caches'
python3 -u training/merge_caches.py --out cache/win64win32 --caches cache/win64 cache/win32 > logs/merge_win64win32.log 2>&1
python3 -u training/merge_caches.py --out cache/v32_all --caches cache/win64 cache/win32 cache/pdf \
  --extra-x /home/user/thezoo-work/ember/thezoo_X.f16.npy --extra-label 1 > logs/merge_v32_all.log 2>&1
say 'STAGE caches done'

say 'STAGE train v3.2_ultra'
python3 -u training/train_ember.py --name v3.2_ultra --cache cache/win64win32 --out-dir models/ember \
  --epochs 6 --train-frac 1.0 --threads 2 --resume --backup-every 5 --patience 2 > logs/train_v32_ultra.log 2>&1
say 'STAGE v3.2_ultra done'

say 'STAGE train v3.2_turbo (win64+win32+pdf+thezoo)'
python3 -u training/train_ember.py --name v3.2_turbo --cache cache/v32_all --out-dir models/ember \
  --epochs 6 --train-frac 1.0 --threads 2 --resume --backup-every 5 --patience 2 > logs/train_v32_turbo.log 2>&1
say 'STAGE v3.2_turbo done'

say 'STAGE train v3.2_max init 80%'
python3 -u training/train_ember.py --name v3.2_max_init --cache cache/win64win32 --out-dir models/ember \
  --epochs 6 --train-frac 0.8 --threads 2 --resume --backup-every 5 --patience 2 > logs/train_v32_max_init.log 2>&1
say 'STAGE distill v3.2_max from Turbo'
python3 -u training/distill.py --name v3.2_max --teacher models/ember/v3.2_turbo_best.pt \
  --init models/ember/v3.2_max_init_best.pt --cache cache/win64win32 --out-dir models/ember \
  --epochs 3 --lr 3e-4 --batch 1024 --threads 2 --alpha 0.7 --temperature 2.0 --resume > logs/distill_v32_max.log 2>&1
say 'STAGE v3.2_max done'

say 'STAGE train v3.2 60%'
python3 -u training/train_ember.py --name v3.2 --cache cache/win64win32 --out-dir models/ember \
  --epochs 6 --train-frac 0.6 --threads 2 --resume --backup-every 5 --patience 2 > logs/train_v32.log 2>&1
say 'STAGE v3.2 done'

say 'STAGE distill v3.2_speedy from Turbo + int8'
python3 -u training/distill.py --name v3.2_speedy --teacher models/ember/v3.2_turbo_best.pt \
  --init models/ember/v3.2_turbo_best.pt --cache cache/win64win32 --out-dir models/ember \
  --epochs 2 --lr 1e-4 --batch 1024 --threads 2 --alpha 0.7 --temperature 2.0 --resume > logs/distill_v32_speedy.log 2>&1
python3 -u training/quantize_ember.py --ckpt models/ember/v3.2_speedy_best.pt --cache cache/win64win32 \
  --out models/ember/v3.2_speedy_int8.pt --sample 80000 > logs/quant_v32_speedy.log 2>&1
say 'ALL V3.2 STAGES DONE'
