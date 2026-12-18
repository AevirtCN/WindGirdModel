#!/usr/bin/env bash
set -euo pipefail
cd /home/user/Doubao/chats/38457971179184386/ember-work
mkdir -p models/ember logs
for spec in "v3.1_ultra 1.0" "v3.1_max 0.8" "v3.1 0.6"; do
  set -- $spec
  name="$1"
  frac="$2"
  echo "========== [tier] start $name train_frac=$frac $(date '+%F %T') =========="
  python3 -u training/train_ember.py \
    --name "$name" \
    --cache cache/win64 \
    --out-dir models/ember \
    --epochs 6 \
    --train-frac "$frac" \
    --threads 2 \
    --resume
  echo "========== [tier] done $name $(date '+%F %T') =========="
done
echo "========== ALL TIERS DONE $(date '+%F %T') =========="