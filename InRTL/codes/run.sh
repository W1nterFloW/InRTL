#!/usr/bin/env bash

for i in {1..5}; do
  echo "===== Run #$i ====="
  python main.py \
    --dataset rel-f1 \
    --task driver-top3 \
done
