#!/usr/bin/env bash

# 运行 10 次
for run in {1..10}; do
  python gnn_node_top5_2.py \
    --dataset rel-trial \
    --task study-adverse \
    --epochs 20 > "outputs/${run}_rel_trial_study_adverse_orig.txt"
done