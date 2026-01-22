#!/usr/bin/env bash

# 运行 10 次
for run in {1..10}; do
  python gnn_node_top5_2.py \
    --dataset rel-trial \
    --task study-adverse \
    --batch_size 128 \
    --num_neighbors 64 \
    --epochs 20 > "outputs/${run}_rel_trial_study_adverse.txt"
done