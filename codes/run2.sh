#!/bin/bash

# 设置默认的 epochs 参数
epochs=20

# 定义任务及其对应的 dataset
tasks_and_datasets=(
    "driver-dnf rel-f1"
    "driver-top3 rel-f1"
    "driver-position rel-f1"
    "user-churn rel-amazon"
    "user-ltv rel-amazon"
    "item-ltv rel-amazon"
    "item-churn rel-amazon"

)

# 循环遍历任务及其对应的 dataset
for item in "${tasks_and_datasets[@]}"; do
    # 分割 task 和 dataset
    task=$(echo $item | cut -d ' ' -f 1)
    dataset=$(echo $item | cut -d ' ' -f 2)
    
    # 输出当前正在执行的参数
    echo "Running with dataset: $dataset"
    echo "Running with task: $task"
    echo "Training for $epochs epochs."
    
    # 执行 Python 脚本并保存输出至文件
    python gnn_node_top5_2.py --dataset "$dataset" --task "$task" --epochs "$epochs" > "outputs/${dataset}_${task}_woenc2.txt"
    
    # 可选：如果你想在每次任务后加入一些延迟（例如，防止过度占用资源），可以取消下面的注释
    # sleep 2
done
