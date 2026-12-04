#!/bin/bash
# Point-level and object-level anomaly segmentation metrics on the STU validation set (data/stu/test).
# Usage: bash scripts/test_stu.sh [checkpoint] [experiment_name]
set -e
cd "$(dirname "$0")/.."
CKPT=${1:-checkpoints/lexus_stu.ckpt}
EXP=${2:-lexus_stu_test}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# 1) per-point MSP anomaly scores -> saved/$EXP/msp/<sequence>/<frame>.txt
python main.py general.mode=test general.experiment_name=$EXP general.ckpt_path="'$CKPT'"

# 2) point-level metrics (AP, FPR@95, AUROC)
python -m eval.compute_point_level_ood --data-dir data/stu/test --pred-dir saved/$EXP/msp \
    --output saved/$EXP/detection_metrics.json

# 3) object-level metrics: threshold + DBSCAN instances, then UQ / PQ
THRESHOLD=$(python -c "import json; print(json.load(open('saved/$EXP/detection_metrics.json'))['threshold'])")
python -m eval.generate_dbscan_instances --data-dir data/stu/test --pred-dir saved/$EXP/msp \
    --output-dir saved/$EXP/instances --threshold $THRESHOLD
python -m eval.compute_object_level_ood --data-dir data/stu/test --instance-dir saved/$EXP/instances \
    --output saved/$EXP/object_metrics.json
