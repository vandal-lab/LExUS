#!/bin/bash
# Model trained on SemanticKITTI without the 'other-vehicle' class, evaluated on sequence 08 with
# other-vehicle as the unknown class.
# Usage: bash scripts/eval_kitti_other_vehicle.sh [checkpoint] [experiment_name]
set -e
cd "$(dirname "$0")/.."
CKPT=${1:-checkpoints/lexus_kitti_other_vehicle.ckpt}
EXP=${2:-lexus_kitti_other_vehicle_test}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

python main.py --config-name lexus_kitti_other_vehicle general.mode=test general.experiment_name=$EXP \
    general.ckpt_path="'$CKPT'"
python -m eval.compute_point_level_ood_kitti_other_vehicle --data-dir data/stu/validation \
    --pred-dir saved/$EXP/msp --output saved/$EXP/detection_metrics.json
