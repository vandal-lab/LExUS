#!/bin/bash
# Fine-tunes Mask4Former3D trained on inliers only (checkpoints/mask4former_inliers.ckpt) with LiDAR outlier exposure.
# The paper model was trained with DDP on 2 GPUs (24 GB each), batch size 3 per GPU.
# To resume an interrupted run, launch again with the same general.experiment_name.
set -e
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=12
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}

python main.py general.mode=train "$@"
