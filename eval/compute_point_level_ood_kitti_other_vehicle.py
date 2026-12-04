"""Point-level anomaly metrics on SemanticKITTI sequence 08 with 'other-vehicle' (raw label 20) as anomaly.

Unlabeled points (0) are ignored, every other class is an inlier, scans with fewer than 5 other-vehicle
points are skipped. Used to evaluate the model trained on SemanticKITTI without the other-vehicle class.

Usage: python -m eval.compute_point_level_ood_kitti_other_vehicle --data-dir data/stu/validation \
           --pred-dir saved/<exp>/msp
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import auc, average_precision_score, roc_curve
from tqdm import tqdm

from eval.common import convert_to_builtin_types, load_labels, load_point_cloud

OTHER_VEHICLE = 20


class PointOODMetricsCalculator:
    min_eval_distance = 0.0
    max_eval_distance = 500
    min_num_points_to_eval = 5

    def __init__(self):
        self.all_scores = []
        self.all_labels = []

    def update(self, points, scores, target):
        distances = np.linalg.norm(points, axis=1)
        inlier_labels = np.where(target != 0, 0, -1)
        processed_labels = np.where(target == OTHER_VEHICLE, 1, inlier_labels)
        processed_labels = np.where(
            (distances > self.max_eval_distance) | (distances < self.min_eval_distance), -1, processed_labels
        )
        ignore_mask = processed_labels != -1
        labels = processed_labels[ignore_mask]

        if np.sum(labels) < self.min_num_points_to_eval:
            return
        if len(scores) != len(target):
            raise ValueError(f"Prediction ({len(scores)}) and label ({len(target)}) count mismatch")

        self.all_scores.append(scores[ignore_mask])
        self.all_labels.append(labels)

    def compute_metrics(self):
        if not self.all_scores:
            return {}
        targets = np.concatenate(self.all_labels, axis=0)
        predictions = np.concatenate(self.all_scores, axis=0)

        AP = average_precision_score(y_true=targets, y_score=predictions)
        fpr, tpr, thresholds = roc_curve(y_true=targets, y_score=predictions)
        roc_auc = auc(fpr, tpr)
        fpr_best, optimal_threshold = 0, 0
        for tpr_val, fpr_val, thr in zip(tpr, fpr, thresholds):
            if tpr_val > 0.95:
                fpr_best, optimal_threshold = fpr_val, thr
                break
        return {"AP": AP * 100, "FPR95": fpr_best * 100, "AUROC": roc_auc * 100, "threshold": optimal_threshold}


def main(args):
    metrics_calculator = PointOODMetricsCalculator()
    seq_path = args.data_dir / "08"
    lidar_files = sorted((seq_path / "velodyne").glob("*.bin"))
    print(f"Processing {len(lidar_files)} scans of {seq_path}")

    for pcd_file in tqdm(lidar_files):
        points, _ = load_point_cloud(pcd_file)
        gt_sem, _ = load_labels(seq_path / "labels" / f"{pcd_file.stem}.label")
        pred_file = args.pred_dir / seq_path.name / f"{pcd_file.stem}.txt"
        if not pred_file.exists():
            raise FileNotFoundError(f"Missing prediction {pred_file}")
        metrics_calculator.update(points, np.loadtxt(pred_file).astype(np.float32), gt_sem)

    metrics = metrics_calculator.compute_metrics()
    print(json.dumps(metrics, indent=4, default=convert_to_builtin_types))
    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=4, default=convert_to_builtin_types)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Point-level metrics for other-vehicle on SemanticKITTI seq 08")
    parser.add_argument("--data-dir", type=Path, required=True, help="folder containing sequence 08")
    parser.add_argument("--pred-dir", type=Path, required=True, help="folder with 08/<frame>.txt scores")
    parser.add_argument("--output", type=Path, default="detection_metrics_kitti_other_vehicle.json")
    main(parser.parse_args())
