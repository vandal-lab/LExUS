"""Threshold the per-point anomaly scores and cluster them with DBSCAN into instances (STU protocol).

Usage: python -m eval.generate_dbscan_instances --data-dir data/stu/test --pred-dir saved/<exp>/msp \
           --output-dir saved/<exp>/instances
"""
import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN
from tqdm import tqdm

from eval.common import load_point_cloud, save_labels


def process_frame(
    points_path: Path, pred_mask: np.ndarray, output_dir: Path, eps: float, min_samples: int
):
    points, intensities = load_point_cloud(points_path)
    instances = np.zeros(len(points), dtype=np.int32)
    semantics = np.zeros(len(points), dtype=np.int32)

    # Ensure pred_mask is boolean
    pred_mask_bool = pred_mask.astype(bool)

    if np.sum(pred_mask_bool) > 0:
        clusters = (
            DBSCAN(eps=eps, min_samples=min_samples).fit(points[pred_mask_bool]).labels_
        )
        instances[pred_mask_bool] = clusters + 1  # Cluster IDs start at 1
        semantics[pred_mask_bool] = 1  # single class, that we are evaluating

    output_path = output_dir / f"{points_path.stem}.label"
    save_labels((instances, semantics), output_path)


def main():
    """
    Since not all of the methods directly predict instances,
    this script generates instances using a threshold and a DBSCAN clustering algorithm.
    """
    parser = argparse.ArgumentParser(description="Generate DBSCAN instance predictions")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Root directory containing sequences",
    )
    parser.add_argument(
        "--pred-dir",
        type=Path,
        required=True,
        help="Directory with the per-point score .txt files (<pred-dir>/<seq>/<frame>.txt)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for instance files",
    )
    parser.add_argument(
        "--eps", type=float, default=1.0, help="DBSCAN epsilon parameter"
    )
    parser.add_argument(
        "--min-samples", type=int, default=1, help="DBSCAN minimum samples parameter"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.5, help="Threhsold for semantic prediction"
    )

    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Process all sequences
    for seq_path in sorted(args.data_dir.glob("1[0-9][0-9]")):
        if seq_path.is_dir():
            seq_output = args.output_dir / seq_path.name
            seq_output.mkdir(exist_ok=True)

            pred_files = sorted((args.pred_dir / seq_path.name).glob("*.txt"))
            for pred_file in tqdm(pred_files, desc=f"Processing {seq_path.name}"):
                try:
                    points_file = seq_path / "velodyne" / f"{pred_file.stem}.bin"
                    pred_mask = np.loadtxt(pred_file, dtype=np.float32)

                    # since we are predicting a single class, we can use a simple threshold
                    pred_mask = (pred_mask > args.threshold).astype(np.int32)

                    process_frame(points_file, pred_mask, seq_output, args.eps, args.min_samples)
                except Exception as e:
                    print(f"ERROR on file {pred_file}: {e}", flush=True)
                    traceback.print_exc()
                    sys.exit(1)


if __name__ == "__main__":
    main()
