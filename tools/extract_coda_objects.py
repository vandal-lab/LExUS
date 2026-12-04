"""Extract the CODa object point clouds used as outliers (training) and pasted validation anomalies.

Every object is the set of raw points of one CODa scan (3d_comp/os1) that fall inside one annotated
3D box (3d_bbox/os1), stored as an [N, 4] float32 array (x, y, z, intensity) in the sensor frame.
`tools/coda_objects_index.csv` lists the 28,027 objects used in the paper (15-200 points each):
24 categories for training (13,457 objects) and 7 held-out categories for validation (14,570 objects).
For 320 objects the original extraction paired a scan with the box file of another sequence having
the same frame number; the index stores both so that the released objects are reproduced exactly.

Usage (from the repository root):
    python tools/extract_coda_objects.py --coda-root /path/to/CODa --out-dir data/coda_objects
which writes data/coda_objects/{train,val}/<category>/frame_<frame>_box<k>.raw.npy
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from tqdm import tqdm


def load_scan(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.float32)
    for channels in (6, 5, 4):  # same layout detection as the original extraction script
        if raw.size % channels == 0:
            return raw.reshape(-1, channels)[:, :4].astype(np.float32)
    raise ValueError(f"Cannot parse {path}")


def points_in_box(points_xyz: np.ndarray, center: np.ndarray, dims: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    local = (points_xyz - center[None, :]) @ rot.T
    half = dims / 2.0
    return (np.abs(local[:, 0]) <= half[0]) & (np.abs(local[:, 1]) <= half[1]) & (np.abs(local[:, 2]) <= half[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coda-root", type=Path, required=True, help="CODa root containing 3d_comp/ and 3d_bbox/")
    parser.add_argument("--out-dir", type=Path, default=Path("data/coda_objects"))
    parser.add_argument("--index", type=Path, default=Path(__file__).parent / "coda_objects_index.csv")
    args = parser.parse_args()

    with open(args.index) as f:
        rows = list(csv.DictReader(f))

    for row in tqdm(rows):
        scan_path = args.coda_root / "3d_comp" / "os1" / row["scan_sequence"] / (
            f"3d_comp_os1_{row['scan_sequence']}_{row['scan_frame']}.bin"
        )
        bbox_path = args.coda_root / "3d_bbox" / "os1" / row["bbox_sequence"] / (
            f"3d_bbox_os1_{row['bbox_sequence']}_{row['bbox_frame']}.json"
        )
        scan = load_scan(scan_path)
        with open(bbox_path) as f:
            box = json.load(f)["3dbbox"][int(row["bbox_index"])]
        assert box["classId"] == row["category"], f"{bbox_path}: unexpected class {box['classId']}"

        center = np.array([float(box["cX"]), float(box["cY"]), float(box["cZ"])], dtype=np.float32)
        dims = np.array([abs(float(box["l"])), abs(float(box["w"])), abs(float(box["h"]))], dtype=np.float32)
        xyz = scan[:, :3]
        mask = points_in_box(xyz, center, dims, float(box.get("y", 0.0)))
        patch = np.concatenate([xyz[mask], scan[:, 3:][mask]], axis=1)

        out_path = args.out_dir / row["split"] / row["category"] / row["file_name"]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_path, patch)

    print(f"Wrote {len(rows)} objects to {args.out_dir}")


if __name__ == "__main__":
    main()
