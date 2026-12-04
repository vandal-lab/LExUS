"""Build the scan databases and the polar occupancy maps used to place the synthetic outliers.

For every training / validation scan a top-down polar grid (360 x 1 deg, 0.1 m bins up to 80 m) is
computed: a cell is *free* only if it contains road points (dilated with a 5x13 kernel, 2 iterations)
and no point of any other class. Outliers are only pasted on free cells.

Usage (from the repository root):
    python -m datasets.preprocessing.build_database --data_dir data/stu --save_dir data/processed
"""
from pathlib import Path

import numpy as np
import yaml
from fire import Fire
from loguru import logger
from natsort import natsorted
from scipy.ndimage import binary_dilation
from tqdm import tqdm


class DatabaseBuilder:
    def __init__(
        self,
        data_dir: str = "data/stu",
        save_dir: str = "data/processed",
        config_path: str = "conf/semantic-kitti_anomalies.yaml",
        modes: tuple = ("train", "validation"),
    ):
        self.data_dir = Path(data_dir)
        self.save_dir = Path(save_dir)
        self.modes = modes
        self.angular_resolution = 360
        self.radial_resolution = 0.1
        self.max_range = 80.0
        self.floor_classes = {9}  # learning id of "road" (road + lane-marking)

        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data folder {self.data_dir} doesn't exist")
        self.save_dir.mkdir(parents=True, exist_ok=True)
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.files = {}
        for mode in self.modes:
            split = "valid" if mode == "validation" else mode
            self.files[mode] = []
            for scene in sorted(self.config["split"][split]):
                filepaths = [str(f) for f in self.data_dir.glob(f"*/{scene:02}/velodyne/*bin")]
                if not filepaths:
                    raise FileNotFoundError(f"No scans found for sequence {scene:02} under {self.data_dir}")
                self.files[mode].extend(natsorted(filepaths))

    def preprocess(self):
        occupancy_dir = self.save_dir / "occupancy_maps"
        occupancy_dir.mkdir(exist_ok=True)
        for mode in self.modes:
            database = []
            for filepath in tqdm(self.files[mode], unit="file", desc=f"Processing {mode}"):
                database.append(self.process_file(filepath, mode, occupancy_dir))
            with open(self.save_dir / f"{mode}_database.yaml", "w") as f:
                yaml.safe_dump(database, f, default_style=None, default_flow_style=False)

    def process_file(self, filepath, mode, occupancy_dir):
        scene = Path(filepath).parent.parent.name
        frame = Path(filepath).stem
        label_filepath = filepath.replace("velodyne", "labels").replace("bin", "label")
        sample = {"filepath": filepath, "label_filepath": label_filepath, "scene": int(scene)}

        occupancy_filename = f"occupancy_{mode}_{int(scene):03d}_{int(frame):06d}.npz"
        try:
            occupancy_map = self.compute_polar_occupancy_map(filepath, label_filepath)
            np.savez_compressed(occupancy_dir / occupancy_filename, occupancy_map=occupancy_map)
            sample["occupancy_file"] = occupancy_filename
        except Exception as e:
            logger.warning(f"Failed to compute occupancy for {filepath}: {e}")
            sample["occupancy_file"] = None
        return sample

    def compute_polar_occupancy_map(self, scan_file, label_file):
        """Boolean [angle, range] grid in the sensor frame, True = occupied (no outlier can go there)."""
        points = np.fromfile(scan_file, dtype=np.float32).reshape(-1, 4)
        labels = np.fromfile(label_file, dtype=np.uint32)
        coordinates = points[:, :3]
        mapped_semantic = np.vectorize(self.config["learning_map"].__getitem__)(labels & 0xFFFF)

        x, y = coordinates[:, 0], coordinates[:, 1]
        r = np.sqrt(x**2 + y**2)
        theta = (np.arctan2(y, x) + 2 * np.pi) % (2 * np.pi)

        angular_bins = np.linspace(0, 2 * np.pi, self.angular_resolution + 1)
        radial_bins = np.arange(0, self.max_range + self.radial_resolution, self.radial_resolution)
        angle_indices = np.clip(np.digitize(theta, angular_bins) - 1, 0, self.angular_resolution - 1)
        radial_indices = np.clip(np.digitize(r, radial_bins) - 1, 0, len(radial_bins) - 2)

        shape = (self.angular_resolution, len(radial_bins) - 1)
        occupancy_map = np.ones(shape, dtype=np.bool_)
        has_floor_points = np.zeros(shape, dtype=np.bool_)
        has_other_points = np.zeros(shape, dtype=np.bool_)

        floor_mask = np.isin(mapped_semantic, list(self.floor_classes))
        has_floor_points[angle_indices[floor_mask], radial_indices[floor_mask]] = True
        # propagate the (sparse) road cells, mostly along the radial direction
        has_floor_points = binary_dilation(has_floor_points, structure=np.ones((5, 13), dtype=bool), iterations=2)
        has_other_points[angle_indices[~floor_mask], radial_indices[~floor_mask]] = True

        occupancy_map[has_floor_points & ~has_other_points] = False
        return occupancy_map


if __name__ == "__main__":
    Fire(DatabaseBuilder)
