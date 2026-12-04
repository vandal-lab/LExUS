"""Evaluation dataset: raw SemanticKITTI-format sequences, no preprocessing and no pasting."""
from pathlib import Path

import numpy as np
import yaml
from torch.utils.data import Dataset


class LidarEvalDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        config_path: str,
        add_distance: bool = True,
        ignore_label: int = 255,
    ):
        """
        Args:
            data_dir: folder containing one sub-folder per sequence (<seq>/velodyne/*.bin, <seq>/labels/*.label)
            config_path: label config; the sequences listed under `split: test` are evaluated
        """
        self.data_dir = Path(data_dir)
        self.ignore_label = ignore_label
        self.add_distance = add_distance
        self.config = self._load_yaml(config_path)
        self.label_info = self._select_correct_labels(self.config["learning_ignore"])

        self.scans = []
        for scene_id in self.config["split"]["test"]:
            frames = sorted((self.data_dir / f"{int(scene_id):02}" / "velodyne").glob("*.bin"))
            if not frames:
                raise FileNotFoundError(f"No scans found in {self.data_dir / f'{int(scene_id):02}' / 'velodyne'}")
            self.scans.extend(frames)
        print(f"Evaluation dataset: {len(self.scans)} scans from {self.data_dir}")

    def __len__(self):
        return len(self.scans)

    def __getitem__(self, idx: int):
        frame_path = self.scans[idx]
        points = np.fromfile(frame_path, dtype=np.float32).reshape(-1, 4)
        coordinates = points[:, :3]
        features = np.hstack((np.zeros((len(points), 1)), points[:, 3:4]))  # [time, intensity]
        acc_num_points = [0, len(coordinates)]

        label_path = frame_path.parent.parent / "labels" / f"{frame_path.stem}.label"
        if label_path.exists():
            panoptic_label = np.fromfile(label_path, dtype=np.uint32)
            semantic_label = np.vectorize(self.config["learning_map"].__getitem__)(panoptic_label & 0xFFFF)
            labels = np.hstack((semantic_label[:, None], panoptic_label[:, None])).astype(np.int64)
        else:
            labels = np.zeros((len(points), 2), dtype=np.int64)

        if self.add_distance:
            center_coordinate = coordinates.mean(0)
            features = np.hstack(
                (features, np.linalg.norm(coordinates - center_coordinate, axis=1)[:, np.newaxis])
            )

        labels[:, 0] = np.vectorize(lambda x: self.label_info.get(int(x), self.ignore_label))(labels[:, 0])

        return {
            "num_points": acc_num_points,
            "coordinates": coordinates,
            "features": np.hstack((coordinates, features)),
            "labels": labels,
            "sequence": (str(frame_path.parent.parent.name), str(frame_path.stem)),
        }

    @staticmethod
    def _load_yaml(filepath):
        with open(filepath) as f:
            return yaml.safe_load(f)

    def _select_correct_labels(self, learning_ignore):
        count = 0
        label_info = dict()
        for k, v in learning_ignore.items():
            if v:
                label_info[k] = self.ignore_label
            else:
                label_info[k] = count
                count += 1
        return label_info
