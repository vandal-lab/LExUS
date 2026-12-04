"""Training / validation dataset with LiDAR outlier exposure.

Every training scan receives between 1 and 15 synthetic outliers. Each outlier is drawn, with equal
probability, either from a ShapeNetCore.v2 mesh or from a real CODa object point cloud:

* ShapeNet: 15000 surface points are sampled from the mesh and 5000 are kept, the object is made
  upright, randomly cropped (size augmentation), rescaled by U(1, 7), placed at a random range and
  azimuth, rotated in 5 deg azimuth steps until it lies on free road (polar occupancy map) and is at
  least 2 m from the other outliers, and finally ray-cast into the scan.
* CODa: the object is kept at its original sensor range, randomly cropped (size augmentation), rotated
  around the sensor in 10 deg steps, optionally pushed further away with ray-based occlusion (distance
  augmentation), checked against the occupancy map and the other outliers (0.5 m), put on the ground
  and ray-cast into the scan.

The reflectivity of the outlier points is copied, along a Dijkstra visiting order, from the
in-distribution instance whose centroid is closest to the outlier.

Validation scans (SemanticKITTI seq. 08) receive 1-2 CODa objects from the held-out validation
categories (no ShapeNet).
"""
import heapq
import json
import sys
from pathlib import Path
from random import random

import numpy as np
import volumentations as V
import yaml
from loguru import logger
from torch.utils.data import Dataset

from datasets.pasting import (
    add_shapenet_objects_to_kitti_points,
    load_shapenet_object,
    move_shapenet_object,
    move_shapenet_object_in_sphere,
    put_shapenet_object_on_the_ground,
    resize_shapenet_object,
    rotate_shapenet_object,
)

# ShapeNet categories that overlap with in-distribution or CODa validation classes
SHAPENET_EXCLUDE_KEYWORDS = ["chair", "pot", "bag", "pillow", "helmet", "bottle"]
RAW_ANOMALY_LABEL = 2  # raw SemanticKITTI-format label of outliers ("anomaly" in STU)


class LidarOutlierExposureDataset(Dataset):
    def __init__(
        self,
        data_dir: str,
        config_path: str,
        mode: str,
        coda_dir: str,
        max_anomalies_per_scene: int,
        shapenet_dir: str = None,
        add_distance: bool = True,
        ignore_label: int = 255,
        volume_augmentations_path: str = None,
    ):
        self.mode = mode
        self.data_dir = data_dir
        self.ignore_label = ignore_label
        self.add_distance = add_distance
        self.max_anomalies_per_scene = max_anomalies_per_scene
        self.config = self._load_yaml(config_path)
        self.label_info = self._select_correct_labels(self.config["learning_ignore"])

        # polar occupancy grid (must match datasets/preprocessing/build_database.py)
        self.angular_resolution = 360
        self.radial_resolution = 0.1
        self.max_range = 80.0
        # ShapeNet sampling
        self.keep_points = 5000
        # reflectivity transfer
        self.max_reference_points = 512
        self.reference_knn_k = 8
        # augmentation of the pasted objects
        self.size_augmentation_prob = 0.6
        self.distance_augmentation_prob = 0.6

        self.rng = np.random.default_rng()

        print(f"Initializing {mode} dataset from {data_dir}")
        database_path = Path(self.data_dir) / f"{mode}_database.yaml"
        if not database_path.exists():
            raise FileNotFoundError(f"{database_path} not found, run datasets/preprocessing/build_database.py first")
        self.data = self._load_yaml(database_path)

        # CODa object point clouds: <coda_dir>/<category>/*.npy
        self.bb_anomaly_categories = {}
        self.bb_category_names = []
        for category_dir in Path(coda_dir).iterdir():
            if category_dir.is_dir():
                npy_files = list(category_dir.glob("*.npy"))
                if npy_files:
                    self.bb_anomaly_categories[category_dir.name] = [str(f) for f in npy_files]
                    self.bb_category_names.append(category_dir.name)
        if not self.bb_anomaly_categories:
            raise FileNotFoundError(f"No CODa objects found under {coda_dir}")
        total_files = sum(len(files) for files in self.bb_anomaly_categories.values())
        logger.info(f"Loaded {len(self.bb_anomaly_categories)} CODa categories ({total_files} files) from {coda_dir}")

        # ShapeNetCore.v2 meshes: <shapenet_dir>/<synset>/<model>/models/model_normalized.obj
        self.shapenet_object_paths = []
        if shapenet_dir is not None:
            shapenet_root = Path(shapenet_dir)
            all_paths = sorted(str(p) for p in shapenet_root.rglob("model_normalized.obj"))
            with open(shapenet_root / "taxonomy.json", "r") as f:
                taxonomy = json.load(f)
            excluded_synsets = set()
            for entry in taxonomy:
                name_parts = [n.strip() for n in entry.get("name", "").lower().split(",")]
                if any(any(k in n for k in SHAPENET_EXCLUDE_KEYWORDS) for n in name_parts):
                    excluded_synsets.add(entry["synsetId"])
            self.shapenet_object_paths = [
                p for p in all_paths if Path(p).relative_to(shapenet_root).parts[0] not in excluded_synsets
            ]
            if not self.shapenet_object_paths:
                raise FileNotFoundError(f"No 'model_normalized.obj' found under {shapenet_root}")
            print(f"Found total of {len(self.shapenet_object_paths)} ShapeNet objects", file=sys.stderr)

        self.volume_augmentations = V.NoOp()
        if volume_augmentations_path is not None:
            self.volume_augmentations = V.load(volume_augmentations_path, data_format="yaml")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        scan = self.data[idx]
        scene_occupancy_sparse = self._load_occupancy_map_sparse(scan.get("occupancy_file"))

        points = np.fromfile(scan["filepath"], dtype=np.float32).reshape(-1, 4)
        coordinates = points[:, :3]
        acc_num_points = [0, len(coordinates)]
        features = np.hstack((np.zeros((len(points), 1)), points[:, 3:4]))  # [time, intensity]
        panoptic_label = np.fromfile(scan["label_filepath"], dtype=np.uint32)
        semantic_label = panoptic_label & 0xFFFF
        semantic_label = np.vectorize(self.config["learning_map"].__getitem__)(semantic_label)
        labels = np.hstack((semantic_label[:, None], panoptic_label[:, None]))

        if scene_occupancy_sparse is not None:
            coordinates, features, labels = self._paste_anomalies_mixed(
                coordinates,
                features,
                labels,
                scene_occupancy_sparse,
                allow_shapenet="train" in self.mode,
            )

        if self.add_distance:
            center_coordinate = coordinates.mean(0)
            features = np.hstack(
                (features, np.linalg.norm(coordinates - center_coordinate, axis=1)[:, np.newaxis])
            )

        if "train" in self.mode:
            coordinates -= coordinates.mean(0)
            if 0.5 > random():
                coordinates += np.random.uniform(coordinates.min(0), coordinates.max(0)) / 2
            aug = self.volume_augmentations(points=coordinates)
            coordinates = aug["points"]

        features = np.hstack((coordinates, features))
        labels[:, 0] = np.vectorize(lambda x: self.label_info.get(int(x), self.ignore_label))(labels[:, 0])

        return {
            "num_points": acc_num_points,
            "coordinates": coordinates,
            "features": features,
            "labels": labels,
            "sequence": scan["scene"],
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

    def _remap_model_output(self, output):
        inv_map = {v: k for k, v in self.label_info.items()}
        return np.vectorize(inv_map.__getitem__)(output)

    # ------------------------------------------------------------------ outlier pasting

    def _paste_anomalies_mixed(self, coordinates, features, labels, scene_occupancy_sparse, allow_shapenet):
        """Paste a random number of outliers, picking the source per outlier and enforcing spacing."""
        available_sources = []
        if allow_shapenet and self.shapenet_object_paths:
            available_sources.append("shapenet")
        available_sources.append("bb")

        max_instance_id = int(((labels[:, 1] >> 16) & 0xFFFF).max()) if len(labels) > 0 else 0
        num_anomalies = self.rng.integers(1, self.max_anomalies_per_scene + 1)

        instance_catalog = self._build_instance_catalog(coordinates, features, labels)
        used_catalog_indices = set()
        placed_anomaly_bboxes = []

        for _ in range(num_anomalies):
            source = available_sources[0] if len(available_sources) == 1 else self.rng.choice(available_sources)
            place = self._place_shapenet_anomaly if source == "shapenet" else self._place_bb_anomaly
            _, coordinates, features, labels, placed_anomaly_bboxes, max_instance_id = place(
                coordinates,
                features,
                labels,
                scene_occupancy_sparse,
                placed_anomaly_bboxes,
                instance_catalog,
                used_catalog_indices,
                max_instance_id,
            )
        return coordinates, features, labels

    def _place_shapenet_anomaly(
        self,
        coordinates,
        features,
        labels,
        scene_occupancy_sparse,
        placed_anomaly_bboxes,
        instance_catalog,
        used_catalog_indices,
        max_instance_id,
    ):
        path = self.shapenet_object_paths[self.rng.integers(0, len(self.shapenet_object_paths))]
        spn_points_base = load_shapenet_object(path)

        choices = np.random.choice(
            spn_points_base.shape[0], self.keep_points, replace=len(spn_points_base) < self.keep_points
        )
        spn_points_base = spn_points_base[choices]

        spn_points_base = rotate_shapenet_object(spn_points_base, dx=90, dy=0, dz=0)
        spn_points_base = self._apply_size_augmentation(spn_points_base)
        if len(spn_points_base) == 0:
            return False, coordinates, features, labels, placed_anomaly_bboxes, max_instance_id

        random_resize_factor = np.random.uniform(low=1.0, high=7.0)
        spn_points_base = resize_shapenet_object(spn_points_base, resize_factor=random_resize_factor)

        sem = labels[:, 0]
        sem_mask = sem > 0
        ref_points = coordinates[sem_mask] if np.any(sem_mask) else coordinates
        r_xy = np.sqrt(np.power(ref_points[:, 0], 2) + np.power(ref_points[:, 1], 2))
        min_r = float(r_xy.min()) if len(r_xy) > 0 else 0.0
        max_r = float(r_xy.max()) if len(r_xy) > 0 else 0.0
        if max_r <= 0:
            return False, coordinates, features, labels, placed_anomaly_bboxes, max_instance_id

        random_dx = np.random.uniform(low=min_r, high=max_r * 0.8)
        random_dlon = np.random.uniform(low=0, high=360)

        placed_points = None
        step_size = 5
        for attempt in range(360 // step_size):
            current_dlon = (random_dlon + attempt * step_size) % 360

            spn_points_candidate = spn_points_base.copy()
            spn_points_candidate = move_shapenet_object(spn_points_candidate, dx=random_dx)
            spn_points_candidate = move_shapenet_object_in_sphere(spn_points_candidate, dlon=current_dlon)
            spn_points_candidate = put_shapenet_object_on_the_ground(spn_points_candidate, coordinates)
            if len(spn_points_candidate) == 0:
                continue

            anomaly_occupancy = self._compute_polar_occupancy_sparse(spn_points_candidate)
            if not self._check_collision_free_sparse(scene_occupancy_sparse, anomaly_occupancy):
                continue
            if not self._check_anomaly_distance(spn_points_candidate, placed_anomaly_bboxes, 2.0):
                continue

            placed_points = spn_points_candidate
            break

        if placed_points is None:
            return False, coordinates, features, labels, placed_anomaly_bboxes, max_instance_id

        coordinates, introduced_anomaly_indices = add_shapenet_objects_to_kitti_points(placed_points, coordinates)
        if not np.any(introduced_anomaly_indices):
            return False, coordinates, features, labels, placed_anomaly_bboxes, max_instance_id

        placed_anomaly_bboxes.append(
            (placed_points.min(axis=0), placed_points.max(axis=0), placed_points.mean(axis=0))
        )
        max_instance_id = self._label_anomaly(
            coordinates, features, labels, introduced_anomaly_indices, instance_catalog,
            used_catalog_indices, max_instance_id,
        )
        return True, coordinates, features, labels, placed_anomaly_bboxes, max_instance_id

    def _place_bb_anomaly(
        self,
        coordinates,
        features,
        labels,
        scene_occupancy_sparse,
        placed_anomaly_bboxes,
        instance_catalog,
        used_catalog_indices,
        max_instance_id,
    ):
        anomaly_file = self._select_random_bb_file()
        anomaly_points = np.load(anomaly_file)

        paste_result = self._paste_single_anomaly_rotation_only(
            anomaly_points, scene_occupancy_sparse, coordinates, placed_anomaly_bboxes, 0.5
        )
        if paste_result is None:
            return False, coordinates, features, labels, placed_anomaly_bboxes, max_instance_id

        anomaly_coords = paste_result
        coordinates, introduced_anomaly_indices = add_shapenet_objects_to_kitti_points(anomaly_coords, coordinates)
        if not np.any(introduced_anomaly_indices):
            return False, coordinates, features, labels, placed_anomaly_bboxes, max_instance_id

        placed_anomaly_bboxes.append(
            (anomaly_coords.min(axis=0), anomaly_coords.max(axis=0), anomaly_coords.mean(axis=0))
        )
        max_instance_id = self._label_anomaly(
            coordinates, features, labels, introduced_anomaly_indices, instance_catalog,
            used_catalog_indices, max_instance_id,
        )
        return True, coordinates, features, labels, placed_anomaly_bboxes, max_instance_id

    def _label_anomaly(
        self, coordinates, features, labels, introduced_anomaly_indices, instance_catalog,
        used_catalog_indices, max_instance_id,
    ):
        """Give the ray-cast points a new anomaly instance id and a transferred reflectivity."""
        max_instance_id += 1
        labels[introduced_anomaly_indices, 0] = self.config["learning_map"][RAW_ANOMALY_LABEL]
        labels[introduced_anomaly_indices, 1] = np.uint32((max_instance_id << 16) | RAW_ANOMALY_LABEL)

        intensities = self._generate_anomaly_intensities(
            coordinates[introduced_anomaly_indices], instance_catalog, used_catalog_indices
        )
        features[introduced_anomaly_indices, 0] = 0
        features[introduced_anomaly_indices, 1] = intensities
        return max_instance_id

    def _select_random_bb_file(self):
        category_name = self.bb_category_names[self.rng.integers(0, len(self.bb_category_names))]
        files = self.bb_anomaly_categories[category_name]
        return files[self.rng.integers(0, len(files))]

    def _paste_single_anomaly_rotation_only(
        self, anomaly_points, scene_occupancy_sparse, scene_coordinates, placed_anomaly_bboxes, min_distance
    ):
        """Rotate the object around the sensor until it lies on free ground, then align it to the floor."""
        anomaly_coords = self._apply_size_augmentation(anomaly_points[:, :3])
        if len(anomaly_coords) == 0:
            return None

        num_rotations = 36
        rotation_angles = (
            np.linspace(0, 2 * np.pi, num_rotations, endpoint=False)
            if self.rng.random() < 0.5
            else np.linspace(0, -2 * np.pi, num_rotations, endpoint=False)
        )

        for omega in rotation_angles:
            rotated_anomaly_coords = self._rotate_around_world_origin(anomaly_coords, omega)

            augmented_coords = self._apply_distance_augmentation(rotated_anomaly_coords)
            if len(augmented_coords) == 0:
                continue
            rotated_anomaly_coords = augmented_coords

            anomaly_occupancy_sparse = self._compute_polar_occupancy_sparse(rotated_anomaly_coords)
            if not self._check_collision_free_sparse(scene_occupancy_sparse, anomaly_occupancy_sparse):
                continue

            if placed_anomaly_bboxes and not self._check_anomaly_distance(
                rotated_anomaly_coords, placed_anomaly_bboxes, min_distance
            ):
                continue

            floor_z = self._find_floor_level(rotated_anomaly_coords.mean(axis=0), scene_coordinates)
            if floor_z is None:
                continue

            final_anomaly_coords = rotated_anomaly_coords.copy()
            final_anomaly_coords[:, 2] += floor_z - rotated_anomaly_coords[:, 2].min()
            return final_anomaly_coords

        return None

    def _apply_size_augmentation(
        self, anomaly_coords, min_points=4, min_proportion=0.1, max_proportion=0.9
    ):
        """Randomly crop the object, keeping ~10-90% of its points seen from a random direction."""
        n_points = int(len(anomaly_coords))
        if n_points < min_points:
            return anomaly_coords
        if self.rng.random() > self.size_augmentation_prob:
            return anomaly_coords

        keep_prop = float(self.rng.uniform(min_proportion, max_proportion))
        keep_k = int(max(min_points, round(n_points * keep_prop)))
        if keep_k >= n_points:
            return anomaly_coords

        az = float(self.rng.uniform(0.0, 2.0 * np.pi))
        el = float(self.rng.uniform(-np.pi / 3.0, np.pi / 3.0))
        dir_unit = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], dtype=np.float32)

        norms = np.linalg.norm(anomaly_coords, axis=1)
        valid = norms > 1e-8
        if not np.any(valid):
            return anomaly_coords

        unit_dirs = np.zeros_like(anomaly_coords, dtype=np.float32)
        unit_dirs[valid] = (anomaly_coords[valid] / norms[valid, None]).astype(np.float32)

        scores = unit_dirs @ dir_unit
        kth_index = max(0, n_points - keep_k)
        threshold = np.partition(scores, kth_index)[kth_index]
        keep_mask = scores >= threshold

        if int(keep_mask.sum()) < min_points:
            top_idx = np.argpartition(scores, -min_points)[-min_points:]
            return anomaly_coords[top_idx]

        return anomaly_coords[keep_mask]

    def _apply_distance_augmentation(self, anomaly_coords):
        """Push the object radially away from the sensor (up to 55 m) and keep only the visible rays."""
        if self.rng.random() > self.distance_augmentation_prob:
            return anomaly_coords
        centroid = anomaly_coords.mean(axis=0)
        centroid_distance = np.linalg.norm(centroid)
        max_translation = max(0, 55.0 - centroid_distance)
        if max_translation < 5.0:
            return anomaly_coords

        translation_offset = self.rng.uniform(5.0, max_translation)
        if centroid_distance > 0:
            direction_3d = centroid / centroid_distance
        else:
            angle = self.rng.uniform(0, 2 * np.pi)
            elevation = self.rng.uniform(-np.pi / 6, np.pi / 6)
            direction_3d = np.array(
                [np.cos(angle) * np.cos(elevation), np.sin(angle) * np.cos(elevation), np.sin(elevation)]
            )

        translated_coords = anomaly_coords + direction_3d * translation_offset

        azimuth_orig = np.arctan2(anomaly_coords[:, 1], anomaly_coords[:, 0])
        elevation_orig = np.arctan2(anomaly_coords[:, 2], np.linalg.norm(anomaly_coords[:, :2], axis=1))
        azimuth_trans = np.arctan2(translated_coords[:, 1], translated_coords[:, 0])
        elevation_trans = np.arctan2(translated_coords[:, 2], np.linalg.norm(translated_coords[:, :2], axis=1))

        # angular resolution of the Ouster OS1-128 used in CODa
        elevation_threshold = np.radians(0.6)
        azimuth_threshold = np.radians(0.3)

        final_coords_list = []
        for i in range(len(anomaly_coords)):
            azimuth_diff = np.abs(azimuth_trans - azimuth_orig[i])
            azimuth_diff = np.minimum(azimuth_diff, 2 * np.pi - azimuth_diff)
            elevation_diff = np.abs(elevation_trans - elevation_orig[i])
            angular_distance = np.sqrt(
                (azimuth_diff / azimuth_threshold) ** 2 + (elevation_diff / elevation_threshold) ** 2
            )
            closest_idx = angular_distance.argmin()
            if angular_distance[closest_idx] < 1.0:
                final_coords_list.append(translated_coords[closest_idx])

        if len(final_coords_list) == 0:
            return np.empty((0, 3))
        return np.array(final_coords_list)

    @staticmethod
    def _check_anomaly_distance(candidate_coords, placed_anomaly_bboxes, min_distance):
        """Check that the candidate centroid is far enough from the already pasted outliers."""
        candidate_centroid = candidate_coords.mean(axis=0)
        for _, _, placed_centroid in placed_anomaly_bboxes:
            if np.linalg.norm(candidate_centroid - placed_centroid) < min_distance:
                return False
        return True

    def _find_floor_level(self, target_location, scene_coordinates, search_radius=1.0, k_neighbors=50):
        """Approximate ground Z around target XY."""
        target_xy = target_location[:2]
        distances_xy = np.linalg.norm(scene_coordinates[:, :2] - target_xy, axis=1)
        nearby_mask = distances_xy < search_radius
        if not np.any(nearby_mask):
            nearby_mask = distances_xy < (search_radius * 2.0)
            if not np.any(nearby_mask):
                return None

        nearby_z = scene_coordinates[nearby_mask][:, 2]
        nearby_distances = distances_xy[nearby_mask]
        if len(nearby_distances) < min(k_neighbors, 10):
            return None

        sorted_indices = np.argsort(nearby_distances)[:k_neighbors]
        return nearby_z[sorted_indices].min() + self.rng.uniform(0.0, 0.2)

    @staticmethod
    def _rotate_around_world_origin(points, omega):
        rot_mat = np.array(
            [
                [np.cos(omega), np.sin(omega), 0],
                [-np.sin(omega), np.cos(omega), 0],
                [0, 0, 1],
            ]
        )
        return np.dot(points, rot_mat)

    # ------------------------------------------------------------------ reflectivity transfer

    def _build_instance_catalog(self, coordinates, features, labels):
        """Collect centroid and reflectivity sequence of each in-distribution instance."""
        if len(labels) == 0:
            return []

        instance_ids = (labels[:, 1] >> 16) & 0xFFFF
        semantic_labels = labels[:, 0]
        valid_mask = instance_ids > 0
        if not np.any(valid_mask):
            return []

        exclude_semantic = {9, 11, 17}  # road, sidewalk, terrain
        catalog = []
        for inst_id in np.unique(instance_ids[valid_mask]):
            inst_mask = instance_ids == inst_id
            if semantic_labels[inst_mask][0] in exclude_semantic:
                continue
            coords_inst = coordinates[inst_mask]
            if coords_inst.size == 0:
                continue
            intensities_inst = features[inst_mask, 1]
            coords_sampled, intensities_sampled = self._sample_reference_points(coords_inst, intensities_inst)
            catalog.append(
                {
                    "centroid": coords_inst.mean(axis=0),
                    "instance_id": int(inst_id),
                    "intensity_sequence": self._precompute_intensity_sequence(coords_sampled, intensities_sampled),
                }
            )
        return catalog

    def _select_reference_instance(self, anomaly_centroid, catalog, used_indices):
        """Closest not-yet-used instance (all instances become available again once exhausted)."""
        if not catalog:
            return None

        available = [idx for idx in range(len(catalog)) if idx not in used_indices]
        if not available:
            used_indices.clear()
            available = list(range(len(catalog)))

        selected_idx = min(available, key=lambda idx: np.linalg.norm(catalog[idx]["centroid"] - anomaly_centroid))
        used_indices.add(selected_idx)
        return catalog[selected_idx]

    def _generate_anomaly_intensities(self, anomaly_coords, catalog, used_indices):
        if len(anomaly_coords) == 0:
            return np.array([], dtype=np.float32)

        reference = self._select_reference_instance(anomaly_coords.mean(axis=0), catalog, used_indices)
        if reference is None:
            return np.clip(self.rng.uniform(0.0, 1.0, size=len(anomaly_coords)), 0.0, 1.0)

        reference_sequence = reference.get("intensity_sequence")
        if reference_sequence is None or reference_sequence.size == 0:
            return np.clip(self.rng.uniform(0.0, 1.0, size=len(anomaly_coords)), 0.0, 1.0)

        anomaly_order = self._order_points_from_seed(anomaly_coords)
        intensities = np.zeros(len(anomaly_coords), dtype=np.float32)
        for idx, point_idx in enumerate(anomaly_order):
            intensities[point_idx] = reference_sequence[idx % len(reference_sequence)]

        offset = self.rng.uniform(-0.05, 0.05)
        return np.clip(intensities + offset, 0.0, 1.0)

    def _sample_reference_points(self, coords, intensities):
        num_points = len(coords)
        if num_points <= self.max_reference_points:
            return coords, intensities

        seed_point = coords[self.rng.integers(0, num_points)]
        distances = np.linalg.norm(coords - seed_point, axis=1)
        sorted_idx = np.argsort(distances)[: self.max_reference_points]
        return coords[sorted_idx], intensities[sorted_idx]

    def _precompute_intensity_sequence(self, coords, intensities):
        if len(coords) <= 1:
            return intensities.astype(np.float32)

        k = min(self.reference_knn_k, len(coords) - 1)
        adjacency = self._build_knn_adjacency(coords, k)
        seed_idx = self.rng.integers(0, len(coords))
        visit_order = self._dijkstra_visit_order(adjacency, coords, seed_idx)
        return intensities[visit_order].astype(np.float32)

    @staticmethod
    def _build_knn_adjacency(coords, k):
        num_points = len(coords)
        adjacency = [[] for _ in range(num_points)]
        if num_points <= 1:
            return adjacency

        dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
        neighbors = np.argsort(dist_matrix, axis=1)[:, 1 : k + 1]
        for i in range(num_points):
            for neighbor_idx in neighbors[i]:
                adjacency[i].append((int(neighbor_idx), float(dist_matrix[i, neighbor_idx])))
        return adjacency

    @staticmethod
    def _dijkstra_visit_order(adjacency, coords, seed_idx):
        num_points = len(coords)
        distances = [float("inf")] * num_points
        visited = [False] * num_points
        heap = [(0.0, seed_idx)]
        distances[seed_idx] = 0.0
        order = []

        while heap:
            current_dist, node = heapq.heappop(heap)
            if visited[node]:
                continue
            visited[node] = True
            order.append(node)
            for neighbor, weight in adjacency[node]:
                if visited[neighbor]:
                    continue
                new_dist = current_dist + weight
                if new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    heapq.heappush(heap, (new_dist, neighbor))

        return order if order else [seed_idx]

    def _order_points_from_seed(self, points):
        if len(points) == 0:
            return []
        seed_point = points[self.rng.integers(0, len(points))]
        return list(np.argsort(np.linalg.norm(points - seed_point, axis=1)))

    # ------------------------------------------------------------------ polar occupancy

    def _compute_polar_occupancy_sparse(self, coordinates):
        """Set of (angle bin, range bin) cells covered by the points (top-down polar grid)."""
        if len(coordinates) == 0:
            return set()

        coords = np.asarray(coordinates, dtype=np.float32)
        x, y = coords[:, 0], coords[:, 1]
        r = np.sqrt(x**2 + y**2)
        theta = np.arctan2(y, x)
        theta = np.where(theta < 0, theta + 2 * np.pi, theta)

        angular_bins = np.linspace(0, 2 * np.pi, self.angular_resolution + 1)
        radial_bins = np.arange(0, self.max_range + self.radial_resolution, self.radial_resolution)

        angle_indices = np.clip(np.digitize(theta, angular_bins) - 1, 0, self.angular_resolution - 1)
        radial_indices = np.clip(np.digitize(r, radial_bins) - 1, 0, len(radial_bins) - 2)

        valid_mask = (
            (angle_indices >= 0)
            & (angle_indices < self.angular_resolution)
            & (radial_indices >= 0)
            & (radial_indices < len(radial_bins) - 2)
        )
        if not np.any(valid_mask):
            return set()
        return set(zip(angle_indices[valid_mask], radial_indices[valid_mask]))

    @staticmethod
    def _check_collision_free_sparse(scene_occupancy_sparse, anomaly_occupancy_sparse):
        if not scene_occupancy_sparse or not anomaly_occupancy_sparse:
            return True
        return len(scene_occupancy_sparse & anomaly_occupancy_sparse) == 0

    def _load_occupancy_map_sparse(self, occupancy_filename):
        """Occupied cells of the precomputed map (a cell is free only if it holds road points only)."""
        if not occupancy_filename:
            return None

        occupancy_path = Path(self.data_dir) / "occupancy_maps" / occupancy_filename
        if not occupancy_path.exists():
            logger.warning(f"Occupancy file not found: {occupancy_path}")
            return None

        occupancy_map = np.load(occupancy_path)["occupancy_map"]
        occupied_indices = np.where(occupancy_map)
        return set(zip(occupied_indices[0], occupied_indices[1]))
