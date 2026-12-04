import statistics
from pathlib import Path

import hydra
import MinkowskiEngine as ME
import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from torch.utils.data import RandomSampler

from models.criterion import SetCriterionOutlierExposure
from models.metrics import AnomalyEval


def msp_anomaly_score(pred_logits: torch.Tensor, pred_masks: torch.Tensor) -> torch.Tensor:
    """Per-point anomaly score: 1 - max_c sum_q sigmoid(mask_q) * softmax(class_q)_c, no-object excluded."""
    probs = F.softmax(pred_logits, dim=-1)[:, :-1]
    point_probs = pred_masks.float().sigmoid().matmul(probs)
    return 1.0 - point_probs.max(dim=1).values


class LExUS(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.save_hyperparameters()
        self.model = hydra.utils.instantiate(config.model)

        # Set by main.py: when fine-tuning starts from the STU checkpoint its (exhausted) optimizer and
        # OneCycleLR states are dropped, while its loop progress (epoch 29) is kept.
        self.reset_optimizer_on_load = False

        # validation: point-level anomaly evaluation on a fixed random subset of the pasted val scans
        self.val_min_eval_distance = 2.5
        self.val_max_eval_distance = 50.0
        self.val_min_anomaly_points = 5
        self.val_num_samples = config.general.val_num_samples
        self._val_sampler_generator = torch.Generator()
        self._val_sampler_generator.manual_seed(0)

        matcher = hydra.utils.instantiate(config.matcher)
        weight_dict = {
            "loss_ce": matcher.cost_class,
            "loss_mask": matcher.cost_mask,
            "loss_dice": matcher.cost_dice,
            "loss_box": matcher.cost_box,
            "loss_contrastive": config.loss.weight_contrastive,
        }
        aux_weight_dict = {}
        for i in range(self.model.num_levels * self.model.num_decoders):
            aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
        weight_dict.update(aux_weight_dict)

        loss_cfg = {k: v for k, v in config.loss.items() if k != "weight_contrastive"}
        self.criterion = SetCriterionOutlierExposure(
            num_classes=config.data.num_labels, matcher=matcher, weight_dict=weight_dict, **loss_cfg
        )

        self.class_evaluator = hydra.utils.instantiate(config.metric)
        # learning id of the pasted outliers before remapping to training ids
        self.anomaly_evaluator = AnomalyEval(anomaly_class_id=20, threshold=0.5, max_points=1_000_000_000, seed=0)

    def forward(self, x, raw_coordinates=None, is_eval=False):
        return self.model(x, raw_coordinates=raw_coordinates, is_eval=is_eval)

    def training_step(self, batch, batch_idx):
        data, target = batch
        raw_coordinates = data.raw_coordinates
        data_sparse = ME.SparseTensor(coordinates=data.coordinates, features=data.features, device=self.device)

        output = self.forward(data_sparse, raw_coordinates=raw_coordinates)
        losses = self.criterion(output, target, raw_coordinates=raw_coordinates)

        for k in list(losses.keys()):
            if k in self.criterion.weight_dict:
                losses[k] *= self.criterion.weight_dict[k]
            else:
                losses.pop(k)

        logs = {f"train_{k}": v.detach().cpu().item() for k, v in losses.items()}
        for name in ["loss_ce", "loss_mask", "loss_dice", "loss_box"]:
            values = [v for k, v in logs.items() if name in k]
            if values:
                logs[f"train_mean_{name}"] = statistics.mean(values)
        self.log_dict(logs)
        return sum(losses.values())

    def training_epoch_end(self, outputs):
        train_loss = sum([out["loss"].cpu().item() for out in outputs]) / len(outputs)
        results = {"train_loss_mean": train_loss}
        self.log_dict(results, sync_dist=True)
        print(results)

    def validation_step(self, batch, batch_idx):
        data, target = batch
        inverse_maps = data.inverse_maps
        original_labels = data.original_labels
        raw_coordinates = data.raw_coordinates
        sequences = data.sequences

        data = ME.SparseTensor(coordinates=data.coordinates, features=data.features, device=self.device)
        output = self.forward(data, raw_coordinates=raw_coordinates, is_eval=True)

        offset_coords_idx = 0
        for logit_raw, mask, map, label, seq in zip(
            output["pred_logits"], output["pred_masks"], inverse_maps, original_labels, sequences
        ):
            curr_coords_idx = mask.shape[0]

            # ---------------- point-level anomaly detection (MSP)
            point_scores = msp_anomaly_score(logit_raw, mask)[map].detach().cpu().numpy()
            sem_labels = self.validation_dataset._remap_model_output(label[:, 0])

            coords_mapped = raw_coordinates[offset_coords_idx : offset_coords_idx + curr_coords_idx, :3]
            coords_mapped = coords_mapped[map].detach().cpu().numpy()
            dists = np.linalg.norm(coords_mapped, axis=1)
            dist_mask = (dists > self.val_min_eval_distance) & (dists < self.val_max_eval_distance)
            valid_mask = (sem_labels != 0) & dist_mask
            scores_valid = point_scores[valid_mask]
            labels_valid = sem_labels[valid_mask]

            # scans with too few outlier points are skipped (as in the STU evaluation)
            if (labels_valid == 20).sum() < self.val_min_anomaly_points:
                offset_coords_idx += curr_coords_idx
                continue
            self.anomaly_evaluator.addBatch(anomaly_logits=scores_valid, semantic_labels=labels_valid)

            # ---------------- panoptic quality of the inlier classes
            logit_semantic = F.softmax(logit_raw, dim=-1)[:, :-1]
            class_confidence, classes = torch.max(logit_semantic.detach().cpu(), dim=1)
            foreground_confidence = mask.detach().cpu().float().sigmoid()
            confidence = (class_confidence[None, ...] * foreground_confidence)[map].numpy()

            ins_preds = np.argmax(confidence, axis=1)
            sem_preds = classes[ins_preds].numpy() + 1
            ins_preds += 1
            ins_preds[np.isin(sem_preds, range(1, self.config.data.min_stuff_cls_id), invert=True)] = 0
            ins_labels = label[:, 1] >> 16
            self.class_evaluator.addBatch(sem_preds, ins_preds, sem_labels, ins_labels, None, seq)

            offset_coords_idx += curr_coords_idx
        return {}

    def validation_epoch_end(self, outputs):
        class_names = self.config.data.class_names
        pq, sq, rq, all_pq, all_sq, all_rq = self.class_evaluator.getPQ()
        self.class_evaluator.reset()

        results = {"val_mean_pq": float(pq), "val_mean_sq": float(sq), "val_mean_rq": float(rq)}
        for i, (pq, sq, rq) in enumerate(zip(all_pq, all_sq, all_rq)):
            results[f"val_{class_names[i-1]}_pq"] = pq.item()
            results[f"val_{class_names[i-1]}_sq"] = sq.item()
            results[f"val_{class_names[i-1]}_rq"] = rq.item()

        try:
            anomaly_metrics = self.anomaly_evaluator.getAllMetrics()
            results["val_aupr"] = anomaly_metrics["AUPR"]  # metric used for model selection
            if self.trainer.is_global_zero:
                self.anomaly_evaluator.printMetrics()
        except Exception as e:
            if self.trainer.is_global_zero:
                print(f"ERROR computing anomaly metrics: {e}")
            results["val_aupr"] = 0.0
        finally:
            self.anomaly_evaluator.reset()

        # logged on rank 0 only (avoids DDP all-reduce hangs); checkpoint callbacks run on rank 0
        self.log_dict(results, sync_dist=False, rank_zero_only=True)
        if self.trainer.is_global_zero:
            print(results)

    def test_step(self, batch, batch_idx):
        """Writes one MSP anomaly score per point to <save_dir>/msp/<sequence>/<frame>.txt."""
        data, _ = batch
        inverse_maps = data.inverse_maps
        sequences = data.sequences
        x = ME.SparseTensor(coordinates=data.coordinates, features=data.features, device=self.device)
        output = self.forward(x, raw_coordinates=data.raw_coordinates, is_eval=True)

        for b_idx in range(len(output["pred_logits"])):
            scores = msp_anomaly_score(output["pred_logits"][b_idx], output["pred_masks"][b_idx])
            scores = scores[inverse_maps[b_idx]].detach().cpu().numpy()
            seq_name, frame_name = sequences[b_idx]
            out_dir = Path(self.config.general.save_dir) / "msp" / seq_name
            out_dir.mkdir(exist_ok=True, parents=True)
            np.savetxt(out_dir / f"{frame_name}.txt", scores, fmt="%.8e")  # exact float32 round-trip
        return {}

    def test_epoch_end(self, outputs):
        return {}

    def configure_optimizers(self):
        optimizer = hydra.utils.instantiate(self.config.optimizer, params=self.parameters())
        # OneCycleLR is sized on the single-process dataloader length (epochs x ceil(37449 / 3)),
        # exactly as in the original run.
        self.config.scheduler.scheduler.steps_per_epoch = len(self.train_dataloader())
        lr_scheduler = hydra.utils.instantiate(self.config.scheduler.scheduler, optimizer=optimizer)
        scheduler_config = {"scheduler": lr_scheduler}
        scheduler_config.update(self.config.scheduler.pytorch_lightning_params)
        return [optimizer], [scheduler_config]

    def setup(self, stage=None):
        if stage in ("fit", None):
            self.train_dataset = hydra.utils.instantiate(self.config.data.train_dataset)
        if stage in ("fit", "validate", None):
            self.validation_dataset = hydra.utils.instantiate(self.config.data.validation_dataset)
        if stage in ("test", None):
            self.test_dataset = hydra.utils.instantiate(self.config.data.test_dataset)

    def train_dataloader(self):
        c_fn = hydra.utils.instantiate(self.config.data.train_collation)
        return hydra.utils.instantiate(self.config.data.train_dataloader, self.train_dataset, collate_fn=c_fn)

    def val_dataloader(self):
        c_fn = hydra.utils.instantiate(self.config.data.validation_collation)
        sampler = RandomSampler(
            self.validation_dataset,
            replacement=False,
            num_samples=min(int(self.val_num_samples), len(self.validation_dataset)),
            generator=self._val_sampler_generator,
        )
        num_workers = int(self.config.data.num_workers)
        return hydra.utils.instantiate(
            self.config.data.validation_dataloader,
            self.validation_dataset,
            collate_fn=c_fn,
            sampler=sampler,
            num_workers=num_workers,
            timeout=120 if num_workers > 0 else 0,
            persistent_workers=False,
        )

    def test_dataloader(self):
        c_fn = hydra.utils.instantiate(self.config.data.test_collation)
        return hydra.utils.instantiate(self.config.data.test_dataloader, self.test_dataset, collate_fn=c_fn)

    def on_load_checkpoint(self, checkpoint):
        if self.reset_optimizer_on_load:
            print("Initialising from a pretrained checkpoint: optimizer and lr-scheduler states are reset")
            checkpoint["optimizer_states"] = []
            checkpoint["lr_schedulers"] = []
