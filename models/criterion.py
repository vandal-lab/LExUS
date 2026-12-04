import torch
import torch.nn.functional as F
from torch import nn


def dice_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float):
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


dice_loss_jit = torch.jit.script(dice_loss)  # type: torch.jit.ScriptModule


def sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor, num_masks: float):
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    return loss.mean(1).sum() / num_masks


sigmoid_ce_loss_jit = torch.jit.script(sigmoid_ce_loss)  # type: torch.jit.ScriptModule


def box_loss(inputs: torch.Tensor, targets: torch.Tensor, num_bboxs: float):
    loss = F.l1_loss(inputs, targets, reduction="none")
    return loss.mean(1).sum() / num_bboxs


box_loss_jit = torch.jit.script(box_loss)  # type: torch.jit.ScriptModule


class SetCriterionOutlierExposure(nn.Module):
    """Mask4Former set criterion + point-level outlier-exposure loss.

    Ground-truth masks are split in two groups:
      * inlier masks (all classes except `anomaly_class_id`) are Hungarian-matched to the queries and
        supervised with the usual Mask4Former losses (class CE, mask BCE, dice, box L1);
      * pasted-outlier masks (`anomaly_class_id`) are never matched. Their union defines the outlier
        points, and every point gets a BCE loss on its MSP anomaly score
        (1 - max_c sum_q sigmoid(mask_q) * softmax(class_q)_c): target 1 on outliers, 0 on inliers.
        The per-point loss is weighted linearly with the distance from the scan centre
        (1 at 0 m -> 2 at >= 55 m) and reduced with OHEM (mean of the hardest
        max(512, 30%) points), separately for outliers and inliers.
    """

    def __init__(
        self,
        num_classes,
        matcher,
        weight_dict,
        eos_coef,
        anomaly_class_id,
        ohem_frac,
        ohem_min_k,
        distance_weight_min,
        distance_weight_max,
        distance_weight_linear_end,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.anomaly_class_id = anomaly_class_id
        self.ohem_frac = ohem_frac
        self.ohem_min_k = ohem_min_k
        self.distance_weight_min = distance_weight_min
        self.distance_weight_max = distance_weight_max
        self.distance_weight_linear_end = distance_weight_linear_end
        self.losses = ["labels", "masks", "bboxs", "contrastive"]

        empty_weight = torch.ones(num_classes + 1)
        empty_weight[-1] = eos_coef
        self.register_buffer("ce_class_weights", empty_weight)

    @staticmethod
    def msp_anomaly_score(pred_logits: torch.Tensor, pred_masks: torch.Tensor) -> torch.Tensor:
        """Per-point MSP anomaly score. pred_logits: [Q, C+1], pred_masks: [N, Q] -> [N]."""
        probs = F.softmax(pred_logits, dim=-1)[:, :-1]
        point_probs = pred_masks.float().sigmoid().matmul(probs)
        return 1.0 - point_probs.max(dim=1).values

    def _ohem_mean(self, loss_vec, device, count):
        if loss_vec is None or loss_vec.numel() == 0:
            return torch.tensor(0.0, device=device)
        k = max(1, min(loss_vec.numel(), max(self.ohem_min_k, int(self.ohem_frac * max(1, count)))))
        topk_vals, _ = torch.topk(loss_vec, k, largest=True, sorted=False)
        return topk_vals.mean()

    def loss_contrastive(self, outputs, targets, raw_coordinates):
        pred_masks_list = outputs["pred_masks"]
        pred_logits_list = outputs["pred_logits"]
        device = pred_logits_list[0].device

        total_loss = torch.tensor(0.0, device=device)
        offset = 0
        for batch_id in range(len(targets)):
            target_masks = targets[batch_id]["masks"]
            num_points = pred_masks_list[batch_id].shape[0]
            if target_masks.shape[0] == 0:
                ood_mask = torch.zeros(num_points, dtype=torch.bool, device=device)
            else:
                ood_mask = target_masks.sum(dim=0) > 0
            id_mask = ~ood_mask

            coords = raw_coordinates[offset : offset + num_points, :3].to(device)
            offset += num_points
            t = torch.clamp(torch.norm(coords, dim=1) / max(1e-6, self.distance_weight_linear_end), 0.0, 1.0)
            distance_weights = self.distance_weight_min + (self.distance_weight_max - self.distance_weight_min) * t

            score = self.msp_anomaly_score(pred_logits_list[batch_id], pred_masks_list[batch_id])

            loss_vec_ood = None
            if ood_mask.sum() > 0:
                ood_score = score[ood_mask]
                loss_vec_ood = F.binary_cross_entropy_with_logits(
                    ood_score, torch.ones_like(ood_score), reduction="none"
                ) * distance_weights[ood_mask]
            loss_vec_id = None
            if id_mask.sum() > 0:
                id_score = score[id_mask]
                loss_vec_id = F.binary_cross_entropy_with_logits(
                    id_score, torch.zeros_like(id_score), reduction="none"
                ) * distance_weights[id_mask]

            loss_ood = self._ohem_mean(loss_vec_ood, device, int(ood_mask.sum().item()))
            loss_id = self._ohem_mean(loss_vec_id, device, int(id_mask.sum().item()))
            total_loss += 0.5 * (loss_id + loss_ood)

        if len(targets) > 0:
            total_loss = total_loss / len(targets)
        return {"loss_contrastive": total_loss}

    def loss_labels(self, outputs, targets, indices):
        src_logits = outputs["pred_logits"].float()

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        target_classes[idx] = target_classes_o

        loss_ce = F.cross_entropy(
            src_logits.transpose(1, 2), target_classes, self.ce_class_weights, ignore_index=255
        )
        return {"loss_ce": loss_ce}

    def loss_masks(self, outputs, targets, indices):
        loss_masks = []
        loss_dices = []

        for batch_id, (map_id, target_id) in enumerate(indices):
            map = outputs["pred_masks"][batch_id][:, map_id].T
            target_mask = targets[batch_id]["masks"][target_id].float()
            num_masks = target_mask.shape[0]

            loss_masks.append(sigmoid_ce_loss_jit(map, target_mask, num_masks))
            loss_dices.append(dice_loss_jit(map, target_mask, num_masks))
        return {
            "loss_mask": torch.sum(torch.stack(loss_masks)),
            "loss_dice": torch.sum(torch.stack(loss_dices)),
        }

    def loss_bboxs(self, outputs, targets, indices):
        loss_box = torch.zeros(1, device=outputs["pred_bboxs"].device)
        for batch_id, (map_id, target_id) in enumerate(indices):
            pred_bboxs = outputs["pred_bboxs"][batch_id, map_id, :]
            target_bboxs = targets[batch_id]["bboxs"][target_id]
            target_classes = targets[batch_id]["labels"][target_id]
            keep_things = target_classes < 8
            if torch.any(keep_things):
                target_bboxs = target_bboxs[keep_things]
                pred_bboxs = pred_bboxs[keep_things]
                num_bboxs = target_bboxs.shape[0]
                loss_box += box_loss_jit(pred_bboxs, target_bboxs, num_bboxs)
        return {"loss_box": loss_box}

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def get_loss(self, loss, outputs, targets, indices):
        loss_map = {"labels": self.loss_labels, "masks": self.loss_masks, "bboxs": self.loss_bboxs}
        return loss_map[loss](outputs, targets, indices)

    def forward(self, outputs, targets, raw_coordinates):
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}

        # split ground truth into inlier and pasted-outlier masks
        normal_targets, anomaly_targets = [], []
        for target in targets:
            is_anomaly = target["labels"] == self.anomaly_class_id
            normal_target, anomaly_target = {}, {}
            for key, value in target.items():
                if key in ("labels", "masks", "bboxs"):
                    normal_target[key] = value[~is_anomaly]
                    anomaly_target[key] = value[is_anomaly]
                else:
                    normal_target[key] = value
                    anomaly_target[key] = value
            normal_targets.append(normal_target)
            anomaly_targets.append(anomaly_target)

        indices = self.matcher(outputs_without_aux, normal_targets)

        losses = {}
        for loss in self.losses:
            if loss == "contrastive":
                losses.update(self.loss_contrastive(outputs, anomaly_targets, raw_coordinates))
            else:
                losses.update(self.get_loss(loss, outputs, normal_targets, indices))

        # auxiliary decoder outputs: inlier losses only
        for i, aux_outputs in enumerate(outputs["aux_outputs"]):
            indices = self.matcher(aux_outputs, normal_targets)
            for loss in self.losses:
                if loss != "contrastive":
                    l_dict = self.get_loss(loss, aux_outputs, normal_targets, indices)
                    losses.update({k + f"_{i}": v for k, v in l_dict.items()})
        return losses
