from __future__ import annotations
import torch
import torch.nn.functional as F
from ultralytics.utils.loss import PoseLoss26


class KBCPoseLoss26(PoseLoss26):
    """PoseLoss26 augmented with Keypoint Bounding-box Constraint (KBC) loss."""

    def __init__(self, model, tal_topk: int = 10, tal_topk2=None, lambda_kbc: float = 0.1):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.lambda_kbc = lambda_kbc

    def calculate_keypoints_loss(
        self,
        masks: torch.Tensor,
        target_gt_idx: torch.Tensor,
        keypoints: torch.Tensor,
        batch_idx: torch.Tensor,
        stride_tensor: torch.Tensor,
        target_bboxes: torch.Tensor,
        pred_kpts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kpts_loss, kpts_obj_loss, rle_loss = super().calculate_keypoints_loss(
            masks, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
        )

        if masks.any() and self.lambda_kbc > 0.0:
            # Note: target_bboxes is already scaled by stride_tensor inside super().calculate_keypoints_loss()
            pred_kpt_xy = pred_kpts[masks][..., :2]  # [N_pos, K, 2]
            kpt_min = pred_kpt_xy.min(dim=1).values  # [N_pos, 2]
            kpt_max = pred_kpt_xy.max(dim=1).values  # [N_pos, 2]

            gt_boxes = target_bboxes[masks]
            out_of_bounds_min = F.relu(gt_boxes[:, :2] - kpt_min).sum(dim=-1)
            out_of_bounds_max = F.relu(kpt_max - gt_boxes[:, 2:]).sum(dim=-1)

            loss_kbc = (out_of_bounds_min + out_of_bounds_max).mean()
            kpts_loss = kpts_loss + loss_kbc * self.lambda_kbc

        return kpts_loss, kpts_obj_loss, rle_loss
