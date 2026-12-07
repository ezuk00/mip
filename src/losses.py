
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# BCE + Dice Loss
# ==========================================

class BCEDiceLoss(nn.Module):

    def __init__(
        self,
        bce_weight=0.5,
        dice_weight=0.5,
        smooth=1e-6
    ):

        super().__init__()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth

    def forward(
        self,
        logits,
        targets,
        valid_mask=None
    ):

        if valid_mask is None:
            valid_mask = torch.ones_like(targets)

        # BCE Loss
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none"
        )

        bce = (
            (bce * valid_mask).sum()
            / valid_mask.sum().clamp_min(1)
        )

        # Dice Loss
        probs = torch.sigmoid(logits)

        probs = probs * valid_mask
        targets = targets * valid_mask

        dims = (1, 2, 3)

        intersection = (
            probs * targets
        ).sum(dim=dims)

        denominator = (
            probs.sum(dim=dims)
            + targets.sum(dim=dims)
        )

        dice = (
            2 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        dice_loss = 1 - dice.mean()

        total_loss = (
            self.bce_weight * bce
            + self.dice_weight * dice_loss
        )

        return total_loss
