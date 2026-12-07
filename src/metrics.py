
import torch


@torch.no_grad()
def segmentation_metrics(
    logits,
    targets,
    valid_mask=None,
    threshold=0.5,
    eps=1e-7
):

    probs = torch.sigmoid(logits)

    preds = (
        probs >= threshold
    ).float()

    targets = (
        targets >= 0.5
    ).float()

    if valid_mask is None:
        valid_mask = torch.ones_like(targets)

    valid = (
        valid_mask > 0.5
    ).float()

    dims = (1, 2, 3)

    tp = (
        preds * targets * valid
    ).sum(dim=dims)

    fp = (
        preds * (1 - targets) * valid
    ).sum(dim=dims)

    fn = (
        (1 - preds) * targets * valid
    ).sum(dim=dims)

    tn = (
        (1 - preds)
        * (1 - targets)
        * valid
    ).sum(dim=dims)

    dice = (
        2 * tp + eps
    ) / (
        2 * tp + fp + fn + eps
    )

    iou = (
        tp + eps
    ) / (
        tp + fp + fn + eps
    )

    precision = tp / (
        tp + fp + eps
    )

    recall = tp / (
        tp + fn + eps
    )

    accuracy = (
        tp + tn
    ) / (
        tp + tn + fp + fn + eps
    )

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy
    }
