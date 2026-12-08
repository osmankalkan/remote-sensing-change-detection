"""Evaluation metrics for Remote Sensing Change Detection."""
import torch


def _compute_scores_from_counts(tp: float, fp: float, fn: float, tn: float, eps: float = 1e-7) -> dict:
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    f1 = (2.0 * precision * recall) / (precision + recall + eps)
    iou = tp / (tp + fp + fn + eps)
    oa = (tp + tn) / (tp + tn + fp + fn + eps)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "oa": float(oa),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


class ChangeDetectionMetrics:
    """
    Accumulates confusion matrix statistics across batches and computes:
    - Precision
    - Recall
    - F1-Score
    - Change-IoU (Intersection over Union for the change class)
    - Overall Accuracy (OA)
    """

    def __init__(self, threshold=0.5, eps=1e-7):
        self.threshold = float(threshold)
        self.eps = float(eps)
        self.reset()

    def reset(self):
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0

    @torch.no_grad()
    def update(self, logits_or_probs, targets, from_logits: bool = True):
        """
        Update running metrics with a batch.

        Args:
            logits_or_probs: Tensor of raw logits (if from_logits=True) or probabilities [B, 1, H, W].
            targets: Tensor of binary targets [B, 1, H, W].
            from_logits: Whether to apply sigmoid to logits_or_probs before thresholding.
        """
        probs = torch.sigmoid(logits_or_probs) if from_logits else logits_or_probs

        preds = (probs >= self.threshold).view(-1)
        labels = (targets >= 0.5).view(-1)

        self.tp += (preds & labels).sum().item()
        self.fp += (preds & (~labels)).sum().item()
        self.fn += ((~preds) & labels).sum().item()
        self.tn += ((~preds) & (~labels)).sum().item()

    def compute(self):
        return _compute_scores_from_counts(self.tp, self.fp, self.fn, self.tn, eps=self.eps)


class ThresholdSweeper:
    """
    Vectorized multi-threshold evaluator that finds the optimal decision threshold
    for IoU / F1 in O(1) memory across batches.
    """

    def __init__(self, thresholds=None, eps=1e-7):
        if thresholds is None:
            thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]
        self.thresholds = [float(t) for t in thresholds]
        self.eps = float(eps)
        self.reset()

    def reset(self):
        n = len(self.thresholds)
        self.tp = torch.zeros(n, dtype=torch.float64)
        self.fp = torch.zeros(n, dtype=torch.float64)
        self.fn = torch.zeros(n, dtype=torch.float64)
        self.tn = torch.zeros(n, dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits_or_probs, targets, from_logits: bool = True):
        probs = torch.sigmoid(logits_or_probs) if from_logits else logits_or_probs
        probs_flat = probs.detach().reshape(1, -1)
        labels_flat = (targets.detach() >= 0.5).reshape(1, -1)

        thresh_t = torch.tensor(self.thresholds, device=probs_flat.device, dtype=probs_flat.dtype).unsqueeze(1)
        preds = probs_flat >= thresh_t  # [T, N]

        self.tp += (preds & labels_flat).sum(dim=1).cpu().to(torch.float64)
        self.fp += (preds & (~labels_flat)).sum(dim=1).cpu().to(torch.float64)
        self.fn += ((~preds) & labels_flat).sum(dim=1).cpu().to(torch.float64)
        self.tn += ((~preds) & (~labels_flat)).sum(dim=1).cpu().to(torch.float64)

    def compute(self, optimize_for: str = "iou"):
        if optimize_for not in ("iou", "f1"):
            raise ValueError(f"optimize_for must be 'iou' or 'f1', got {optimize_for!r}")

        curve = []
        for i, thr in enumerate(self.thresholds):
            scores = _compute_scores_from_counts(
                self.tp[i].item(),
                self.fp[i].item(),
                self.fn[i].item(),
                self.tn[i].item(),
                eps=self.eps,
            )
            scores["threshold"] = thr
            curve.append(scores)

        best_iou_entry = max(curve, key=lambda r: r["iou"])
        best_f1_entry = max(curve, key=lambda r: r["f1"])
        best_entry = best_iou_entry if optimize_for == "iou" else best_f1_entry

        return {
            "optimize_for": optimize_for,
            "best_threshold": best_entry["threshold"],
            "best_iou": best_iou_entry["iou"],
            "best_iou_threshold": best_iou_entry["threshold"],
            "best_f1": best_f1_entry["f1"],
            "best_f1_threshold": best_f1_entry["threshold"],
            "curve": curve,
        }
