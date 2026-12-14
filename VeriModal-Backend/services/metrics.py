"""Classification metrics (numpy only). Positive class = FAKE.

These functions only compute numbers from labels and scores that the caller
supplies. They never choose or tune a threshold.
"""

import numpy as np


def confusion(labels, predictions):
    labels = np.asarray(labels, dtype=int)
    predictions = np.asarray(predictions, dtype=int)
    return {
        "tp": int(np.sum((labels == 1) & (predictions == 1))),
        "fp": int(np.sum((labels == 0) & (predictions == 1))),
        "tn": int(np.sum((labels == 0) & (predictions == 0))),
        "fn": int(np.sum((labels == 1) & (predictions == 0))),
    }


def _ratio(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


def roc_auc(labels, scores):
    """Rank-based AUC (Mann-Whitney U) with tie handling. None if one class is absent."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives, negatives = scores[labels == 1], scores[labels == 0]
    if len(positives) == 0 or len(negatives) == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = ranks[labels == 1].sum()
    u = rank_sum - len(positives) * (len(positives) + 1) / 2
    return float(u / (len(positives) * len(negatives)))


def compute_metrics(labels, fake_scores, threshold=0.5):
    """Metrics at a FIXED threshold. ``labels``: 1 = fake, 0 = real."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(fake_scores, dtype=float)
    predictions = (scores >= threshold).astype(int)
    c = confusion(labels, predictions)
    precision = _ratio(c["tp"], c["tp"] + c["fp"])
    recall = _ratio(c["tp"], c["tp"] + c["fn"])
    f1 = (None if precision is None or recall is None or precision + recall == 0
          else 2 * precision * recall / (precision + recall))
    specificity = _ratio(c["tn"], c["tn"] + c["fp"])
    return {
        "n_samples": int(len(labels)),
        "n_real": int(np.sum(labels == 0)),
        "n_fake": int(np.sum(labels == 1)),
        "threshold": threshold,
        "accuracy": _ratio(c["tp"] + c["tn"], len(labels)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "false_positive_rate": None if specificity is None else 1 - specificity,
        "false_negative_rate": None if recall is None else 1 - recall,
        "roc_auc": roc_auc(labels, scores),
        "confusion_matrix": {"labels": ["real", "fake"], **c},
    }
