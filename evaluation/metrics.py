"""
metrics.py — Pure metric computation functions.

All functions are stateless and operate on lists of binary relevance labels.
No LLM calls or I/O happen here.
"""

from __future__ import annotations
import math

def precision(relevant: list[bool]) -> float:
    """Fraction of retrieved items that are relevant."""
    if not relevant:
        return 0.0
    return sum(relevant) / len(relevant)

def recall(tp: int, total_relevant: int) -> float:
    """Fraction of all relevant items that were retrieved."""
    if total_relevant == 0:
        return 0.0
    return tp / total_relevant

def f1_score(p: float, r: float) -> float:
    """Harmonic mean of precision and recall."""
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)

def accuracy(tp: int, tn: int, fp: int, fn: int) -> float:
    """Overall accuracy."""
    total = tp + tn + fp + fn
    if total == 0:
        return 0.0
    return (tp + tn) / total

def precision_at_k(relevance_labels: list[bool], k: int = 10) -> float:
    """Precision considering only the top-k retrieved items."""
    top_k = relevance_labels[:k]
    if not top_k:
        return 0.0
    return sum(top_k) / len(top_k)

def precision_at_each_k(relevance_labels: list[bool]) -> list[tuple[int, float]]:
    """
    Returns [(k, P@k)] for k = 1 .. len(relevance_labels).
    Useful for plotting the Precision-Recall style curve.
    """
    points = []
    running_relevant = 0
    for k, is_rel in enumerate(relevance_labels, start=1):
        running_relevant += int(is_rel)
        points.append((k, running_relevant / k))
    return points

def interpolated_precision_recall(
    relevance_labels: list[bool], total_relevant: int
) -> list[tuple[float, float]]:
    """
    Compute 11-point interpolated Precision-Recall curve.

    Returns list of (recall_level, interpolated_precision) for
    recall_levels = [0.0, 0.1, 0.2, ..., 1.0].
    """
    if total_relevant == 0:
        return [(r, 0.0) for r in [i / 10 for i in range(11)]]

    raw_points: list[tuple[float, float]] = []
    tp_so_far = 0
    for k, is_rel in enumerate(relevance_labels, start=1):
        tp_so_far += int(is_rel)
        r = tp_so_far / total_relevant
        p = tp_so_far / k
        raw_points.append((r, p))

    recall_levels = [i / 10 for i in range(11)]
    interpolated: list[tuple[float, float]] = []
    for level in recall_levels:
        max_p = 0.0
        for r, p in raw_points:
            if r >= level:
                max_p = max(max_p, p)
        interpolated.append((level, max_p))

    return interpolated

def compute_all_metrics(
    relevance_labels: list[bool], total_relevant: int
) -> dict:
    """
    Master function — compute all metrics from a single ranked list.

    Args:
        relevance_labels: ordered list where True = relevant, per retrieved item
        total_relevant: total number of relevant items in the universe (for recall)

    Returns:
        Dict with all metric values
    """
    tp = sum(relevance_labels)
    fp = len(relevance_labels) - tp
    fn = max(0, total_relevant - tp)
    tn = 0

    p = precision(relevance_labels)
    r = recall(tp, total_relevant)
    f1 = f1_score(p, r)
    acc = accuracy(tp, tn, fp, fn)
    p_at_10 = precision_at_k(relevance_labels, k=10)

    pr_curve = interpolated_precision_recall(relevance_labels, total_relevant)

    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(acc, 4),
        "precision_at_10": round(p_at_10, 4),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "total_retrieved": len(relevance_labels),
        "total_relevant": total_relevant,
        "pr_curve": pr_curve,
    }
