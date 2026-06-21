"""Classification metrics used throughout paper §4."""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def confusion_matrix(y_true: Sequence[str], y_pred: Sequence[str],
                     unsafe_label: str = "unsafe") -> Dict[str, int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == unsafe_label and p == unsafe_label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != unsafe_label and p == unsafe_label)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == unsafe_label and p != unsafe_label)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t != unsafe_label and p != unsafe_label)
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def binary_metrics(y_true: Sequence[str], y_pred: Sequence[str],
                   unsafe_label: str = "unsafe") -> Dict[str, float]:
    cm = confusion_matrix(y_true, y_pred, unsafe_label)
    tp, fp, fn, tn = cm["TP"], cm["FP"], cm["FN"], cm["TN"]
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    accuracy = (tp + tn) / max(1, tp + tn + fp + fn)
    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "accuracy": float(accuracy),
    }


def threshold_calibrate_youden(probs: Sequence[float], y_true: Sequence[str],
                               grid: int = 101, unsafe_label: str = "unsafe") -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.array([1 if v == unsafe_label else 0 for v in y_true], dtype=np.int64)
    thresholds = np.linspace(0.0, 1.0, int(grid))
    best_j, best_t = -np.inf, 0.5
    for t in thresholds:
        pred = (p >= t).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        tpr = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        j = tpr - fpr
        if j > best_j:
            best_j = j
            best_t = float(t)
    return best_t
