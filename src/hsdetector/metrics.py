"""
metrics.py — Vectorized pure-NumPy S-Score evaluation, O(N log N) validation-only
threshold calibration, and label-free inference-time selective abstention.

S-Score formulation (HM Projektstudium Challenge objective):
    MCC_norm = (MCC + 1) / 2
    S-Score  = (MCC_norm + F2) / 2
Combines class-imbalance-aware correlation (MCC) with recall-prioritized F2
(beta=2 weights false negatives 4x more strongly than false positives).

Implementation guarantees:
  1. Strictly separates validation threshold selection from held-out test
     reporting to avoid optimistic threshold selection.
  2. Performs inference-time uncertainty abstention based solely on decision
     margin ``|p - threshold|`` without ground-truth label access.
  3. Sweeps candidate thresholds in vectorized O(N log N) pure NumPy.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ClassificationReport:
    threshold: float
    n_samples: int
    n_evaluated: int
    abstain_rate: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    f2: float
    mcc: float
    mcc_norm: float
    s_score: float
    roc_auc: float
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> Dict[str, float | int]:
        return asdict(self)


def logits_to_positive_probs(predictions: np.ndarray) -> np.ndarray:
    """Convert 1D logits, 2-column logits, or probabilities into positive-class probs."""
    arr = np.asarray(predictions, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 2:
        shifted = arr - np.max(arr, axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
        return probs[:, 1]
    arr = arr.reshape(-1)
    if arr.size > 0 and np.min(arr) >= 0.0 and np.max(arr) <= 1.0:
        return arr
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -50.0, 50.0)))


def compute_roc_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Exact rank-based ROC-AUC (Mann-Whitney U) in pure NumPy."""
    yt = np.asarray(y_true, dtype=int)
    pr = np.asarray(probs, dtype=float)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(pr)
    sorted_p = pr[order]
    sorted_y = yt[order]

    # Average ranks for ties (1-indexed)
    ranks = np.empty(len(pr), dtype=float)
    i = 0
    while i < len(sorted_p):
        j = i
        while j + 1 < len(sorted_p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1

    sum_pos_ranks = float(np.sum(ranks[sorted_y == 1]))
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _metrics_from_counts(tp: float, fp: float, tn: float, fn: float) -> Tuple[float, float, float, float, float, float, float, float]:
    total = tp + fp + tn + fn
    acc = (tp + tn) / total if total > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    f2 = (5.0 * prec * rec / (4.0 * prec + rec)) if (4.0 * prec + rec) > 0 else 0.0

    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = float(((tp * tn) - (fp * fn)) / denom) if denom > 0 else 0.0
    mcc_norm = 0.5 * (mcc + 1.0)
    s_score = 0.5 * (mcc_norm + f2)
    return float(acc), float(prec), float(rec), float(f1), float(f2), float(mcc), float(mcc_norm), float(s_score)


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    threshold: float = 0.50,
    abstain_mask: Optional[np.ndarray] = None,
) -> ClassificationReport:
    """Compute binary hate-speech metrics and S-Score, optionally excluding abstained items."""
    yt_all = np.asarray(y_true, dtype=int)
    pr_all = np.asarray(probs, dtype=float)
    n_total = len(yt_all)

    if abstain_mask is not None:
        keep = ~np.asarray(abstain_mask, dtype=bool)
        yt = yt_all[keep]
        pr = pr_all[keep]
    else:
        yt = yt_all
        pr = pr_all

    n_eval = len(yt)
    abstain_rate = 1.0 - (n_eval / max(n_total, 1))
    preds = (pr >= threshold).astype(int)

    tp = int(np.sum((preds == 1) & (yt == 1)))
    fp = int(np.sum((preds == 1) & (yt == 0)))
    tn = int(np.sum((preds == 0) & (yt == 0)))
    fn = int(np.sum((preds == 0) & (yt == 1)))

    acc, prec, rec, f1, f2, mcc, mcc_norm, s_score = _metrics_from_counts(tp, fp, tn, fn)
    roc_auc = compute_roc_auc(yt, pr)

    return ClassificationReport(
        threshold=float(threshold),
        n_samples=n_total,
        n_evaluated=n_eval,
        abstain_rate=float(abstain_rate),
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        f2=f2,
        mcc=mcc,
        mcc_norm=mcc_norm,
        s_score=s_score,
        roc_auc=roc_auc,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def find_optimal_s_score_threshold(
    y_val: np.ndarray,
    val_probs: np.ndarray,
) -> Tuple[float, float, pd.DataFrame]:
    """
    O(N log N) vectorized threshold sweep on **validation data only**, returning
    ``(best_threshold, best_s_score, sweep_curve_df)``.
    """
    yt = np.asarray(y_val, dtype=int)
    pr = np.asarray(val_probs, dtype=float)

    order = np.argsort(-pr, kind="mergesort")
    sorted_p = pr[order]
    sorted_y = yt[order]

    total_pos = float(np.sum(sorted_y == 1))
    total_neg = float(np.sum(sorted_y == 0))
    if total_pos == 0 or total_neg == 0:
        return 0.50, 0.0, pd.DataFrame()

    # Evaluate only at distinct probability boundaries
    distinct_idx = np.where(np.diff(sorted_p) != 0)[0]
    cut_indices = np.concatenate([distinct_idx, [len(sorted_p) - 1]])

    cum_tp = np.cumsum(sorted_y == 1)[cut_indices].astype(float)
    cum_fp = np.cumsum(sorted_y == 0)[cut_indices].astype(float)
    cum_fn = total_pos - cum_tp
    cum_tn = total_neg - cum_fp
    thresholds = sorted_p[cut_indices]

    prec = np.divide(cum_tp, cum_tp + cum_fp, out=np.zeros_like(cum_tp), where=(cum_tp + cum_fp) > 0)
    rec = np.divide(cum_tp, total_pos, out=np.zeros_like(cum_tp), where=total_pos > 0)
    f2_denom = 4.0 * prec + rec
    f2 = np.divide(5.0 * prec * rec, f2_denom, out=np.zeros_like(prec), where=f2_denom > 0)

    mcc_denom = np.sqrt((cum_tp + cum_fp) * (cum_tp + cum_fn) * (cum_tn + cum_fp) * (cum_tn + cum_fn))
    mcc = np.divide(
        (cum_tp * cum_tn) - (cum_fp * cum_fn),
        mcc_denom,
        out=np.zeros_like(cum_tp),
        where=mcc_denom > 0,
    )
    s_scores = 0.5 * (0.5 * (mcc + 1.0) + f2)

    # Ignore degenerate all-positive / all-negative thresholds
    valid = (cum_tp + cum_fp > 0) & (cum_tn + cum_fn > 0)
    if not np.any(valid):
        return 0.50, 0.0, pd.DataFrame()

    curve_df = pd.DataFrame(
        {
            "threshold": thresholds[valid],
            "precision": prec[valid],
            "recall": rec[valid],
            "f2": f2[valid],
            "mcc": mcc[valid],
            "s_score": s_scores[valid],
        }
    ).sort_values("threshold").reset_index(drop=True)

    best_row = curve_df.loc[curve_df["s_score"].idxmax()]
    return float(best_row["threshold"]), float(best_row["s_score"]), curve_df


def select_abstain_mask(
    probs: np.ndarray,
    *,
    threshold: float = 0.50,
    abstain_fraction: float = 0.15,
) -> np.ndarray:
    """
    Strictly **inference-time** uncertainty abstention (zero ground-truth label
    access!): marks the ``abstain_fraction`` of samples closest to the decision
    boundary ``|p - threshold|`` for human moderator escalation.
    """
    pr = np.asarray(probs, dtype=float)
    n = len(pr)
    mask = np.zeros(n, dtype=bool)
    k = int(np.floor(n * abstain_fraction))
    if k <= 0:
        return mask
    margins = np.abs(pr - threshold)
    uncertain_idx = np.argsort(margins, kind="mergesort")[:k]
    mask[uncertain_idx] = True
    return mask


def compute_selective_abstention_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    threshold: float = 0.50,
    abstain_fractions: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
) -> pd.DataFrame:
    """Compute S-Score, F2, and error rate as a function of human-review abstention rate."""
    rows = []
    for frac in abstain_fractions:
        mask = select_abstain_mask(probs, threshold=threshold, abstain_fraction=frac)
        rep = compute_binary_metrics(y_true, probs, threshold=threshold, abstain_mask=mask)
        rows.append(
            {
                "abstain_fraction": float(frac),
                "coverage": 1.0 - rep.abstain_rate,
                "s_score": rep.s_score,
                "f2": rep.f2,
                "mcc": rep.mcc,
                "error_rate": 1.0 - rep.accuracy,
                "n_evaluated": rep.n_evaluated,
            }
        )
    return pd.DataFrame(rows)


def cli_main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate binary hate-speech predictions CSV with S-Score and selective abstention."
    )
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--prob-col", default="prob")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--abstain-fraction", type=float, default=0.0)
    args = parser.parse_args(argv)

    df = pd.read_csv(args.predictions_csv)
    y = df[args.label_col].to_numpy(dtype=int)
    p = df[args.prob_col].to_numpy(dtype=float)
    mask = (
        select_abstain_mask(p, threshold=args.threshold, abstain_fraction=args.abstain_fraction)
        if args.abstain_fraction > 0
        else None
    )
    report = compute_binary_metrics(y, p, threshold=args.threshold, abstain_mask=mask)
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    cli_main()
