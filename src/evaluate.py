"""Metrics and the cost-based decision threshold."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

DEFAULT_GRID = np.unique(np.concatenate([np.geomspace(1e-4, 0.01, 25), np.linspace(0.01, 0.99, 99)]))


def cost_table(y_true, proba, amount, false_alarm_cost, thresholds=None) -> pd.DataFrame:
    """Total cost at every threshold: missed fraud (= its amount) + false alarms.

    Sorting once and using cumulative sums keeps this fast on millions of rows.
    """
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(proba, dtype=float)
    a = np.asarray(amount, dtype=float)
    thresholds = DEFAULT_GRID if thresholds is None else np.asarray(thresholds, dtype=float)

    order = np.argsort(-p, kind="stable")
    p_s, y_s, a_s = p[order], y[order], a[order]
    cum_fraud_amt = np.concatenate([[0.0], np.cumsum(a_s * y_s)])
    cum_tp = np.concatenate([[0], np.cumsum(y_s)])
    cum_fp = np.concatenate([[0], np.cumsum(~y_s)])

    k = np.searchsorted(-p_s, -thresholds, side="right")   # how many rows have p >= threshold
    tp, fp = cum_tp[k], cum_fp[k]
    total_fraud = cum_tp[-1]
    missed_cost = cum_fraud_amt[-1] - cum_fraud_amt[k]
    alarm_cost = fp * false_alarm_cost
    return pd.DataFrame({
        "threshold": thresholds,
        "flagged": k,
        "tp": tp,
        "fp": fp,
        "fn": total_fraud - tp,
        "precision": np.where(k > 0, tp / np.maximum(k, 1), 0.0),
        "recall": tp / max(total_fraud, 1),
        "missed_cost": missed_cost,
        "alarm_cost": alarm_cost,
        "total_cost": missed_cost + alarm_cost,
    })


def best_threshold(table: pd.DataFrame) -> float:
    """Lowest-cost threshold. If several tie, use the middle of the tied range."""
    best = table["total_cost"].min()
    tied = table.loc[table["total_cost"] == best, "threshold"]
    return float((tied.min() + tied.max()) / 2)


def recall_at_precision(y_true, proba, min_precision=0.9) -> float:
    prec, rec, _ = precision_recall_curve(y_true, proba)
    ok = prec >= min_precision
    return float(rec[ok].max()) if ok.any() else 0.0


def summarize(y_true, proba, amount, threshold, false_alarm_cost) -> dict:
    """Metrics for one model on one split at a fixed threshold."""
    y = np.asarray(y_true, dtype=bool)
    row = cost_table(y, proba, amount, false_alarm_cost, thresholds=[threshold]).iloc[0]
    approve_all = float(np.asarray(amount, dtype=float)[y].sum())   # nothing flagged: every fraud is lost
    return {
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "recall_at_90_precision": recall_at_precision(y, proba, 0.9),
        "threshold": float(threshold),
        "precision": float(row.precision),
        "recall": float(row.recall),
        "flagged": int(row.flagged),
        "true_positives": int(row.tp),
        "false_positives": int(row.fp),
        "missed_frauds": int(row.fn),
        "total_cost": float(row.total_cost),
        "approve_everything_cost": approve_all,
        "loss_reduction_pct": float(100 * (1 - row.total_cost / approve_all)) if approve_all > 0 else 0.0,
        "n_rows": int(len(y)),
        "n_fraud": int(y.sum()),
    }
