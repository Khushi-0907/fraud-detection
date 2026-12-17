"""Charts for the README. Skipped automatically if matplotlib is missing."""
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve

from .explain import contributions


def save_all(report_dir: Path, y_test, probas: dict, cost_tbl, chosen_threshold: float,
             model, X_sample, best_iteration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for name, p in probas.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        ax.plot(rec, prec, label=name)
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve (test set)", ylim=(0, 1.02))
    ax.legend(); fig.tight_layout(); fig.savefig(report_dir / "pr_curve.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(cost_tbl["threshold"], cost_tbl["total_cost"] / 1e6, label="Total cost")
    ax.plot(cost_tbl["threshold"], cost_tbl["missed_cost"] / 1e6, ls="--", label="Missed fraud")
    ax.plot(cost_tbl["threshold"], cost_tbl["alarm_cost"] / 1e6, ls=":", label="False alarms")
    ax.axvline(chosen_threshold, color="k", lw=0.8)
    ax.set(xlabel="Decision threshold (log scale)", ylabel="Cost (millions)", title="Cost vs threshold (validation set)",
           xscale="log", xlim=(1e-3, 1), ylim=(0, max(60, 1.3 * cost_tbl["total_cost"].min() / 1e6)))
    ax.legend(); fig.tight_layout(); fig.savefig(report_dir / "cost_curve.png", dpi=150); plt.close(fig)

    imp = np.abs(contributions(model, X_sample, best_iteration)[:, :-1]).mean(axis=0)
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(np.array(X_sample.columns)[order], imp[order])
    ax.set(xlabel="Mean |SHAP value| (log-odds)", title="What drives the model (test sample)")
    fig.tight_layout(); fig.savefig(report_dir / "feature_importance.png", dpi=150); plt.close(fig)
