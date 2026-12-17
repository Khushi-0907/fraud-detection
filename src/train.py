"""Train, pick the threshold on validation data, evaluate on the test set, save artifacts.

    python -m src.train                      # uses data/paysim.csv, else generates synthetic data
    python -m src.train --data path/to.csv
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

from . import config
from .evaluate import best_threshold, cost_table, summarize
from .features import FEATURE_COLUMNS, build_features, in_scope

USE_COLS = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest", "isFraud"]


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def time_split(df: pd.DataFrame):
    """Earliest 60% of the timeline -> train, next 20% -> validation, last 20% -> test."""
    max_step = df["step"].max()
    t_end = int(max_step * config.TRAIN_FRAC)
    v_end = int(max_step * (config.TRAIN_FRAC + config.VAL_FRAC))
    return (df[df.step <= t_end], df[(df.step > t_end) & (df.step <= v_end)], df[df.step > v_end],
            {"train_steps": [int(df.step.min()), t_end], "val_steps": [t_end + 1, v_end],
             "test_steps": [v_end + 1, int(max_step)]})


def train_pipeline(df: pd.DataFrame, out_dir: Path, report_dir: Path | None = None,
                   false_alarm_cost: float = config.FALSE_ALARM_COST, n_estimators: int = 400,
                   data_source: str = "unknown") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df[in_scope(df)].reset_index(drop=True)
    train, val, test = time_split(df)[:3]
    split_info = time_split(df)[3]
    X_tr, X_va, X_te = (build_features(d) for d in (train, val, test))
    y_tr, y_va, y_te = (d["isFraud"].to_numpy() for d in (train, val, test))
    for name, y in (("train", y_tr), ("validation", y_va), ("test", y_te)):
        if y.sum() == 0:
            raise ValueError(f"No fraud rows in the {name} split. Use more data.")

    # Baseline: logistic regression with log-scaled inputs so it gets a fair chance.
    logreg = Pipeline([
        ("log", FunctionTransformer(signed_log1p)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ]).fit(X_tr, y_tr)

    # Main model: XGBoost with class weighting for the 0.1-0.3% fraud rate.
    xgb = XGBClassifier(
        n_estimators=n_estimators, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=(len(y_tr) - y_tr.sum()) / y_tr.sum(), tree_method="hist",
        eval_metric="aucpr", early_stopping_rounds=30, n_jobs=-1, random_state=config.RANDOM_STATE,
    ).fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    best_it = int(xgb.best_iteration)

    models = {"logistic_regression": logreg, "xgboost": xgb}
    p_val = {n: m.predict_proba(X_va)[:, 1] for n, m in models.items()}
    p_test = {n: m.predict_proba(X_te)[:, 1] for n, m in models.items()}

    # Threshold chosen on VALIDATION data only, then frozen for the test set.
    metrics, thresholds, tables = {}, {}, {}
    for n in models:
        tables[n] = cost_table(y_va, p_val[n], val["amount"], false_alarm_cost)
        thresholds[n] = best_threshold(tables[n])
        metrics[n] = summarize(y_te, p_test[n], test["amount"], thresholds[n], false_alarm_cost)

    joblib.dump(xgb, out_dir / "model.joblib")
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_source": data_source,
        "features": FEATURE_COLUMNS,
        "scope_types": list(config.SCOPE_TYPES),
        "threshold": thresholds["xgboost"],
        "best_iteration": best_it,
        "false_alarm_cost": false_alarm_cost,
        "split": split_info,
        "metrics_test": metrics,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    if report_dir is not None:
        try:
            from .plots import save_all
            sample = X_te.sample(min(5000, len(X_te)), random_state=config.RANDOM_STATE)
            save_all(Path(report_dir), y_te, p_test, tables["xgboost"], thresholds["xgboost"],
                     xgb, sample, best_it)
        except ImportError:
            print("matplotlib not installed - skipping charts")
    return metadata


def print_report(meta: dict) -> None:
    print(f"\nData: {meta['data_source']}   splits (steps): {meta['split']}")
    print(f"Costs: false alarm = {meta['false_alarm_cost']:,.0f}; missed fraud = transaction amount\n")
    head = f"{'model':<22}{'PR-AUC':>8}{'recall':>8}{'prec.':>8}{'FP':>7}{'missed':>8}{'loss cut':>10}"
    print(head + "\n" + "-" * len(head))
    for name, m in meta["metrics_test"].items():
        print(f"{name:<22}{m['pr_auc']:>8.3f}{m['recall']:>8.3f}{m['precision']:>8.3f}"
              f"{m['false_positives']:>7}{m['missed_frauds']:>8}{m['loss_reduction_pct']:>9.1f}%")
    x = meta["metrics_test"]["xgboost"]
    print(f"\nTest set: {x['n_rows']:,} rows, {x['n_fraud']} frauds. "
          f"'loss cut' = reduction vs approving everything. Threshold (xgboost) = {meta['threshold']:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="PaySim CSV. Default: data/paysim.csv, else synthetic data.")
    ap.add_argument("--out", default=str(config.MODEL_DIR))
    ap.add_argument("--reports", default=str(config.REPORT_DIR))
    ap.add_argument("--fa-cost", type=float, default=config.FALSE_ALARM_COST)
    args = ap.parse_args()

    if args.data:
        path = Path(args.data)
    elif config.REAL_DATA_PATH.exists():
        path = config.REAL_DATA_PATH
    else:
        path = config.SYNTHETIC_DATA_PATH
        if not path.exists():
            from .generate_data import generate
            print("No PaySim CSV found - generating synthetic data (see README).")
            generate().to_csv(path, index=False)
    print(f"Loading {path} ...")
    df = pd.read_csv(path, usecols=USE_COLS)
    label = "PaySim (real)" if path.name != config.SYNTHETIC_DATA_PATH.name else "SYNTHETIC stand-in"
    meta = train_pipeline(df, Path(args.out), Path(args.reports), args.fa_cost, data_source=f"{label}: {path.name}")
    print_report(meta)
    print(f"\nSaved model + metadata to {args.out}, charts to {args.reports}")


if __name__ == "__main__":
    main()
