"""Per-transaction explanations using XGBoost's built-in TreeSHAP (pred_contribs)."""
import numpy as np
import pandas as pd
import xgboost as xgb

REASON_TEXT = {
    "errorBalanceOrig": "Sender's balance change does not match the amount sent",
    "errorBalanceDest": "Receiver's balance did not rise by the amount received",
    "drainsAccount": "Transaction empties the sender's account",
    "destUntouched": "Receiver balance is zero before and after (possible mule account)",
    "amount": "Transaction amount",
    "log_amount": "Transaction amount",
    "oldbalanceOrg": "Sender's balance before the transaction",
    "newbalanceOrig": "Sender's balance after the transaction",
    "oldbalanceDest": "Receiver's balance before the transaction",
    "newbalanceDest": "Receiver's balance after the transaction",
    "hourOfDay": "Time of day",
    "isTransfer": "Transaction type (transfer vs cash-out)",
}


def contributions(model, X: pd.DataFrame, best_iteration: int | None = None) -> np.ndarray:
    """SHAP values in log-odds space. Shape (n_rows, n_features + 1); last column is the bias."""
    rng = (0, best_iteration + 1) if best_iteration is not None else (0, 0)
    return model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True, iteration_range=rng)


def top_reasons(model, X_row: pd.DataFrame, k: int = 3, best_iteration: int | None = None) -> list[dict]:
    """The k features that moved this prediction the most, with plain-English text."""
    contrib = contributions(model, X_row, best_iteration)[0][:-1]
    values = X_row.iloc[0]
    out = []
    for i in np.argsort(-np.abs(contrib))[:k]:
        name = X_row.columns[i]
        out.append({
            "feature": name,
            "value": float(values.iloc[i]),
            "impact": round(float(contrib[i]), 3),
            "direction": "raises_risk" if contrib[i] > 0 else "lowers_risk",
            "explanation": REASON_TEXT.get(name, name),
        })
    return out
