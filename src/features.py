"""Feature engineering shared by training AND the API (avoids train/serve skew)."""
import numpy as np
import pandas as pd

from .config import SCOPE_TYPES

RAW_COLUMNS = ["step", "type", "amount", "oldbalanceOrg", "newbalanceOrig",
               "oldbalanceDest", "newbalanceDest"]

FEATURE_COLUMNS = [
    "amount", "log_amount",
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "errorBalanceOrig", "errorBalanceDest",
    "drainsAccount", "destUntouched",
    "hourOfDay", "isTransfer",
]


def in_scope(df: pd.DataFrame) -> pd.Series:
    """Only TRANSFER and CASH_OUT are scored; other types never contain fraud."""
    return df["type"].isin(SCOPE_TYPES)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    amt = df["amount"].astype(float)
    old_o = df["oldbalanceOrg"].astype(float)
    new_o = df["newbalanceOrig"].astype(float)
    old_d = df["oldbalanceDest"].astype(float)
    new_d = df["newbalanceDest"].astype(float)

    out = pd.DataFrame(index=df.index)
    out["amount"] = amt
    out["log_amount"] = np.log1p(amt)
    out["oldbalanceOrg"] = old_o
    out["newbalanceOrig"] = new_o
    out["oldbalanceDest"] = old_d
    out["newbalanceDest"] = new_d
    # 0 when the books balance. Non-zero means money moved in an unexpected way.
    out["errorBalanceOrig"] = new_o + amt - old_o
    out["errorBalanceDest"] = old_d + amt - new_d
    out["drainsAccount"] = ((old_o > 0) & (new_o == 0)).astype(int)
    out["destUntouched"] = ((old_d == 0) & (new_d == 0) & (amt > 0)).astype(int)
    out["hourOfDay"] = df["step"].astype(int) % 24
    out["isTransfer"] = (df["type"] == "TRANSFER").astype(int)
    return out[FEATURE_COLUMNS]
