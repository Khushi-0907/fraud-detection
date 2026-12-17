"""Generate a PaySim-style synthetic dataset.

Only a stand-in so the project runs without Kaggle access. It copies the PaySim
schema and its main fraud pattern (transfer then cash-out that drains the
account). Replace it with the real PaySim CSV for results you can quote.
"""
import argparse

import numpy as np
import pandas as pd

from .config import SYNTHETIC_DATA_PATH


def generate(n_rows: int = 500_000, fraud_rate: float = 0.0015,
             seed: int = 42, n_steps: int = 743,
             legit_drain_rate: float = 0.002, legit_untouched_rate: float = 0.04) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_rows

    types = rng.choice(["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"], size=n,
                       p=[0.35, 0.34, 0.22, 0.0835, 0.0065])
    step = np.sort(rng.integers(1, n_steps + 1, size=n))
    in_scope = np.isin(types, ["TRANSFER", "CASH_OUT"])

    # Fraud only in TRANSFER / CASH_OUT, a bit more likely at night.
    weights = np.where(in_scope, np.where(step % 24 < 6, 3.0, 1.0), 0.0)
    fraud_idx = rng.choice(n, size=int(n * fraud_rate), replace=False, p=weights / weights.sum())
    is_fraud = np.zeros(n, dtype=bool)
    is_fraud[fraud_idx] = True

    # Amounts: fraud tends to be larger.
    amount = np.exp(rng.normal(10.8, 1.4, n)) * np.where(types == "TRANSFER", 2.5, 1.0)
    amount[is_fraud] = np.exp(rng.normal(12.2, 1.2, is_fraud.sum()))

    # Sender balances.
    debit = np.isin(types, ["CASH_OUT", "TRANSFER", "PAYMENT", "DEBIT"])
    old_org = np.where(debit, amount * (1 + rng.exponential(2.0, n)), np.exp(rng.normal(11.0, 1.8, n)))
    legit_drain = in_scope & ~is_fraud & (rng.random(n) < legit_drain_rate)  # honest users emptying an account
    old_org[legit_drain] = amount[legit_drain]
    fraud_drain = is_fraud & (rng.random(n) < 0.80)                   # fraudsters mostly empty it
    old_org[fraud_drain] = amount[fraud_drain]
    partial = is_fraud & ~fraud_drain
    old_org[partial] = amount[partial] / rng.uniform(0.5, 0.95, partial.sum())
    new_org = np.where(debit, np.maximum(old_org - amount, 0.0), old_org + amount)

    # Receiver balances. Fraud often lands on an untouched "mule" account (0 -> 0).
    old_dest = np.exp(rng.normal(11.5, 1.8, n))
    untouched = np.where(is_fraud, rng.random(n) < 0.75, rng.random(n) < legit_untouched_rate)
    old_dest[untouched] = 0.0
    new_dest = np.where(untouched, 0.0, old_dest + amount)

    prefix = np.where(np.isin(types, ["PAYMENT"]), "M", "C")
    df = pd.DataFrame({
        "step": step,
        "type": types,
        "amount": amount.round(2),
        "nameOrig": np.char.add("C", rng.integers(10**8, 10**9, n).astype(str)),
        "oldbalanceOrg": old_org.round(2),
        "newbalanceOrig": new_org.round(2),
        "nameDest": np.char.add(prefix, rng.integers(10**8, 10**9, n).astype(str)),
        "oldbalanceDest": old_dest.round(2),
        "newbalanceDest": new_dest.round(2),
        "isFraud": is_fraud.astype(int),
        "isFlaggedFraud": 0,
    })
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=500_000)
    ap.add_argument("--out", default=str(SYNTHETIC_DATA_PATH))
    args = ap.parse_args()
    data = generate(args.rows)
    data.to_csv(args.out, index=False)
    print(f"Wrote {len(data):,} rows to {args.out} ({data.isFraud.mean():.3%} fraud)")
