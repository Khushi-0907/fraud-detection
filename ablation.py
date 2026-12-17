"""Re-train WITHOUT features that are only known after a transaction completes."""
from pathlib import Path

import pandas as pd

import src.train as T
from src import features as F
from src.config import REAL_DATA_PATH, SYNTHETIC_DATA_PATH

POST_TRANSACTION = ["newbalanceOrig", "newbalanceDest", "errorBalanceOrig",
                    "errorBalanceDest", "drainsAccount", "destUntouched"]

original = F.build_features
T.build_features = lambda df: original(df).drop(columns=POST_TRANSACTION)

path = REAL_DATA_PATH if REAL_DATA_PATH.exists() else SYNTHETIC_DATA_PATH
df = pd.read_csv(path, usecols=T.USE_COLS)
meta = T.train_pipeline(df, Path("models_ablation"), None, data_source=f"{path.name}, pre-transaction features only")
T.print_report(meta)