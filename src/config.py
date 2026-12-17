"""Central settings. Change costs and split sizes here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

REAL_DATA_PATH = DATA_DIR / "paysim.csv"              # put the Kaggle PaySim CSV here
SYNTHETIC_DATA_PATH = DATA_DIR / "synthetic_paysim.csv"  # generated fallback

# Fraud only occurs in these two transaction types in PaySim.
SCOPE_TYPES = ("TRANSFER", "CASH_OUT")
ALL_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")

# Time-based split on the `step` column (1 step = 1 hour).
TRAIN_FRAC = 0.60   # earliest 60% of the timeline
VAL_FRAC = 0.20     # next 20% -> used to pick the threshold
                    # the last 20% is the untouched test set

# Cost model (currency units). Missed fraud costs the transaction amount.
# A false alarm costs a flat amount for manual review + customer friction.
FALSE_ALARM_COST = 5000.0

RANDOM_STATE = 42
