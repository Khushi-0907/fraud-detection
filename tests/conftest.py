import json
import pytest

from src.generate_data import generate
from src.train import train_pipeline


@pytest.fixture(scope="session")
def trained_dir(tmp_path_factory):
    """Train a small model once on synthetic data so tests don't depend on models/."""
    out = tmp_path_factory.mktemp("model")
    df = generate(n_rows=120_000, fraud_rate=0.004, seed=7)
    train_pipeline(df, out, report_dir=None, n_estimators=60, data_source="test")
    return out


@pytest.fixture(scope="session")
def metadata(trained_dir):
    return json.loads((trained_dir / "metadata.json").read_text())
