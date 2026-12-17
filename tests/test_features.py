import pandas as pd
from src.features import FEATURE_COLUMNS, build_features, in_scope


def tx(**kw):
    base = dict(step=26, type="TRANSFER", amount=100.0, oldbalanceOrg=100.0, newbalanceOrig=0.0,
                oldbalanceDest=0.0, newbalanceDest=0.0)
    base.update(kw)
    return pd.DataFrame([base])


def test_columns_and_order():
    assert list(build_features(tx()).columns) == FEATURE_COLUMNS


def test_drained_account_with_untouched_receiver():
    f = build_features(tx()).iloc[0]
    assert f.drainsAccount == 1 and f.destUntouched == 1
    assert f.errorBalanceOrig == 0          # sender side balances
    assert f.errorBalanceDest == 100        # receiver never got the money
    assert f.hourOfDay == 2 and f.isTransfer == 1


def test_normal_transfer_balances():
    f = build_features(tx(oldbalanceOrg=500.0, newbalanceOrig=400.0, oldbalanceDest=50.0, newbalanceDest=150.0)).iloc[0]
    assert f.errorBalanceOrig == 0 and f.errorBalanceDest == 0
    assert f.drainsAccount == 0 and f.destUntouched == 0


def test_scope_filter():
    df = pd.concat([tx(type="PAYMENT"), tx(type="CASH_OUT"), tx(type="TRANSFER")], ignore_index=True)
    assert in_scope(df).tolist() == [False, True, True]
