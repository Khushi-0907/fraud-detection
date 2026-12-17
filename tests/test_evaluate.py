import numpy as np
from src.evaluate import best_threshold, cost_table


def test_cost_table_matches_manual_calculation():
    y = [1, 1, 0, 0, 0]
    p = [0.9, 0.4, 0.6, 0.2, 0.1]
    amount = [1000, 500, 10, 10, 10]
    t = cost_table(y, p, amount, false_alarm_cost=100, thresholds=[0.5]).iloc[0]
    # flagged: 0.9 (fraud) and 0.6 (legit). Missed: the 500 fraud. One false alarm.
    assert (t.tp, t.fp, t.fn) == (1, 1, 1)
    assert t.missed_cost == 500 and t.alarm_cost == 100 and t.total_cost == 600


def test_threshold_moves_with_alarm_cost():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.05
    p = np.clip(rng.normal(0.3, 0.15, 5000) + 0.4 * y, 0, 1)
    amount = np.full(5000, 1000.0)
    cheap = best_threshold(cost_table(y, p, amount, 1))
    pricey = best_threshold(cost_table(y, p, amount, 5000))
    assert cheap < pricey     # costly false alarms -> flag less
