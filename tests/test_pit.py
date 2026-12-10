"""The core guarantee: one spec, two compilers, identical features, on any event stream."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from pitfeat.offline import build
from pitfeat.online import OnlineFeatures
from pitfeat.simulate import SimConfig, simulate
from pitfeat.spec import Feature, load

FS = load("features/fraud_v1.yml")


def _assert_equal(a: pd.DataFrame, b: pd.DataFrame, names):
    for n in names:
        np.testing.assert_allclose(a[n].to_numpy(float), b[n].to_numpy(float), rtol=1e-9, atol=1e-6, err_msg=n)


events = st.lists(
    st.tuples(st.integers(0, 3), st.integers(0, 4), st.integers(0, 2), st.integers(0, 200_000),
              st.integers(0, 40_000), st.floats(0.5, 900, allow_nan=False)),
    min_size=1, max_size=60)


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(events, st.sampled_from([None, 600, 7200]))
def test_online_equals_offline_on_arbitrary_streams(rows, lateness):
    """Random cards/merchants/devices, random event times and arbitrary lateness."""
    df = pd.DataFrame(rows, columns=["card_id", "merchant_id", "device_id", "event_ts", "lag", "amount"])
    df["event_ts"] = 1_767_225_600 + df["event_ts"]
    df["arrival_ts"] = df["event_ts"] + df["lag"]
    df = df.sort_values(["arrival_ts", "event_ts"]).reset_index(drop=True)
    df.insert(0, "txn_id", np.arange(len(df)))
    cb = pd.DataFrame({"txn_id": df["txn_id"].iloc[:2], "card_id": df["card_id"].iloc[:2],
                       "merchant_id": df["merchant_id"].iloc[:2], "known_ts": df["arrival_ts"].iloc[:2] + 50})
    fs = replace(FS, max_lateness_s=lateness)
    _assert_equal(OnlineFeatures(fs, cb).replay(df), build(df, cb, fs, "pit", threads=1), fs.names)


@pytest.mark.slow
def test_equal_at_scale_and_naive_really_leaks():
    tx, cb = simulate(SimConfig(n_cards=300, days=40))
    served = OnlineFeatures(FS, cb).replay(tx)
    _assert_equal(served, build(tx, cb, FS, "pit"), FS.names)
    naive = build(tx, cb, FS, "naive")
    differs = ~np.isclose(served["card_txn_count_24h"], naive["card_txn_count_24h"])
    assert differs.mean() > 0.01  # late batch uploads are visible to naive offline features
    leaked = naive["merchant_chargebacks_30d"] > served["merchant_chargebacks_30d"]
    assert leaked.any() and not (naive["merchant_chargebacks_30d"] < served["merchant_chargebacks_30d"]).all()


def test_late_event_counts_only_for_later_decisions():
    t = 1_767_225_600
    df = pd.DataFrame([
        # a: decided first; b happened before a but arrives later (offline POS); c arrives last
        {"txn_id": 0, "card_id": 1, "merchant_id": 1, "device_id": 1, "event_ts": t + 100, "arrival_ts": t + 101, "amount": 10.0},
        {"txn_id": 1, "card_id": 1, "merchant_id": 2, "device_id": 1, "event_ts": t + 50, "arrival_ts": t + 9000, "amount": 20.0},
        {"txn_id": 2, "card_id": 1, "merchant_id": 3, "device_id": 1, "event_ts": t + 200, "arrival_ts": t + 9100, "amount": 30.0},
    ])
    served = OnlineFeatures(FS).replay(df).set_index("txn_id")
    assert served.loc[0, "card_txn_count_1h"] == 0  # b had not arrived when a was decided
    assert served.loc[2, "card_txn_count_1h"] == 2  # by c's decision both a and b are known
    naive = build(df, pd.DataFrame(columns=["txn_id", "card_id", "merchant_id", "known_ts"]), FS, "naive").set_index("txn_id")
    assert naive.loc[0, "card_txn_count_1h"] == 1  # the leak: b counted for a


def test_spec_validation():
    with pytest.raises(ValueError):
        Feature("x", "card_id", "median", 60)
    with pytest.raises(ValueError):
        Feature("x", "card_id", "sum", 60)  # sum needs a column
    with pytest.raises(ValueError):
        Feature("x", "card_id", "count", 60, where="__import__('os')")
    assert len(FS.features) == 11 and len(set(FS.names)) == 11


def test_api_scores_then_folds(tmp_path, monkeypatch):
    import importlib

    from fastapi.testclient import TestClient

    monkeypatch.setenv("PITFEAT_MODEL", str(tmp_path / "none.pkl"))
    import pitfeat.api as api

    importlib.reload(api)
    c = TestClient(api.app)
    base = {"card_id": 7, "merchant_id": 3, "device_id": 7, "amount": 12.5, "event_ts": 1_767_225_600, "arrival_ts": 1_767_225_605}
    first = c.post("/transactions", json=base).json()
    second = c.post("/transactions", json={**base, "event_ts": base["event_ts"] + 60, "arrival_ts": base["arrival_ts"] + 60}).json()
    assert first["features"]["card_txn_count_1h"] == 0 and second["features"]["card_txn_count_1h"] == 1
    assert c.post("/transactions", json={**base, "event_ts": base["arrival_ts"] + 10}).status_code == 422
    assert c.post("/chargebacks", json={"merchant_id": 3, "known_ts": 1_767_225_000}).json()["chargebacks_on_file"] == 1
