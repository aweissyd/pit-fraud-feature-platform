"""Card transactions with fraud, late arrival and delayed labels.

Three clocks per row, which is the whole point:

* ``event_ts``   - when the card was used;
* ``arrival_ts`` - when the platform received the event. Offline POS terminals batch-upload
                   hours later, mobile wallets retry, and a decision on a transaction happens
                   at *its* arrival;
* ``known_ts``   - for labels: when a chargeback is filed, 10-60 days after the fraud.

Fraud patterns are behavioural, so windowed features carry real signal: account-takeover
bursts (many fast transactions, new device), card testing (tiny amounts across many merchants
just before a large one), and merchants that are compromised for a period.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DAY, HOUR, MIN = 86400, 3600, 60
T0 = 1767225600  # 2026-01-01


@dataclass
class SimConfig:
    n_cards: int = 4000
    n_merchants: int = 600
    days: int = 90
    txn_per_card_day: float = 1.2
    ato_rate: float = 0.010          # cards that suffer an account takeover
    testing_rate: float = 0.006      # cards that are "tested" then drained
    compromised_merchants: int = 12
    offline_pos_share: float = 0.08  # merchants whose terminals batch-upload
    seed: int = 17


def simulate(cfg: SimConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (transactions, chargebacks)."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    m_mcc = rng.choice(["grocery", "fuel", "restaurant", "online", "electronics", "travel", "gift_cards"],
                       size=cfg.n_merchants, p=[0.25, 0.15, 0.2, 0.2, 0.08, 0.07, 0.05])
    m_offline = rng.random(cfg.n_merchants) < cfg.offline_pos_share
    m_risky = np.isin(m_mcc, ["electronics", "gift_cards", "online"])
    home_merchants = [rng.choice(cfg.n_merchants, size=8, replace=False) for _ in range(cfg.n_cards)]
    card_spend = rng.lognormal(3.4, 0.6, cfg.n_cards)
    rows = []

    def add(card, merchant, ts, amount, device, fraud, kind):
        rows.append((card, int(merchant), int(ts), round(float(amount), 2), int(device), fraud, kind))

    span = cfg.days * DAY
    for c in range(cfg.n_cards):
        n = rng.poisson(cfg.txn_per_card_day * cfg.days)
        ts = np.sort(rng.integers(T0, T0 + span, n))
        merch = rng.choice(home_merchants[c], size=n)
        amt = rng.lognormal(np.log(card_spend[c]), 0.5, n)
        for t, m, a in zip(ts, merch, amt, strict=True):
            add(c, m, t, a, c, 0, "normal")  # device id = card id for the owner's usual device

    ato = rng.choice(cfg.n_cards, int(cfg.ato_rate * cfg.n_cards), replace=False)
    for c in ato:
        start = T0 + rng.integers(10 * DAY, span - 3 * DAY)
        dev = 10_000_000 + int(c)
        t = start
        for _ in range(rng.integers(4, 12)):
            t += rng.integers(2 * MIN, 25 * MIN)
            m = rng.choice(np.flatnonzero(m_risky))
            add(c, m, t, rng.lognormal(np.log(card_spend[c]) + 1.4, 0.4), dev, 1, "ato")

    testers = rng.choice(np.setdiff1d(np.arange(cfg.n_cards), ato), int(cfg.testing_rate * cfg.n_cards), replace=False)
    for c in testers:
        t = T0 + rng.integers(10 * DAY, span - 3 * DAY)
        dev = 20_000_000 + int(c)
        for _ in range(rng.integers(5, 15)):
            t += rng.integers(20, 6 * MIN)
            add(c, rng.integers(cfg.n_merchants), t, rng.uniform(0.5, 3.0), dev, 1, "card_testing")
        t += rng.integers(30 * MIN, 6 * HOUR)
        add(c, rng.choice(np.flatnonzero(m_mcc == "electronics")), t, rng.uniform(600, 2500), dev, 1, "cash_out")

    # compromised merchants: for a period, a share of their transactions is fraudulent
    comp = rng.choice(cfg.n_merchants, cfg.compromised_merchants, replace=False)
    tx = pd.DataFrame(rows, columns=["card_id", "merchant_id", "event_ts", "amount", "device_id", "is_fraud", "pattern"])
    for m in comp:
        lo, hi = min(15 * DAY, span // 3), span - min(20 * DAY, span // 3)  # scale with short spans
        a = T0 + rng.integers(lo, hi)
        b = a + rng.integers(min(7 * DAY, span // 6), min(20 * DAY, span // 3))
        mask = (tx["merchant_id"] == m) & (tx["event_ts"].between(a, b)) & (rng.random(len(tx)) < 0.35)
        tx.loc[mask, ["is_fraud", "pattern"]] = [1, "merchant_compromise"]

    # arrival: online authorisations arrive within seconds; offline terminals batch-upload hours later
    lag = rng.exponential(2.0, len(tx))
    offline = m_offline[tx["merchant_id"].to_numpy()]
    lag = np.where(offline, rng.uniform(2 * HOUR, 30 * HOUR, len(tx)), lag)
    retry = rng.random(len(tx)) < 0.01  # mobile wallet retries
    lag = np.where(retry, lag + rng.uniform(5 * MIN, 3 * HOUR, len(tx)), lag)
    tx["arrival_ts"] = (tx["event_ts"] + lag).astype(np.int64)
    tx["mcc"] = m_mcc[tx["merchant_id"].to_numpy()]
    tx["merchant_offline"] = offline
    tx = tx.sort_values(["arrival_ts", "event_ts"]).reset_index(drop=True)
    tx.insert(0, "txn_id", np.arange(len(tx), dtype=np.int64))

    fraud = tx[tx["is_fraud"] == 1]
    filed = rng.random(len(fraud)) < 0.92  # not every fraud is ever charged back
    cb = pd.DataFrame({"txn_id": fraud["txn_id"].to_numpy()[filed], "card_id": fraud["card_id"].to_numpy()[filed],
                       "merchant_id": fraud["merchant_id"].to_numpy()[filed],
                       "known_ts": (fraud["event_ts"].to_numpy()[filed]
                                    + rng.uniform(10 * DAY, 60 * DAY, filed.sum())).astype(np.int64)})
    return tx, cb.sort_values("known_ts").reset_index(drop=True)
