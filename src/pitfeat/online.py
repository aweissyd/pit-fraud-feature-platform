"""Online compiler: incremental per-entity state, updated in arrival order.

This is what serves features in the authorisation path. For each arriving transaction it
(1) computes the feature vector from what has arrived so far, then (2) adds the transaction
to its entities' state, so it counts for *later* decisions only. Late events are inserted at
their event-time position (bisect), so a batch-uploaded offline-POS transaction affects every
later decision whose window it falls into, exactly as the offline contract states.
"""

from __future__ import annotations

import bisect
import time
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from .spec import Feature, FeatureSet, predicate


class EntityStore:
    """Events per entity value, kept sorted by event time."""

    def __init__(self) -> None:
        self.ts: dict[Any, list[int]] = defaultdict(list)
        self.rows: dict[Any, list[dict]] = defaultdict(list)

    def add(self, key, event_ts: int, row: dict) -> None:
        i = bisect.bisect_right(self.ts[key], event_ts)
        self.ts[key].insert(i, event_ts)
        self.rows[key].insert(i, row)

    def window(self, key, start: int, end: int) -> list[dict]:
        """Events with start <= event_ts < end."""
        ts = self.ts.get(key)
        if not ts:
            return []
        lo, hi = bisect.bisect_left(ts, start), bisect.bisect_left(ts, end)
        return self.rows[key][lo:hi]


class OnlineFeatures:
    def __init__(self, fs: FeatureSet, chargebacks: pd.DataFrame | None = None):
        self.fs = fs
        self.stores: dict[str, EntityStore] = defaultdict(EntityStore)
        self.preds = {f.name: predicate(f.where) for f in fs.features}
        self.cb_known: dict[Any, np.ndarray] = {}
        if chargebacks is not None and len(chargebacks):
            for m, g in chargebacks.groupby("merchant_id"):
                self.cb_known[m] = np.sort(g["known_ts"].to_numpy())
        self.latency_us: list[float] = []

    def _value(self, f: Feature, d: dict) -> float:
        if f.agg == "label_count":
            known = self.cb_known.get(d[f.entity])
            if known is None:
                return 0.0
            D = d["arrival_ts"]
            return float(np.searchsorted(known, D, side="right") - np.searchsorted(known, D - f.window, side="right"))
        rows = self.stores[f.entity].window(d[f.entity], d["event_ts"] - f.window, d["event_ts"])
        p = self.preds[f.name]
        if p:
            rows = [r for r in rows if p(r)]
        if f.agg == "count":
            return float(len(rows))
        if f.agg == "sum":
            return float(sum(r[f.column] for r in rows))
        if f.agg == "avg":
            return float(sum(r[f.column] for r in rows) / len(rows)) if rows else float("nan")
        if f.agg == "count_distinct":
            return float(len({r[f.column] for r in rows}))
        if f.agg == "secs_since_last":
            return float(d["event_ts"] - rows[-1]["event_ts"]) if rows else -1.0
        raise ValueError(f.agg)

    def decide(self, d: dict) -> dict[str, float]:
        """Feature vector for an arriving transaction, then fold it into state."""
        t0 = time.perf_counter()
        vec = {f.name: self._value(f, d) for f in self.fs.features}
        late = d["arrival_ts"] - d["event_ts"]
        if self.fs.max_lateness_s is None or late <= self.fs.max_lateness_s:
            for entity in {f.entity for f in self.fs.features if f.agg != "label_count"}:
                self.stores[entity].add(d[entity], d["event_ts"], d)
        self.latency_us.append((time.perf_counter() - t0) * 1e6)
        return vec

    def replay(self, tx: pd.DataFrame) -> pd.DataFrame:
        """Serve every transaction in arrival order; returns the features actually served."""
        cols = ["txn_id", "card_id", "merchant_id", "device_id", "event_ts", "arrival_ts", "amount"]
        out = []
        for d in tx.sort_values("txn_id")[cols].to_dict("records"):
            out.append({"txn_id": d["txn_id"], **self.decide(d)})
        return pd.DataFrame(out)
