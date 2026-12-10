"""Offline compiler: the same spec as DuckDB SQL for building training sets.

Two modes, generated from the same feature definitions:

* ``pit``   - the point-in-time contract from features/fraud_v1.yml: only events that arrived
              before the decision, and only labels known at the decision.
* ``naive`` - what most feature pipelines do: window on event time only. It silently includes
              late events the online system could not have seen, and chargebacks filed weeks
              after the decision. Kept on purpose, to measure the damage.

SQL is generated per entity, so one range self-join per entity covers all of its features.
"""

from __future__ import annotations

from collections import defaultdict

import duckdb
import pandas as pd

from .spec import Feature, FeatureSet


def _cond(f: Feature) -> str:
    c = f"e.event_ts >= d.event_ts - {f.window}"
    if f.where:
        col, op, num = f.where.split()
        c += f" AND e.{col} {op} {num}"
    return c


def _select(f: Feature) -> str:
    c = _cond(f)
    if f.agg == "count":
        return f"count(*) FILTER (WHERE {c}) AS {f.name}"
    if f.agg == "sum":
        return f"coalesce(sum(e.{f.column}) FILTER (WHERE {c}), 0) AS {f.name}"
    if f.agg == "avg":
        return f"avg(e.{f.column}) FILTER (WHERE {c}) AS {f.name}"
    if f.agg == "count_distinct":
        return f"count(DISTINCT e.{f.column}) FILTER (WHERE {c}) AS {f.name}"
    if f.agg == "secs_since_last":
        return f"coalesce(d.event_ts - max(e.event_ts) FILTER (WHERE {c}), -1) AS {f.name}"
    raise ValueError(f.agg)


def entity_sql(entity: str, feats: list[Feature], mode: str, max_lateness: int | None) -> str:
    maxw = max(f.window for f in feats)
    on = [f"e.{entity} = d.{entity}", "e.event_ts < d.event_ts", f"e.event_ts >= d.event_ts - {maxw}"]
    if mode == "pit":
        on.append("e.txn_id < d.txn_id")  # arrived before the decision (arrival sequence)
        if max_lateness is not None:
            on.append(f"e.arrival_ts - e.event_ts <= {max_lateness}")
    sel = ",\n    ".join(_select(f) for f in feats)
    return (f"SELECT d.txn_id,\n    {sel}\nFROM tx d LEFT JOIN tx e ON {' AND '.join(on)}\n"
            f"GROUP BY d.txn_id, d.event_ts")


def label_sql(f: Feature, mode: str) -> str:
    if mode == "pit":  # chargebacks the business had received by the decision
        cond = f"c.known_ts <= d.arrival_ts AND c.known_ts > d.arrival_ts - {f.window}"
    else:  # every eventual chargeback on fraud that happened in the window: label leakage
        cond = f"c.fraud_event_ts < d.event_ts AND c.fraud_event_ts >= d.event_ts - {f.window}"
    return (f"SELECT d.txn_id, count(c.txn_id) AS {f.name} FROM tx d LEFT JOIN cb c "
            f"ON c.{f.entity} = d.{f.entity} AND {cond} GROUP BY d.txn_id")


def build(tx: pd.DataFrame, cb: pd.DataFrame, fs: FeatureSet, mode: str = "pit",
          threads: int = 4) -> pd.DataFrame:
    assert mode in ("pit", "naive")
    con = duckdb.connect()
    con.execute(f"SET threads = {threads}")
    con.register("tx", tx)
    cbx = cb.merge(tx[["txn_id", "event_ts"]].rename(columns={"event_ts": "fraud_event_ts"}), on="txn_id")
    con.register("cb", cbx)
    by_entity: dict[str, list[Feature]] = defaultdict(list)
    labels = []
    for f in fs.features:
        (labels if f.agg == "label_count" else by_entity[f.entity]).append(f)
    out = tx[["txn_id"]].copy()
    for entity, feats in by_entity.items():
        out = out.merge(con.execute(entity_sql(entity, feats, mode, fs.max_lateness_s)).df(), on="txn_id", how="left")
    for f in labels:
        out = out.merge(con.execute(label_sql(f, mode)).df(), on="txn_id", how="left")
    con.close()
    for f in fs.features:
        if f.agg in ("count", "count_distinct", "label_count"):
            out[f.name] = out[f.name].astype(float)
    return out[["txn_id", *fs.names]].sort_values("txn_id").reset_index(drop=True)
