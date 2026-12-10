"""The leakage experiment behind the README. Writes reports/bench.json.

Train on days [0, 60), test on [60, 90). Two training sets from the same spec: ``naive``
(event-time windows only) and ``pit`` (the online contract). Each model is scored twice on
the test period:

* **offline** - on its own offline features: the number a data scientist reports;
* **online**  - on the features the online aggregator actually served: what production gets.

The gap between the two is leakage. Also reported: per-feature train/serve skew, an online
late-event policy with matching and mismatched offline definitions, and online decision latency.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .offline import build
from .online import OnlineFeatures
from .simulate import DAY, T0, SimConfig, simulate
from .spec import FeatureSet, load

CUTOFF = T0 + 60 * DAY
ALERT_RATE = 0.005  # analysts can review 0.5% of transactions


def model_matrix(tx: pd.DataFrame, feats: pd.DataFrame, fs: FeatureSet) -> pd.DataFrame:
    x = tx[["txn_id", "amount", "mcc", "merchant_offline"]].merge(feats, on="txn_id")
    x["mcc"] = x["mcc"].astype("category").cat.codes
    x["merchant_offline"] = x["merchant_offline"].astype(int)
    x["amount_vs_30d_avg"] = x["amount"] / x["card_amount_avg_30d"].replace(0, np.nan)
    return x.drop(columns=["txn_id"])


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    k = max(1, int(ALERT_RATE * len(p)))
    top = np.argsort(-p)[:k]
    return {"roc_auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4),
            f"recall_at_{ALERT_RATE:.1%}_alerts": round(float(y[top].sum() / max(y.sum(), 1)), 4),
            f"precision_at_{ALERT_RATE:.1%}_alerts": round(float(y[top].mean()), 4)}


def skew(served: pd.DataFrame, offline: pd.DataFrame, names: list[str]) -> dict[str, Any]:
    out = {}
    for n in names:
        a, b = served[n].to_numpy(dtype=float), offline[n].to_numpy(dtype=float)
        diff = ~np.isclose(a, b, equal_nan=True, rtol=1e-9, atol=1e-6)
        rel = np.abs(a - b) / np.maximum(np.abs(a), 1.0)
        out[n] = {"rows_differ": round(float(diff.mean()), 5), "mean_rel_diff_when_differ": round(float(np.nanmean(rel[diff])), 4) if diff.any() else 0.0}
    return out


def run(cfg: SimConfig | None = None, spec_path: str = "features/fraud_v1.yml", out: str | None = "reports/bench.json",
        lateness_policy_s: int = 6 * 3600) -> dict[str, Any]:
    t_all = time.perf_counter()
    fs = load(spec_path)
    tx, cb = simulate(cfg or SimConfig())
    report: dict[str, Any] = {"dataset": {
        "transactions": len(tx), "fraud": int(tx["is_fraud"].sum()), "fraud_rate": round(float(tx["is_fraud"].mean()), 5),
        "chargebacks": len(cb), "late_arrivals_gt_1h": round(float(((tx["arrival_ts"] - tx["event_ts"]) > 3600).mean()), 4),
        "patterns": tx[tx.is_fraud == 1]["pattern"].value_counts().to_dict()}}

    t = time.perf_counter()
    online = OnlineFeatures(fs, cb)
    served = online.replay(tx)
    lat = np.array(online.latency_us)
    report["online"] = {"decisions": len(served), "seconds": round(time.perf_counter() - t, 1),
                        "decisions_per_s": round(len(served) / (time.perf_counter() - t)),
                        "latency_us_p50": round(float(np.percentile(lat, 50)), 1),
                        "latency_us_p99": round(float(np.percentile(lat, 99)), 1)}
    t = time.perf_counter()
    pit = build(tx, cb, fs, "pit")
    t_pit = time.perf_counter() - t
    naive = build(tx, cb, fs, "naive")
    report["offline_build_seconds"] = {"pit": round(t_pit, 1), "naive": round(time.perf_counter() - t - t_pit, 1)}

    report["skew_vs_served"] = {"pit": skew(served, pit, fs.names), "naive": skew(served, naive, fs.names)}
    report["pit_equals_served_all_features"] = all(v["rows_differ"] == 0 for v in report["skew_vs_served"]["pit"].values())

    train = tx["event_ts"] < CUTOFF
    test = ~train
    y_tr, y_te = tx.loc[train, "is_fraud"].to_numpy(), tx.loc[test, "is_fraud"].to_numpy()
    X_served = model_matrix(tx, served, fs)
    results = {}
    for name, feats in (("naive", naive), ("pit", pit)):
        X = model_matrix(tx, feats, fs)
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=0)
        model.fit(X[train.to_numpy()], y_tr)
        results[f"trained_on_{name}"] = {
            "offline_eval": _metrics(y_te, model.predict_proba(X[test.to_numpy()])[:, 1]),
            "online_eval": _metrics(y_te, model.predict_proba(X_served[test.to_numpy()])[:, 1]),
        }
    for r in results.values():
        r["offline_minus_online_roc_auc"] = round(r["offline_eval"]["roc_auc"] - r["online_eval"]["roc_auc"], 4)
        r["offline_minus_online_pr_auc"] = round(r["offline_eval"]["pr_auc"] - r["online_eval"]["pr_auc"], 4)
    report["models"] = results

    # late-event policy: online drops events more than N hours late; offline must apply the same rule
    fs_l = replace(fs, max_lateness_s=lateness_policy_s)
    served_l = OnlineFeatures(fs_l, cb).replay(tx)
    report["late_event_policy"] = {
        "max_lateness_s": lateness_policy_s,
        "pit_with_same_policy_equals_served": all(v["rows_differ"] == 0 for v in skew(served_l, build(tx, cb, fs_l, "pit"), fs.names).values()),
        "skew_if_offline_forgets_policy": {k: v["rows_differ"] for k, v in skew(served_l, pit, fs.names).items() if v["rows_differ"] > 0},
    }
    report["bench_seconds"] = round(time.perf_counter() - t_all, 1)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(report, indent=2))
    return report
