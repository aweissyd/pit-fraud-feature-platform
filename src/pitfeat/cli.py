"""pitfeat CLI: bench | train | sql | serve | stream-demo."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path


def _train(a) -> None:
    """Fit the production model on PIT features and save it with its alert threshold."""
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingClassifier

    from .experiment import ALERT_RATE, model_matrix
    from .offline import build
    from .simulate import SimConfig, simulate
    from .spec import load

    fs = load(a.spec)
    tx, cb = simulate(SimConfig(n_cards=a.cards))
    X = model_matrix(tx, build(tx, cb, fs, "pit"), fs)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, class_weight="balanced", random_state=0)
    model.fit(X, tx["is_fraud"])
    p = model.predict_proba(X)[:, 1]
    threshold = float(np.quantile(p, 1 - ALERT_RATE))
    codes = dict(enumerate(tx["mcc"].astype("category").cat.categories))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(pickle.dumps({"model": model, "columns": list(X.columns), "threshold": threshold,
                                          "mcc_codes": {v: k for k, v in codes.items()}, "feature_set": fs.name}))
    print(f"trained on {len(X)} transactions -> {a.out} (review threshold {threshold:.4f} = top {ALERT_RATE:.1%})")


def _sql(a) -> None:
    from .offline import entity_sql, label_sql
    from .spec import load

    fs = load(a.spec)
    groups: dict[str, list] = {}
    for f in fs.features:
        if f.agg == "label_count":
            print(f"-- {f.name}\n{label_sql(f, a.mode)};\n")
        else:
            groups.setdefault(f.entity, []).append(f)
    for entity, feats in groups.items():
        print(f"-- entity {entity}\n{entity_sql(entity, feats, a.mode, fs.max_lateness_s)};\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pitfeat")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="leakage experiment -> reports/bench.json")
    b.add_argument("--cards", type=int, default=4000)
    b.add_argument("--out", default="reports/bench.json")
    t = sub.add_parser("train", help="fit the PIT model used by the API")
    t.add_argument("--spec", default="features/fraud_v1.yml")
    t.add_argument("--cards", type=int, default=2000)
    t.add_argument("--out", default="models/fraud_v1.pkl")
    s = sub.add_parser("sql", help="print the offline SQL a spec compiles to")
    s.add_argument("--spec", default="features/fraud_v1.yml")
    s.add_argument("--mode", default="pit", choices=["pit", "naive"])
    v = sub.add_parser("serve")
    v.add_argument("--port", type=int, default=8300)
    d = sub.add_parser("stream-demo", help="Kafka: produce the stream, serve features from a consumer")
    d.add_argument("--bootstrap", default="localhost:19093")
    d.add_argument("--cards", type=int, default=1500)
    d.add_argument("--out", default="reports/stream.json")
    a = p.parse_args(argv)
    if a.cmd == "bench":
        from .experiment import run
        from .simulate import SimConfig

        r = run(SimConfig(n_cards=a.cards), out=a.out)
        print(json.dumps({k: r[k] for k in ("dataset", "online", "models", "pit_equals_served_all_features")}, indent=2))
    elif a.cmd == "train":
        _train(a)
    elif a.cmd == "sql":
        _sql(a)
    elif a.cmd == "serve":
        import uvicorn

        uvicorn.run("pitfeat.api:app", host="0.0.0.0", port=a.port)
    elif a.cmd == "stream-demo":
        from .streaming import demo

        print(json.dumps(demo(a.bootstrap, a.cards, a.out), indent=2))


if __name__ == "__main__":
    main()
