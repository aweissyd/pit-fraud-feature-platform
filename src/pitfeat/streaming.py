"""Kafka path: transactions on a topic, a consumer serving point-in-time features.

The PIT contract orders events by *arrival sequence*. On Kafka that is the offset, and offsets
are only ordered within a partition. The demo uses one partition, so the consumer's view equals
the global arrival order, and it asserts the served features equal the offline SQL. In
production each entity's features are computed from a stream partitioned by that entity (card
features from a card-keyed topic, merchant features from a merchant-keyed one), which keeps
per-entity order, the only order a per-entity window depends on. See ADR 0002.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .offline import build
from .online import OnlineFeatures
from .simulate import SimConfig, simulate
from .spec import load

TOPIC = "card.transactions"
COLS = ["txn_id", "card_id", "merchant_id", "device_id", "event_ts", "arrival_ts", "amount"]


def demo(bootstrap: str, n_cards: int = 1500, out: str | None = None, spec: str = "features/fraud_v1.yml") -> dict:
    from confluent_kafka import Consumer, Producer
    from confluent_kafka.admin import AdminClient, NewTopic

    fs = load(spec)
    tx, cb = simulate(SimConfig(n_cards=n_cards, days=30))
    admin = AdminClient({"bootstrap.servers": bootstrap})
    admin.delete_topics([TOPIC], operation_timeout=10)
    time.sleep(2)
    admin.create_topics([NewTopic(TOPIC, num_partitions=1, replication_factor=1)])[TOPIC].result(15)

    prod = Producer({"bootstrap.servers": bootstrap, "enable.idempotence": True, "linger.ms": 5})
    t0 = time.perf_counter()
    for rec in tx.sort_values("txn_id")[COLS].to_dict("records"):
        rec["_produced"] = time.time()
        prod.produce(TOPIC, key=str(rec["card_id"]), value=json.dumps({k: (int(v) if isinstance(v, np.integer) else v) for k, v in rec.items()}))
        prod.poll(0)
    prod.flush(30)
    produce_s = time.perf_counter() - t0

    online = OnlineFeatures(fs, cb)
    cons = Consumer({"bootstrap.servers": bootstrap, "group.id": f"pitfeat-{time.time_ns()}",
                     "auto.offset.reset": "earliest", "enable.auto.commit": False})
    cons.subscribe([TOPIC])
    served, e2e = [], []
    t1 = time.perf_counter()
    idle = time.time()
    while len(served) < len(tx) and time.time() - idle < 20:
        msgs = cons.consume(num_messages=1000, timeout=1.0)
        for m in msgs:
            if m.error():
                continue
            d = json.loads(m.value())
            served.append({"txn_id": d["txn_id"], **online.decide(d)})
            e2e.append(time.time() - d["_produced"])
        if msgs:
            idle = time.time()
    consume_s = time.perf_counter() - t1
    cons.close()
    served_df = pd.DataFrame(served).sort_values("txn_id").reset_index(drop=True)
    offline = build(tx, cb, fs, "pit")
    equal = all(np.isclose(served_df[n].to_numpy(float), offline[n].to_numpy(float), equal_nan=True, atol=1e-6).all()
                for n in fs.names) and len(served_df) == len(offline)
    lat = np.array(online.latency_us)
    res = {"messages": len(tx), "consumed": len(served_df), "partitions": 1,
           "produce_msgs_per_s": round(len(tx) / produce_s), "consume_and_serve_msgs_per_s": round(len(served_df) / consume_s),
           "feature_latency_us_p50": round(float(np.percentile(lat, 50)), 1),
           "feature_latency_us_p99": round(float(np.percentile(lat, 99)), 1),
           "backlog_drain_seconds": round(consume_s, 1),
           "served_equals_offline_pit": bool(equal)}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=2))
    return res
