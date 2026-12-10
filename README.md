# pit-fraud-feature-platform

Point-in-time-correct fraud features. One YAML feature spec is compiled to an **online
aggregator** (the authorisation path, fed by Kafka) and to **offline DuckDB SQL** (training
sets), and the two are proven equal. The leakage this prevents is measured, not assumed.

Card fraud models are trained on features computed offline and scored on features computed
online. Offline pipelines usually window on event time, but at decision time the system could
only use what had **arrived**. Offline POS terminals batch-upload hours late, and chargebacks
are filed 10–60 days after the fraud. The offline model therefore learns from information
production never has, and its evaluation reports a model that does not exist.

## Results

90 days, 4,000 cards, **432,682 transactions**, 1,007 fraudulent (0.23%; account takeover,
card testing → cash-out, compromised merchants), 7.3% arriving more than an hour late, and 906
chargebacks with 10–60-day delays. Train on days 0–60, test on 60–90. Full output:
[`reports/bench.json`](reports/bench.json).

| | ROC-AUC as reported offline | ROC-AUC on the features actually served | Gap |
|---|---|---|---|
| Trained on **naive** features (event-time windows) | **0.988** | 0.714 | **+0.274 overstated** |
| Trained on **point-in-time** features | 0.708 | 0.708 | **0.000** |

| At a 0.5% review budget | Precision as reported | Precision in production |
|---|---|---|
| naive | 29.0% | 18.0% |
| point-in-time | 18.2% | 18.2% |

The naive pipeline claims a near-perfect model. In production it is *no better* than the
point-in-time one (PR-AUC 0.340 vs 0.347), and it would have mis-sized the fraud review team by
60%. The damage is a false number driving real decisions.

**Equality guarantees:**

| Check | Result |
|---|---|
| Offline PIT SQL == online served features, all 11 features × 432,682 transactions | ✅ identical |
| Same, on 120 randomly generated streams (arbitrary lateness, 3 late-event policies) | ✅ identical |
| Through Kafka (Redpanda, 54,092 messages), served features == offline SQL | ✅ identical |
| Naive offline features that differ from what was served | up to 4.4% of rows per feature |
| Online policy drops events > 6 h late but offline SQL forgets the policy | up to **40%** of rows skewed (`card_amount_avg_30d`) |

**Serving:** in-process online features at **23,000 decisions/s**, p50 36 µs / p99 116 µs per
decision. Through Kafka the consumer served **16,700 msg/s** (p99 54 µs feature latency).

## How it works

```
features/fraud_v1.yml ──► online.OnlineFeatures      per-entity state, decide THEN fold in
                    └──► offline.build(mode="pit")   DuckDB range joins:
                                                      e.event_ts in window AND e arrived before d
                                                      chargebacks: known_ts <= decision time
                    └──► offline.build(mode="naive") kept on purpose, to measure the damage
```

* **The contract** ([ADR 0001](docs/adr/0001-one-spec-two-compilers.md)): an event counts for
  decision *d* iff it is in the window by event time **and arrived before d**. "Arrived before"
  is the arrival *sequence* (a Kafka offset), not a timestamp, so ties cannot be broken
  differently by the two compilers.
* **Late-event policy is part of the feature** ([ADR 0002](docs/adr/0002-late-events-and-partitioning.md)):
  `max_lateness_s` lives in the spec and both compilers read it. Changing it is a new feature
  version.
* **Partitioning:** offsets are ordered per partition. The demo uses one partition. In production
  each entity's features come from a stream keyed by that entity.

## Run it

```bash
uv sync --all-extras        # Python 3.12, uv.lock pinned
uv run poe lint
uv run poe test             # property-based equality on random streams + API (~15 s)
uv run poe test-all         # + equality at scale and proof the naive compiler leaks
uv run poe bench            # -> reports/bench.json (~2 min)
uv run pitfeat sql --mode pit      # print the SQL the spec compiles to
uv run pitfeat train && uv run poe serve
docker compose up -d redpanda && uv run pitfeat stream-demo
```

```bash
curl -X POST localhost:8300/transactions -H 'content-type: application/json' \
  -d '{"card_id": 7, "merchant_id": 3, "device_id": 7, "amount": 912.0, "event_ts": 1767225600, "mcc": "electronics"}'
# -> point-in-time features, fraud score, review/approve decision
```

## Layout

```
features/fraud_v1.yml     the single feature definition
src/pitfeat/spec.py       spec loader / validation (simple predicates only: no eval)
src/pitfeat/online.py     online compiler (incremental per-entity state)
src/pitfeat/offline.py    offline compiler (DuckDB SQL), pit and naive modes
src/pitfeat/simulate.py   transactions, fraud patterns, late arrival, delayed chargebacks
src/pitfeat/experiment.py leakage experiment
src/pitfeat/streaming.py  Kafka producer/consumer path
src/pitfeat/api.py        scoring service
```

## Limits

* Synthetic data. Fraud patterns are behavioural and simplified.
* The model is a gradient-boosted tree with default-ish settings. The point is the gap between
  offline and online evaluation, not peak AUC.
* Training labels use final outcomes for both models. Label *maturity* (fraud not yet charged
  back at training time) is a separate leakage this repo does not yet measure.
