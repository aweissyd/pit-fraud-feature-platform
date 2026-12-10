# ADR 0001 — One feature spec, two compilers, proven equal

**Status:** accepted

## Context

Fraud models are trained on features computed offline and scored on features computed online.
When the two disagree, the offline evaluation describes a model that never runs in
production. The usual cause is that offline pipelines window on **event time**, while online
features can only use what has **arrived**. Two kinds of data are visible offline but were
not known at decision time:

* late transactions (offline POS batch uploads, mobile retries) whose event time falls inside a
  window but which arrived after the decision;
* chargebacks, filed 10–60 days after the fraud. A merchant's "recent chargebacks" computed
  from final labels uses the future.

## Decision

* Features are declared once (`features/fraud_v1.yml`): entity, aggregation, window, optional
  filter, and a late-event policy.
* The YAML states the **point-in-time contract** in words, and both compilers implement it:
  * `online.OnlineFeatures` — incremental per-entity state, updated in arrival order: decide
    first, then fold the event in;
  * `offline.build(mode="pit")` — DuckDB range joins with `e.txn_id < d.txn_id` (arrived
    before), plus `known_ts <= D` for label features.
* "Arrived before" uses the **arrival sequence**, not a timestamp, so ties cannot be broken
  differently by the two sides. On Kafka that sequence is the partition offset (ADR 0002).
* The naive compiler is kept, explicitly named, so its damage can be measured rather than
  asserted.

## Verification

* Hypothesis generates arbitrary streams (random entities, event times, lateness, policies).
  Online and offline must agree on every feature of every transaction (120 streams in CI).
* At scale, and through Kafka, served features equal the offline SQL (README).
* CI fails if the PIT-trained model's offline AUC differs from its AUC on served features at all.
