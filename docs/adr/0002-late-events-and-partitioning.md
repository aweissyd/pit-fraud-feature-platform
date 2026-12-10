# ADR 0002 — Late events and Kafka partitioning are part of the feature definition

**Status:** accepted

## Late-event policy lives in the spec

Streaming systems often drop events that are "too late" (a watermark). That is a legitimate
choice: a 30-hour-late POS upload may be worth less than bounded state. But it **changes the
feature**. If the online consumer drops events more than 6 hours late and the training SQL does
not, the two diverge. In our benchmark that is up to 40% of rows for `card_amount_avg_30d`.

So `max_lateness_s` is a property of the feature set, read by both compilers. Changing it is a
feature-version change (`fraud_v2`), not an operational tweak.

## Partitioning

The contract orders events by arrival sequence. Kafka orders only within a partition, so:

* the demo uses a single partition, where offset == global arrival order, and asserts equality
  with the offline SQL;
* in production each entity's features come from a stream keyed by that entity:
  card features from `card.transactions` keyed by `card_id`, and merchant features from a
  repartitioned topic keyed by `merchant_id`. A per-entity window depends only on per-entity
  order, which a keyed partition preserves. The offline compiler then uses the per-entity
  offset as the arrival sequence.

## Labels

Label features read a chargeback log ordered by `known_ts`. The API's `POST /chargebacks`
appends to it, and a decision at time D sees only chargebacks with `known_ts <= D`.
