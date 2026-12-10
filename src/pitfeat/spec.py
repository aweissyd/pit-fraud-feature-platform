"""Feature specification: parsed once, compiled twice (online aggregator, offline SQL)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

AGGS = {"count", "sum", "avg", "count_distinct", "secs_since_last", "label_count"}


@dataclass(frozen=True)
class Feature:
    name: str
    entity: str
    agg: str
    window: int
    column: str | None = None
    where: str | None = None

    def __post_init__(self) -> None:
        if self.agg not in AGGS:
            raise ValueError(f"{self.name}: unknown agg {self.agg}")
        if self.agg in ("sum", "avg", "count_distinct") and not self.column:
            raise ValueError(f"{self.name}: {self.agg} needs a column")
        if self.where and not _simple_predicate(self.where):
            raise ValueError(f"{self.name}: only '<column> <op> <number>' predicates are supported")


def _simple_predicate(expr: str) -> bool:
    parts = expr.split()
    if len(parts) != 3 or parts[1] not in ("<", "<=", ">", ">=", "=="):
        return False
    try:
        float(parts[2])
    except ValueError:
        return False
    return parts[0].isidentifier()


@dataclass(frozen=True)
class FeatureSet:
    name: str
    features: tuple[Feature, ...]
    max_lateness_s: int | None = None

    @property
    def names(self) -> list[str]:
        return [f.name for f in self.features]


def load(path: str | Path) -> FeatureSet:
    raw = yaml.safe_load(Path(path).read_text())
    feats = tuple(Feature(**f) for f in raw["features"])
    if len({f.name for f in feats}) != len(feats):
        raise ValueError("duplicate feature names")
    return FeatureSet(raw["name"], feats, (raw.get("late_event_policy") or {}).get("max_lateness_s"))


def predicate(expr: str | None):
    """Compile a simple predicate to a Python callable over an event dict."""
    if not expr:
        return None
    col, op, num = expr.split()
    v = float(num)
    ops = {"<": lambda x: x < v, "<=": lambda x: x <= v, ">": lambda x: x > v, ">=": lambda x: x >= v,
           "==": lambda x: x == v}
    fn = ops[op]
    return lambda e: fn(e[col])
