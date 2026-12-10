"""Authorisation-path scoring service.

``POST /transactions`` takes one arriving transaction, serves its point-in-time features from
the online state, scores it, then folds it into state: exactly the ``OnlineFeatures.decide``
contract the offline training SQL was proven equal to. ``POST /chargebacks`` feeds labels as
they are filed, so label features only ever see chargebacks known at decision time.
"""

from __future__ import annotations

import os
import pickle
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .online import OnlineFeatures
from .spec import load

SPEC = os.environ.get("PITFEAT_SPEC", "features/fraud_v1.yml")
MODEL = os.environ.get("PITFEAT_MODEL", "models/fraud_v1.pkl")

app = FastAPI(title="pitfeat scoring", version="0.1.0")
_lock = threading.Lock()
_fs = load(SPEC)
_online = OnlineFeatures(_fs)
_model = None
_seq = 0


class Txn(BaseModel):
    card_id: int
    merchant_id: int
    device_id: int
    amount: float = Field(gt=0)
    event_ts: int = Field(description="when the card was used (epoch seconds)")
    mcc: str = "online"
    merchant_offline: bool = False
    arrival_ts: int | None = Field(None, description="defaults to now: decisions happen on arrival")


class Chargeback(BaseModel):
    merchant_id: int
    known_ts: int


def _load_model():
    global _model
    if _model is None and Path(MODEL).exists():
        _model = pickle.loads(Path(MODEL).read_bytes())
    return _model


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok", "feature_set": _fs.name, "features": len(_fs.features), "model_loaded": _load_model() is not None}


@app.post("/transactions")
def score(t: Txn) -> dict:
    global _seq
    arrival = t.arrival_ts or int(time.time())
    if t.event_ts > arrival:
        raise HTTPException(422, "event_ts cannot be after arrival")
    with _lock:
        _seq += 1
        d = {"txn_id": _seq, "card_id": t.card_id, "merchant_id": t.merchant_id, "device_id": t.device_id,
             "event_ts": t.event_ts, "arrival_ts": arrival, "amount": t.amount}
        feats = _online.decide(d)
    out = {"txn_id": _seq, "features": {k: (None if np.isnan(v) else v) for k, v in feats.items()}}
    bundle = _load_model()
    if bundle is not None:
        row = pd.DataFrame([{**feats, "amount": t.amount, "mcc": bundle["mcc_codes"].get(t.mcc, -1),
                             "merchant_offline": int(t.merchant_offline)}])
        row["amount_vs_30d_avg"] = row["amount"] / row["card_amount_avg_30d"].replace(0, np.nan)
        p = float(bundle["model"].predict_proba(row[bundle["columns"]])[:, 1][0])
        out.update(score=round(p, 5), decision="review" if p >= bundle["threshold"] else "approve")
    return out


@app.post("/chargebacks", status_code=202)
def chargeback(cb: Chargeback) -> dict:
    with _lock:
        known = _online.cb_known.get(cb.merchant_id, np.array([], dtype=np.int64))
        _online.cb_known[cb.merchant_id] = np.sort(np.append(known, cb.known_ts))
    return {"merchant_id": cb.merchant_id, "chargebacks_on_file": int(len(_online.cb_known[cb.merchant_id]))}
