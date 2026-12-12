"""Fraud signals: deterministic rules + an unsupervised ML anomaly detector.

Rules catch the patterns investigators already know (re-submitted invoices, amounts far
above peers, losses right after inception). The IsolationForest, trained only on closed
legitimate claims, catches combinations no single rule covers. Scores are combined with a
noisy-OR so independent weak signals add up without any one exceeding 1.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .config import (
    DATA_DIR,
    EARLY_CLAIM_DAYS_HIGH,
    EARLY_CLAIM_DAYS_MEDIUM,
    PEER_PARAMS,
    ZSCORE_HIGH,
    ZSCORE_MEDIUM,
)
from .schemas import FraudSignal


def invoice_fingerprint(vendor: str, amounts: list[float], total: float) -> str:
    """Content hash that survives re-numbering / re-dating of a resubmitted invoice."""
    v = "".join(ch for ch in (vendor or "").lower() if ch.isalnum())
    key = f"{v}|{','.join(f'{a:.2f}' for a in sorted(amounts))}|{total:.2f}"
    return hashlib.sha256(key.encode()).hexdigest()


@dataclass
class InvoiceRegistry:
    """Fingerprints of invoices already paid (seeded from history, grown as claims settle),
    plus the fingerprints of claims still open, so a packet submitted twice before either copy
    is settled is still caught (otherwise both could be approved and paid)."""

    fingerprints: dict[str, str] = field(default_factory=dict)  # fingerprint -> claim id
    doc_hashes: dict[str, str] = field(default_factory=dict)  # exact text hash -> claim id
    open_fingerprints: dict[str, str] = field(default_factory=dict)  # same, for claims not yet closed
    open_doc_hashes: dict[str, str] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_reference(cls, path: Path | None = None) -> InvoiceRegistry:
        path = path or DATA_DIR / "reference" / "paid_invoices.json"
        reg = cls()
        if path.exists():
            for row in json.loads(path.read_text()):
                reg.fingerprints[row["fingerprint"]] = row["ref_claim"]
        return reg

    def register(self, claim_id: str, fingerprint: str | None, doc_hashes: list[str]) -> None:
        """Record a settled (paid) claim."""
        self.release(claim_id)
        with self._lock:
            if fingerprint:
                self.fingerprints.setdefault(fingerprint, claim_id)
            for h in doc_hashes:
                self.doc_hashes.setdefault(h, claim_id)

    def track_open(self, claim_id: str, fingerprint: str | None, doc_hashes: list[str]) -> None:
        """Record a claim that is being processed or waits for review."""
        with self._lock:
            if fingerprint:
                self.open_fingerprints.setdefault(fingerprint, claim_id)
            for h in doc_hashes:
                self.open_doc_hashes.setdefault(h, claim_id)

    def release(self, claim_id: str) -> None:
        """Forget a claim's open entries (it was settled, denied or sent back for information)."""
        with self._lock:
            for table in (self.open_fingerprints, self.open_doc_hashes):
                for key in [k for k, v in table.items() if v == claim_id]:
                    del table[key]


# ----------------------------------------------------------------- peer model
@dataclass
class PeerModel:
    log_stats: dict[str, tuple[float, float]]
    forest: IsolationForest | None
    threshold: float  # anomaly score above which the forest flags (top ~2% of history)

    def zscore(self, claim_type: str, amount: float) -> float:
        mu, sd = self.log_stats.get(claim_type, PEER_PARAMS.get(claim_type, (math.log(3000), 0.6)))
        return (math.log(max(amount, 1.0)) - mu) / sd

    def anomaly(self, features: list[float]) -> float:
        if self.forest is None:
            return 0.0
        return float(-self.forest.score_samples(np.array([features]))[0])


FEATURES = ["log_amount", "days_since_policy_start", "n_line_items", "amount_to_limit"]


@lru_cache(maxsize=1)
def peer_model(history_path: str | None = None) -> PeerModel:
    path = Path(history_path) if history_path else DATA_DIR / "reference" / "claims_history.csv"
    if not path.exists():
        return PeerModel({k: v for k, v in PEER_PARAMS.items()}, None, 1.0)
    df = pd.read_csv(path)
    df["log_amount"] = np.log(df["amount"].clip(lower=1))
    stats = {ct: (float(g["log_amount"].mean()), float(g["log_amount"].std(ddof=1)))
             for ct, g in df.groupby("claim_type")}
    forest = IsolationForest(n_estimators=200, contamination="auto", random_state=0)
    x = df[FEATURES].to_numpy()
    forest.fit(x)
    threshold = float(np.quantile(-forest.score_samples(x), 0.98))
    return PeerModel(stats, forest, threshold)


# --------------------------------------------------------------------- signals
def fraud_signals(claim_id: str, claim_type: str | None, facts: dict, extractions: dict,
                  doc_hashes: list[str], registry: InvoiceRegistry,
                  model: PeerModel | None = None) -> tuple[list[FraudSignal], str | None]:
    """Return fraud signals and this claim's invoice fingerprint (for later registration)."""
    model = model or peer_model()
    signals: list[FraudSignal] = []
    fp = None

    inv = extractions.get("invoice")
    if inv and (inv.get("total") or {}).get("value") is not None:
        amounts = [li["amount"] for li in inv.get("line_items") or []]
        vendor = (inv.get("vendor") or {}).get("value") or ""
        fp = invoice_fingerprint(vendor, amounts, inv["total"]["value"])
        prior = registry.fingerprints.get(fp)
        if prior and prior != claim_id:
            signals.append(FraudSignal(name="duplicate_invoice", score=0.95, severity="high",
                                       detail=f"invoice content matches previously paid claim {prior}"))
    for h in doc_hashes:
        prior = registry.doc_hashes.get(h)
        if prior and prior != claim_id:
            signals.append(FraudSignal(name="duplicate_document", score=0.9, severity="high",
                                       detail=f"identical document already submitted on {prior}"))
            break
    if not any(s.name.startswith("duplicate_") for s in signals):
        open_prior = (registry.open_fingerprints.get(fp) if fp else None) or next(
            (registry.open_doc_hashes[h] for h in doc_hashes if h in registry.open_doc_hashes), None)
        if open_prior and open_prior != claim_id:
            signals.append(FraudSignal(name="duplicate_open_claim", score=0.9, severity="high",
                                       detail=f"same invoice/document as claim {open_prior}, which is still open"))

    amount = facts.get("documented_amount") or facts.get("claimed_amount")
    if amount and claim_type:
        z = model.zscore(claim_type, amount)
        facts["amount_zscore"] = round(z, 2)
        if z >= ZSCORE_HIGH:
            signals.append(FraudSignal(name="inflated_amount", score=0.85, severity="high",
                                       detail=f"amount {amount:,.0f} is {z:.1f} sd above {claim_type} peers (log scale)"))
        elif z >= ZSCORE_MEDIUM:
            signals.append(FraudSignal(name="elevated_amount", score=0.35, severity="medium",
                                       detail=f"amount {amount:,.0f} is {z:.1f} sd above {claim_type} peers"))

    days = facts.get("days_since_policy_start")
    if days is not None and days >= 0:
        if days < EARLY_CLAIM_DAYS_HIGH:
            signals.append(FraudSignal(name="early_claim", score=0.8, severity="high",
                                       detail=f"loss {days} days after policy inception"))
        elif days < EARLY_CLAIM_DAYS_MEDIUM:
            signals.append(FraudSignal(name="early_claim", score=0.3, severity="medium",
                                       detail=f"loss {days} days after policy inception"))

    limit = (extractions.get("policy_schedule", {}).get("coverage_limit") or {}).get("value")
    if amount and limit and days is not None:
        n_items = len((extractions.get("invoice") or extractions.get("medical_bill") or {}).get("line_items") or [])
        feats = [math.log(max(amount, 1)), float(days), float(n_items), amount / limit]
        score = model.anomaly(feats)
        facts["anomaly_score"] = round(score, 3)
        if score > model.threshold:
            signals.append(FraudSignal(name="ml_anomaly", score=0.4, severity="medium",
                                       detail=f"IsolationForest score {score:.3f} > p98 of history ({model.threshold:.3f})"))
    return signals, fp


def combined_risk(signals: list[FraudSignal]) -> float:
    p = 1.0
    for s in signals:
        p *= 1.0 - s.score
    return round(1.0 - p, 3)
