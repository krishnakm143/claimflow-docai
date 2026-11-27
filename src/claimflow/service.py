"""Application service: owns the compiled graph, checkpointer and claim index.

Thread-per-claim: each claim runs on its own LangGraph thread, so an escalated claim can
sit paused in the checkpointer for days and resume exactly where it stopped when the
adjuster decides.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

from langgraph.types import Command

from .schemas import ClaimStatus, HumanReview
from .workflow import Deps, build_graph


class ClaimNotFound(KeyError):
    pass


class InvalidTransition(RuntimeError):
    pass


def load_packet(path: str | Path) -> list[dict]:
    """Read every .txt document in a packet directory (gold labels are never read)."""
    p = Path(path)
    if not p.is_dir():
        raise FileNotFoundError(f"packet directory not found: {p}")
    docs = [{"filename": f.name, "text": f.read_text(encoding="utf-8", errors="replace")}
            for f in sorted(p.glob("*.txt"))]
    if not docs:
        raise ValueError(f"no .txt documents in {p}")
    return docs


class ClaimService:
    def __init__(self, deps: Deps | None = None, checkpointer=None):
        self.deps = deps or Deps()
        self.graph = build_graph(self.deps, checkpointer)
        self._claims: dict[str, dict] = {}  # claim_id -> {thread_id, submitted_at, handling_ms}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ commands
    def submit(self, claim_id: str, documents: list[dict], replace: bool = False) -> dict:
        with self._lock:
            if claim_id in self._claims and not replace:
                raise InvalidTransition(f"claim {claim_id} already exists")
            version = self._claims.get(claim_id, {}).get("version", 0) + 1
            self._claims[claim_id] = {"thread_id": f"{claim_id}:v{version}", "version": version,
                                      "submitted_at": time.time(), "handling_ms": 0.0}
        start = time.perf_counter()
        self.graph.invoke({"claim_id": claim_id, "documents": documents, "audit": []}, self._cfg(claim_id))
        self._claims[claim_id]["handling_ms"] += (time.perf_counter() - start) * 1000
        return self.get(claim_id)

    def submit_dir(self, path: str | Path, claim_id: str | None = None, replace: bool = False) -> dict:
        p = Path(path)
        return self.submit(claim_id or p.name, load_packet(p), replace=replace)

    def review(self, claim_id: str, review: HumanReview) -> dict:
        rec = self.get(claim_id)
        if rec["status"] != ClaimStatus.PENDING_REVIEW.value:
            raise InvalidTransition(f"claim {claim_id} is {rec['status']}, not pending review")
        start = time.perf_counter()
        self.graph.invoke(Command(resume=review.model_dump()), self._cfg(claim_id))
        self._claims[claim_id]["handling_ms"] += (time.perf_counter() - start) * 1000
        return self.get(claim_id)

    # -------------------------------------------------------------------- queries
    def get(self, claim_id: str) -> dict:
        if claim_id not in self._claims:
            raise ClaimNotFound(claim_id)
        snap = self.graph.get_state(self._cfg(claim_id))
        values = dict(snap.values)
        pending = "human_review" in (snap.next or ())
        status = ClaimStatus.PENDING_REVIEW.value if pending else values.get("status")
        values.pop("documents", None)
        meta = self._claims[claim_id]
        return {"claim_id": claim_id, "status": status, "route": values.get("route"),
                "route_reasons": values.get("route_reasons", []), "risk_score": values.get("risk_score"),
                "payout": values.get("payout"), "proposed_payout": values.get("proposed_payout"),
                "review_brief": values.get("review_brief"), "review": values.get("review"),
                "classified": values.get("classified", []), "extractions": values.get("extractions", {}),
                "checks": values.get("checks", []), "signals": values.get("signals", []),
                "facts": values.get("facts", {}), "audit": values.get("audit", []),
                "handling_ms": round(meta["handling_ms"], 2), "thread_id": meta["thread_id"]}

    def queue(self) -> list[dict]:
        items = []
        for cid in list(self._claims):
            rec = self.get(cid)
            if rec["status"] == ClaimStatus.PENDING_REVIEW.value:
                items.append({"claim_id": cid, "risk_score": rec["risk_score"], "reasons": rec["route_reasons"],
                              "recommended_action": (rec["review_brief"] or {}).get("recommended_action"),
                              "proposed_payout": (rec["proposed_payout"] or {}).get("payable")})
        return sorted(items, key=lambda x: -(x["risk_score"] or 0))

    def list_claims(self) -> list[str]:
        return list(self._claims)

    def _cfg(self, claim_id: str) -> dict:
        return {"configurable": {"thread_id": self._claims[claim_id]["thread_id"]}}
