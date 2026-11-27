"""LangGraph claim workflow with a human-in-the-loop interrupt and checkpointing.

    classify -> extract -> validate -> assess -> decide --auto_approve--> settle -> finalize
                                                     |--request_info------------> finalize
                                                     '--escalate--> human_review (interrupt)
                                                                     |--approve--> settle
                                                                     '--deny / request_info--> finalize

Every node appends to an append-only audit trail (operator.add reducer), so the full
decision history survives the interrupt and is replayable from the checkpointer.
State holds only JSON-serialisable data so any LangGraph checkpointer (memory, SQLite,
Postgres) can persist it.
"""
from __future__ import annotations

import operator
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from .classifier import DocClassifier, default_classifier
from .config import AUTO_APPROVE_AUTHORITY, RISK_ESCALATE
from .extraction import extract
from .fraud import InvoiceRegistry, PeerModel, combined_risk, fraud_signals, peer_model
from .llm import LLMClient
from .payout import calculate_payout
from .schemas import Check, ClaimStatus, DocType, FraudSignal, ReviewBrief, Route
from .validation import validate


class ClaimState(TypedDict, total=False):
    claim_id: str
    documents: list[dict]  # [{filename, text}]
    classified: list[dict]
    extractions: dict[str, dict]
    checks: list[dict]
    facts: dict
    signals: list[dict]
    risk_score: float
    invoice_fingerprint: str | None
    proposed_payout: dict | None
    route: str
    route_reasons: list[str]
    review_brief: dict | None
    review: dict | None
    payout: dict | None
    status: str
    audit: Annotated[list[dict], operator.add]


@dataclass
class Deps:
    llm: LLMClient = field(default_factory=LLMClient)
    classifier: DocClassifier = field(default_factory=default_classifier)
    registry: InvoiceRegistry = field(default_factory=InvoiceRegistry.from_reference)
    peers: PeerModel = field(default_factory=peer_model)


def _event(node: str, action: str, started: float, **detail: Any) -> list[dict]:
    detail["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return [{"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), "node": node,
             "action": action, "detail": detail}]


def build_graph(deps: Deps | None = None, checkpointer=None):
    deps = deps or Deps()

    def classify(state: ClaimState) -> dict:
        t = time.perf_counter()
        out = [deps.classifier.classify(d["filename"], d["text"]).model_dump(mode="json")
               for d in state["documents"]]
        return {"classified": out, "status": ClaimStatus.PROCESSING.value,
                "audit": _event("classify", "documents_classified", t,
                                routing={c["filename"]: f"{c['doc_type']} ({c['confidence']:.2f})" for c in out})}

    def extract_node(state: ClaimState) -> dict:
        t = time.perf_counter()
        texts = {d["filename"]: d["text"] for d in state["documents"]}
        best: dict[str, tuple[float, dict]] = {}
        for c in state["classified"]:
            ex = extract(_doc_type(c["doc_type"]), texts[c["filename"]], deps.llm).model_dump(mode="json")
            ex["_source"] = c["filename"]
            if c["doc_type"] not in best or c["confidence"] > best[c["doc_type"]][0]:
                best[c["doc_type"]] = (c["confidence"], ex)
        extractions = {k: v for k, (_, v) in best.items()}
        low = _low_confidence_fields(extractions)
        return {"extractions": extractions,
                "audit": _event("extract", "fields_extracted", t, mode=deps.llm.mode,
                                documents=len(extractions), low_confidence_fields=low)}

    def validate_node(state: ClaimState) -> dict:
        t = time.perf_counter()
        checks, facts = validate(state["extractions"], deps.llm)
        failed = [c.name for c in checks if not c.passed]
        return {"checks": [c.model_dump() for c in checks], "facts": facts,
                "audit": _event("validate", "cross_document_checks", t, total=len(checks), failed=failed)}

    def assess(state: ClaimState) -> dict:
        t = time.perf_counter()
        facts = dict(state["facts"])
        signals, fp = fraud_signals(state["claim_id"], facts.get("claim_type"), facts, state["extractions"],
                                    [c["text_sha256"] for c in state["classified"]], deps.registry, deps.peers)
        risk = combined_risk(signals)
        pol = state["extractions"].get("policy_schedule", {})
        documented = facts.get("documented_amount")
        proposed = None
        if documented is not None and _v(pol, "deductible") is not None:
            proposed = calculate_payout(documented, _v(pol, "deductible"), _v(pol, "coinsurance") or 1.0,
                                        _v(pol, "coverage_limit") or float("inf")).model_dump()
        return {"signals": [s.model_dump() for s in signals], "risk_score": risk, "facts": facts,
                "invoice_fingerprint": fp, "proposed_payout": proposed,
                "audit": _event("assess", "fraud_and_payout_assessed", t, risk_score=risk,
                                signals=[s.name for s in signals],
                                proposed_payout=proposed["payable"] if proposed else None)}

    def decide(state: ClaimState) -> dict:
        t = time.perf_counter()
        route, reasons = route_claim([Check(**c) for c in state["checks"]],
                                     [FraudSignal(**s) for s in state["signals"]],
                                     state["risk_score"], state.get("proposed_payout"))
        brief = None
        if route == Route.ESCALATE:
            brief = deps.llm.structured(
                system="You are a senior claims adjuster. Write a concise brief for a colleague who must "
                       "review this escalated claim. Be factual; reference the failed checks and signals.",
                prompt=_brief_prompt(state, reasons),
                schema=ReviewBrief,
                fallback=lambda: template_brief(state, reasons),
            ).model_dump()
        return {"route": route.value, "route_reasons": reasons, "review_brief": brief,
                "audit": _event("decide", f"routed_{route.value}", t, reasons=reasons)}

    def human_review(state: ClaimState) -> dict:
        t = time.perf_counter()
        review = interrupt({"claim_id": state["claim_id"], "reasons": state["route_reasons"],
                            "risk_score": state["risk_score"], "brief": state.get("review_brief"),
                            "proposed_payout": state.get("proposed_payout")})
        return {"review": review, "audit": _event("human_review", f"human_{review['decision']}", t,
                                                   reviewer=review.get("reviewer"), notes=review.get("notes"))}

    def settle(state: ClaimState) -> dict:
        t = time.perf_counter()
        payout = dict(state.get("proposed_payout") or {})
        review = state.get("review") or {}
        if review.get("payout_override") is not None:
            payout["payable"] = review["payout_override"]
            payout["explanation"] = (payout.get("explanation", "") +
                                     f"; overridden by {review.get('reviewer')} to {review['payout_override']:,.2f}")
        deps.registry.register(state["claim_id"], state.get("invoice_fingerprint"),
                               [c["text_sha256"] for c in state["classified"]])
        return {"payout": payout or None, "status": ClaimStatus.APPROVED.value,
                "audit": _event("settle", "payout_authorised", t, payable=payout.get("payable"),
                                by="human" if review else "system")}

    def finalize(state: ClaimState) -> dict:
        t = time.perf_counter()
        status = state.get("status")
        review = state.get("review") or {}
        if status != ClaimStatus.APPROVED.value:
            denied = review.get("decision") == "deny"
            status = ClaimStatus.DENIED.value if denied else ClaimStatus.AWAITING_INFO.value
        return {"status": status, "audit": _event("finalize", f"closed_{status}", t)}

    g = StateGraph(ClaimState)
    for name, fn in [("classify", classify), ("extract", extract_node), ("validate", validate_node),
                     ("assess", assess), ("decide", decide), ("human_review", human_review),
                     ("settle", settle), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_edge("classify", "extract")
    g.add_edge("extract", "validate")
    g.add_edge("validate", "assess")
    g.add_edge("assess", "decide")
    g.add_conditional_edges("decide", lambda s: s["route"], {
        Route.AUTO_APPROVE.value: "settle", Route.REQUEST_INFO.value: "finalize",
        Route.ESCALATE.value: "human_review"})
    g.add_conditional_edges("human_review", lambda s: "settle" if s["review"]["decision"] == "approve"
                            else "finalize", {"settle": "settle", "finalize": "finalize"})
    g.add_edge("settle", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


# ------------------------------------------------------------------- policy logic
def route_claim(checks: list[Check], signals: list[FraudSignal], risk: float,
                proposed_payout: dict | None) -> tuple[Route, list[str]]:
    """Deterministic, explainable routing policy (kept out of the LLM on purpose)."""
    escalate = [f"check failed: {c.name} ({c.detail})" for c in checks if not c.passed and c.severity == "hard"]
    escalate += [f"fraud signal: {s.name} ({s.detail})" for s in signals if s.severity == "high"]
    if risk >= RISK_ESCALATE and not any(s.severity == "high" for s in signals):
        escalate.append(f"combined fraud risk {risk:.2f} >= {RISK_ESCALATE}")
    if proposed_payout and proposed_payout["payable"] > AUTO_APPROVE_AUTHORITY:
        escalate.append(f"payout {proposed_payout['payable']:,.2f} exceeds auto-approval authority "
                        f"{AUTO_APPROVE_AUTHORITY:,.0f}")
    if escalate:
        return Route.ESCALATE, escalate
    missing = [f"{c.name}: {c.detail}" for c in checks if not c.passed and c.severity == "missing"]
    if missing or proposed_payout is None:
        return Route.REQUEST_INFO, missing or ["payout cannot be computed from the documents provided"]
    return Route.AUTO_APPROVE, ["all checks passed", f"fraud risk {risk:.2f}"]


def template_brief(state: ClaimState, reasons: list[str]) -> ReviewBrief:
    facts = state.get("facts", {})
    failed = {c["name"] for c in state.get("checks", []) if not c["passed"] and c["severity"] == "hard"}
    if failed & {"loss_within_policy_period", "exclusions", "line_of_business_match"}:
        action = "deny"
    elif failed or any(s["severity"] == "high" for s in state.get("signals", [])):
        action = "request_info"  # identity/amount doubts or fraud flags: get evidence before paying
    else:
        action = "approve"
    amt = facts.get("documented_amount")
    summary = (f"{(facts.get('claim_type') or 'unknown').title()} claim {state['claim_id']} for "
               f"{amt:,.2f} documented" if amt is not None else f"Claim {state['claim_id']}")
    summary += f"; fraud risk {state.get('risk_score', 0):.2f}; {len(reasons)} escalation reason(s)."
    return ReviewBrief(summary=summary, key_risks=reasons[:5], recommended_action=action)


def _brief_prompt(state: ClaimState, reasons: list[str]) -> str:
    return (f"Claim {state['claim_id']}\nFacts: {state.get('facts')}\nEscalation reasons:\n- "
            + "\n- ".join(reasons) + f"\nProposed payout: {state.get('proposed_payout')}")


def _v(doc: dict, field_name: str):
    node = doc.get(field_name) or {}
    return node.get("value") if isinstance(node, dict) else None


def _doc_type(value: str) -> DocType:
    return DocType(value)


def _low_confidence_fields(extractions: dict[str, dict], threshold: float = 0.6) -> list[str]:
    out = []
    for doc, fields in extractions.items():
        for name, node in fields.items():
            if isinstance(node, dict) and "confidence" in node and node.get("value") not in (None, [], "") \
                    and node["confidence"] < threshold:
                out.append(f"{doc}.{name}")
    return out
