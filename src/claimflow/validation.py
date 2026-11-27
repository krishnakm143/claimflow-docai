"""Cross-document validation: does the packet tell one consistent, covered story?

Each check returns a ``Check`` with a severity the router understands:
  * ``missing`` - information is absent/unreadable -> request info from the claimant
  * ``hard``    - a coverage or consistency failure -> a human must look at it
  * ``warn``    - worth surfacing to the adjuster but not decision-changing
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher

from .config import (
    AMOUNT_TOLERANCE_ABS,
    AMOUNT_TOLERANCE_PCT,
    MIN_FIELD_CONFIDENCE,
    NAME_MATCH_THRESHOLD,
    REQUIRED_DOCS,
)
from .llm import LLMClient
from .schemas import Check, ExclusionAssessment


# ------------------------------------------------------------------ name matching
def _name_tokens(name: str) -> list[str]:
    name = name.strip()
    if "," in name:  # "SMITH, JOHN A." -> "JOHN A. SMITH"
        last, _, first = name.partition(",")
        name = f"{first} {last}"
    return [t for t in re.sub(r"[^a-z ]", " ", name.lower()).split() if t]


def name_similarity(a: str | None, b: str | None) -> float:
    """Order-insensitive fuzzy match that tolerates middle initials and 'J. Smith' style abbreviations."""
    if not a or not b:
        return 0.0
    ta, tb = _name_tokens(a), _name_tokens(b)
    if not ta or not tb:
        return 0.0
    full = SequenceMatcher(None, " ".join(sorted(ta)), " ".join(sorted(tb))).ratio()
    core_a = [t for t in ta if len(t) > 1]
    core_b = [t for t in tb if len(t) > 1]
    core = SequenceMatcher(None, " ".join(sorted(core_a)), " ".join(sorted(core_b))).ratio()
    # surname + first initial agreement ("J. Smith" vs "John A. Smith")
    initials = 0.0
    if SequenceMatcher(None, ta[-1], tb[-1]).ratio() >= 0.85 and ta[0][0] == tb[0][0]:
        initials = 0.9
    return round(max(full, core, initials), 3)


def parse_iso(v: str | None) -> date | None:
    try:
        return date.fromisoformat(v) if v else None
    except ValueError:
        return None


# ----------------------------------------------------------------- exclusions
EXCLUSION_KEYWORDS: dict[str, list[str]] = {
    "racing": ["racing", "race", "track day", "speed contest", "raceway", "drag strip"],
    "wear and tear": ["wear and tear", "gradual deterioration", "worn out"],
    "commercial": ["rideshare", "delivery driver", "commercial use", "uber", "lyft"],
    "rideshare": ["rideshare", "uber", "lyft"],
    "intentional": ["intentional", "deliberately", "on purpose"],
    "flood": ["flood", "flooding", "flood water", "surface water", "rising water"],
    "mold": ["mold", "mould", "fungus"],
    "earth movement": ["earthquake", "landslide", "sinkhole", "earth movement"],
    "cosmetic": ["cosmetic", "elective", "rhinoplasty", "liposuction"],
    "experimental": ["experimental", "investigational", "clinical trial"],
    "self-inflicted": ["self-inflicted", "self inflicted"],
}


def keyword_exclusions(description: str, exclusions: list[str]) -> ExclusionAssessment:
    text = (description or "").lower().replace("0", "o").replace("1", "l")
    hits = []
    for excl in exclusions:
        el = excl.lower()
        kws = [kw for key, kws in EXCLUSION_KEYWORDS.items() if key in el for kw in kws]
        found = [kw for kw in kws if re.search(rf"\b{re.escape(kw)}\b", text)]
        if found:
            hits.append((excl, found[0]))
    return ExclusionAssessment(
        matched_exclusions=[h[0] for h in hits],
        rationale="; ".join(f"'{kw}' in loss description matches exclusion '{e}'" for e, kw in hits)
        or "no exclusion keywords found in loss description",
    )


def assess_exclusions(description: str, exclusions: list[str], llm: LLMClient) -> ExclusionAssessment:
    if not exclusions or not description:
        return ExclusionAssessment(rationale="no description or no exclusions on schedule")
    return llm.structured(
        system=("You are a claims coverage analyst. Decide which listed policy exclusions clearly "
                "apply to the loss description. Only list exclusions copied verbatim from the list. "
                "Be conservative: if the description does not clearly describe the excluded peril, "
                "do not list it."),
        prompt=f"Loss description:\n{description}\n\nPolicy exclusions:\n" + "\n".join(f"- {e}" for e in exclusions),
        schema=ExclusionAssessment,
        fallback=lambda: keyword_exclusions(description, exclusions),
    )


# -------------------------------------------------------------------- the packet
@dataclass
class PacketView:
    """Convenience accessors over extracted documents keyed by doc type."""

    claim_type: str | None
    ex: dict[str, dict]

    def f(self, doc: str, field: str):
        node = self.ex.get(doc, {}).get(field) or {}
        return node.get("value") if isinstance(node, dict) else None

    def conf(self, doc: str, field: str) -> float:
        node = self.ex.get(doc, {}).get(field) or {}
        return float(node.get("confidence", 0.0)) if isinstance(node, dict) else 0.0

    @property
    def documented_amount(self) -> float | None:
        return self.f("invoice", "total") or self.f("medical_bill", "total_charges")

    @property
    def bill_doc(self) -> str:
        return "medical_bill" if self.claim_type == "health" else "invoice"


def resolve_claim_type(ex: dict[str, dict]) -> str | None:
    for doc, field in (("claim_form", "claim_type"), ("policy_schedule", "coverage_type")):
        v = (ex.get(doc, {}).get(field) or {}).get("value")
        if v:
            return v
    if "medical_bill" in ex:
        return "health"
    if "police_report" in ex:
        return "auto"
    return None


def validate(ex: dict[str, dict], llm: LLMClient) -> tuple[list[Check], dict]:
    """Run all cross-document checks. Returns checks + derived facts used downstream."""
    ctype = resolve_claim_type(ex)
    p = PacketView(ctype, ex)
    checks: list[Check] = []
    facts: dict = {"claim_type": ctype}

    # 1. completeness -------------------------------------------------------------
    required = REQUIRED_DOCS.get(ctype or "", ["claim_form", "policy_schedule"])
    missing_docs = [d for d in required if d not in ex]
    checks.append(Check(name="required_documents", passed=not missing_docs, severity="missing",
                        detail=f"missing: {', '.join(missing_docs)}" if missing_docs else "all present"))

    req_fields = [("claim_form", "policy_number"), ("claim_form", "claimant_name"),
                  ("claim_form", "date_of_loss"), ("claim_form", "claimed_amount"),
                  ("policy_schedule", "effective_date"), ("policy_schedule", "expiry_date"),
                  ("policy_schedule", "deductible"), ("policy_schedule", "coverage_limit")]
    low = [f"{d}.{f}" for d, f in req_fields
           if d in ex and (p.f(d, f) in (None, "") or p.conf(d, f) < MIN_FIELD_CONFIDENCE)]
    checks.append(Check(name="required_fields", passed=not low, severity="missing",
                        detail=f"missing/low-confidence: {', '.join(low)}" if low else "all readable"))

    # 2. identity -----------------------------------------------------------------
    pn_claim = p.f("claim_form", "policy_number")
    pn_pol = p.f("policy_schedule", "policy_number")
    if pn_claim and pn_pol:
        same = pn_claim.replace(" ", "").upper() == pn_pol.replace(" ", "").upper()
        checks.append(Check(name="policy_number_match", passed=same, severity="hard",
                            detail=f"claim form {pn_claim} vs schedule {pn_pol}"))

    claimant = p.f("claim_form", "claimant_name")
    insured = p.f("policy_schedule", "insured_name")
    if claimant and insured:
        s = name_similarity(claimant, insured)
        checks.append(Check(name="claimant_is_insured", passed=s >= NAME_MATCH_THRESHOLD, severity="hard",
                            detail=f"'{claimant}' vs insured '{insured}' similarity={s:.2f}"))
    for doc, field in (("medical_bill", "patient_name"), ("police_report", "reporting_party")):
        other = p.f(doc, field)
        if claimant and other:
            s = name_similarity(claimant, other)
            checks.append(Check(name=f"name_consistent_{doc}", passed=s >= NAME_MATCH_THRESHOLD - 0.1,
                                severity="warn", detail=f"'{claimant}' vs {doc} '{other}' similarity={s:.2f}"))

    # 3. coverage period / line ---------------------------------------------------
    loss = parse_iso(p.f("claim_form", "date_of_loss"))
    eff = parse_iso(p.f("policy_schedule", "effective_date"))
    exp = parse_iso(p.f("policy_schedule", "expiry_date"))
    facts.update(loss_date=loss.isoformat() if loss else None,
                 policy_effective=eff.isoformat() if eff else None)
    if loss and eff and exp:
        inside = eff <= loss <= exp
        checks.append(Check(name="loss_within_policy_period", passed=inside, severity="hard",
                            detail=f"loss {loss} vs period {eff}..{exp}"))
        facts["days_since_policy_start"] = (loss - eff).days
    cov = p.f("policy_schedule", "coverage_type")
    claimed_type = p.f("claim_form", "claim_type")
    if cov and claimed_type:
        checks.append(Check(name="line_of_business_match", passed=cov == claimed_type, severity="hard",
                            detail=f"claim type {claimed_type} vs coverage {cov}"))

    # 4. amounts ------------------------------------------------------------------
    claimed = p.f("claim_form", "claimed_amount")
    documented = p.documented_amount
    facts.update(claimed_amount=claimed, documented_amount=documented)
    if claimed is not None and documented is not None:
        diff = abs(claimed - documented)
        ok = diff <= max(AMOUNT_TOLERANCE_ABS, AMOUNT_TOLERANCE_PCT * documented)
        checks.append(Check(name="amounts_reconcile", passed=ok, severity="hard",
                            detail=f"claimed {claimed:,.2f} vs documented {documented:,.2f} (diff {diff:,.2f})"))
    if "invoice" in ex:
        items = ex["invoice"].get("line_items") or []
        sub, tax, total = p.f("invoice", "subtotal"), p.f("invoice", "tax"), p.f("invoice", "total")
        if items and sub is not None:
            s = round(sum(i["amount"] for i in items), 2)
            checks.append(Check(name="invoice_arithmetic", severity="warn",
                                passed=abs(s - sub) <= 0.05 and (tax is None or total is None
                                                               or abs(sub + tax - total) <= 0.05),
                                detail=f"line items {s:,.2f} / subtotal {sub:,.2f} / tax {tax} / total {total}"))

    # 5. date sequence ------------------------------------------------------------
    for doc, field in (("invoice", "invoice_date"), ("medical_bill", "service_date")):
        d = parse_iso(p.f(doc, field))
        if d and loss:
            checks.append(Check(name=f"{doc}_after_loss", passed=(d - loss).days >= -1, severity="warn",
                                detail=f"{field} {d} vs loss {loss}"))
    inc = parse_iso(p.f("police_report", "incident_date"))
    if inc and loss:
        checks.append(Check(name="police_report_date_match", passed=abs((inc - loss).days) <= 2,
                            severity="warn", detail=f"incident {inc} vs loss {loss}"))

    # 6. exclusions -----------------------------------------------------------------
    excl = (ex.get("policy_schedule", {}).get("exclusions") or {}).get("value") or []
    desc = p.f("claim_form", "description") or ""
    if excl and desc:
        a = assess_exclusions(desc, excl, llm)
        checks.append(Check(name="exclusions", passed=not a.matched_exclusions, severity="hard",
                            detail=a.rationale))
    return checks, facts
