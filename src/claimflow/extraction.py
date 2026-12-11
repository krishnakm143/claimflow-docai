"""Field extraction: LLM structured output first, regex/layout heuristics as the fallback.

The heuristic extractor is a real extractor, not a stub. It:
  * parses key/value pairs from three layouts (``key: value``, ``| key | value |``,
    ``key ..... value`` / column-aligned),
  * matches noisy labels ("Inv0ice #", "P0licy Nurnber") to fields by fuzzy matching on an
    OCR-canonicalised form,
  * repairs look-alike characters inside numbers and dates ("$1,2O5.0O" -> 1205.00),
  * falls back to layout cues (largest amount = total, pattern search for policy numbers)
    with lower confidence,
and records a per-field confidence that the router uses to decide "request info".
"""
from __future__ import annotations

import re
from datetime import date, datetime
from difflib import SequenceMatcher

from .llm import LLMClient
from .safety import UNTRUSTED_NOTICE, wrap_untrusted
from .schemas import (
    EXTRACTION_SCHEMAS,
    ClaimFormExtraction,
    DateField,
    DocType,
    InvoiceExtraction,
    LineItem,
    ListField,
    MedicalBillExtraction,
    MoneyField,
    PoliceReportExtraction,
    PolicyScheduleExtraction,
    StrField,
)

CONF_EXACT, CONF_FUZZY, CONF_LAYOUT = 0.95, 0.85, 0.55
CONF_AMBIGUOUS = 0.3  # the same label appears twice with different values: below MIN_FIELD_CONFIDENCE
REPAIR_PENALTY = 0.1

SYNONYMS: dict[DocType, dict[str, list[str]]] = {
    DocType.CLAIM_FORM: {
        "policy_number": ["policy number", "policy no", "policy #", "policy"],
        "claimant_name": ["claimant name", "insured / claimant", "claimant", "name of claimant"],
        "date_of_loss": ["date of loss", "loss date", "date of incident"],
        "claim_type": ["type of claim", "line of business", "claim type"],
        "claimed_amount": ["amount claimed", "total claimed", "claim amount"],
        "description": ["description of loss", "narrative", "description"],
        "_ignore": ["claim reference", "our ref", "signature"],
    },
    DocType.INVOICE: {
        "invoice_number": ["invoice #", "invoice no", "invoice number"],
        "invoice_date": ["date", "invoice date"],
        "subtotal": ["subtotal", "sub total"],
        "tax": ["tax", "sales tax"],
        "total": ["total due", "grand total", "total", "amount due"],
        "_ignore": ["customer", "bill to", "vehicle", "job site"],
    },
    DocType.MEDICAL_BILL: {
        "bill_number": ["account / bill no", "statement #", "bill no", "account no"],
        "patient_name": ["patient", "patient name"],
        "service_date": ["date of service", "service date"],
        "total_charges": ["total charges", "amount due", "balance due"],
        "_ignore": ["insurance"],
    },
    DocType.POLICE_REPORT: {
        "report_number": ["report no", "case number", "report number"],
        "incident_date": ["date of incident", "incident date"],
        "reporting_party": ["reporting party", "complainant"],
        "location": ["location"],
        "_ignore": ["officer", "citation issued", "officer narrative"],
    },
    DocType.POLICY_SCHEDULE: {
        "policy_number": ["policy number", "policy no"],
        "insured_name": ["named insured", "insured"],
        "coverage_type": ["coverage", "line / coverage"],
        "policy_period": ["policy period"],
        "effective_date": ["effective date"],
        "expiry_date": ["expiration date", "expiry date"],
        "deductible": ["deductible", "deductible (per claim)"],
        "coverage_limit": ["limit of liability", "coverage limit"],
        "coinsurance": ["coinsurance", "insurer share"],
        "exclusions": ["exclusions"],
    },
}

_OCR_CANON = str.maketrans({"0": "o", "1": "l", "i": "l", "|": "l", "5": "s", "8": "b", "c": "e"})
_DIGIT_REPAIR = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "B": "8"})
POLICY_RE = re.compile(r"\b([A-Z]{2})-(\d{4})-(\d{5})\b")
MONEY_RE = re.compile(r"(?:\$|USD)?\s*([0-9OolISB][0-9OolISB,]*\.[0-9OolISB]{2})\b")
DATE_PATTERNS = [
    (re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b"), "%m/%d/%Y"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}\b"), "%Y-%m-%d"),
    (re.compile(r"\b[A-Z][a-z]+ \d{1,2}, \d{4}\b"), "%B %d, %Y"),
    (re.compile(r"\b\d{1,2}-[A-Z][a-z]{2}-\d{4}\b"), "%d-%b-%Y"),
]


# ------------------------------------------------------------------- primitives
def canon(label: str) -> str:
    label = re.sub(r"\(.*?\)", "", label.lower()).replace("rn", "m")
    return "".join(ch for ch in label.translate(_OCR_CANON) if ch.isalnum())


_LOOKALIKE_RUN = re.compile(r"(?<![A-Za-z])[OolISB]+(?![A-Za-z])")


def repair_numeric_tokens(text: str) -> tuple[str, bool]:
    """Fix look-alike letters (O->0, l->1, S->5 ...) standing alone inside digit tokens."""
    repaired = False
    out = []
    for tok in re.split(r"(\s+)", text):
        if any(c.isdigit() for c in tok):
            fixed = _LOOKALIKE_RUN.sub(lambda m: m.group(0).translate(_DIGIT_REPAIR), tok)
            repaired |= fixed != tok
            tok = fixed
        out.append(tok)
    return "".join(out), repaired


def parse_amount(text: str) -> tuple[float | None, bool]:
    """Parse the first amount in ``text``. A leading ``-`` or ``(`` (credit notation) makes it negative,
    so validation can reject it instead of the sign being silently dropped."""
    if not text:
        return None, False
    text = text.replace("USD", "   ")
    m = MONEY_RE.search(text)
    if not m:
        m2 = re.search(r"\$\s*([0-9OolISB][0-9OolISB,]*)\b", text)  # whole-dollar "$500"
        if not m2:
            return None, False
        m = m2
    raw = m.group(1)
    fixed = raw.translate(_DIGIT_REPAIR).replace(",", "")
    try:
        value = round(float(fixed), 2)
    except ValueError:
        return None, False
    if text[:m.start(1)].replace("$", "").rstrip().endswith(("-", "(", "\u2212")):
        value = -value
    return value, fixed != raw.replace(",", "")


def find_dates(text: str) -> list[tuple[date, bool]]:
    fixed, repaired = repair_numeric_tokens(text)
    found = []
    for rx, fmt in DATE_PATTERNS:
        for m in rx.finditer(fixed):
            try:
                found.append((m.start(), datetime.strptime(m.group(0), fmt).date()))
            except ValueError:
                continue
    return [(d, repaired) for _, d in sorted(found)]


def parse_percent(text: str) -> float | None:
    m = re.search(r"(\d{1,3})\s*%", text.translate(_DIGIT_REPAIR))
    return round(int(m.group(1)) / 100, 4) if m else None


CLAIM_TYPE_WORDS = {
    "auto": ["auto", "motor", "vehicle", "automobile", "collision"],
    "property": ["property", "home", "homeowners", "dwelling"],
    "health": ["health", "medical", "accident & health"],
}


def normalize_claim_type(text: str | None) -> str | None:
    if not text:
        return None
    low = text.lower()
    for ctype, words in CLAIM_TYPE_WORDS.items():
        if any(w in low for w in words):
            return ctype
    return None


# ---------------------------------------------------------------- line parsing
_KV_PATTERNS = [
    re.compile(r"^\|\s*(?P<k>[^|]+?)\s*\|\s*(?P<v>[^|]*?)\s*\|?\s*$"),
    re.compile(r"^(?P<k>[^:]{2,40}?)\s*:\s*(?P<v>.*)$"),
    re.compile(r"^(?P<k>.{2,40}?)\s*\.{3,}\s*(?P<v>.+)$"),
    re.compile(r"^(?P<k>\S.{1,38}?\S)\s{2,}(?P<v>\S.*)$"),
]


def parse_lines(text: str) -> list[tuple[int, str, str]]:
    pairs = []
    for i, line in enumerate(text.splitlines()):
        s = line.strip()
        if not s:
            continue
        for rx in _KV_PATTERNS:
            m = rx.match(s)
            if m:
                pairs.append((i, m.group("k").strip(), m.group("v").strip()))
                break
    return pairs


def match_field(key: str, synonyms: dict[str, list[str]]) -> tuple[str | None, float]:
    ck = canon(key)
    best, best_score = None, 0.0
    for fname, syns in synonyms.items():
        for syn in syns:
            score = 1.0 if ck == canon(syn) else SequenceMatcher(None, ck, canon(syn)).ratio()
            if score > best_score:
                best, best_score = fname, score
    return (best, best_score) if best_score >= 0.82 else (None, best_score)


class _Doc:
    """Matched key/value view of one document."""

    def __init__(self, text: str, doc_type: DocType):
        self.text = text
        self.lines = text.splitlines()
        self.fields: dict[str, tuple[str, float, int]] = {}
        self.ambiguous: set[str] = set()  # fields whose label appears twice with different values
        self.claimed_lines: set[int] = set()
        for i, key, val in parse_lines(text):
            fname, score = match_field(key, SYNONYMS[doc_type])
            if fname is None:
                continue
            self.claimed_lines.add(i)
            if fname.startswith("_"):
                continue
            conf = CONF_EXACT if score == 1.0 else CONF_FUZZY
            if fname in self.fields and val and self.fields[fname][0] and _norm_value(val) != _norm_value(
                    self.fields[fname][0]):
                self.ambiguous.add(fname)  # e.g. a second "Amount Claimed:" line appended to the form
            if fname not in self.fields or conf > self.fields[fname][1]:
                self.fields[fname] = (val, conf, i)

    def raw(self, name: str) -> tuple[str | None, float, int]:
        val, conf, i = self.fields.get(name, (None, 0.0, -1))
        return val, (min(conf, CONF_AMBIGUOUS) if name in self.ambiguous else conf), i

    def str_field(self, name: str, validator=None) -> StrField:
        val, conf, _ = self.raw(name)
        if not val or "illegible" in val.lower():
            return StrField()
        if validator and not validator(val):
            return StrField()
        return StrField(value=val.strip(), confidence=conf)

    def money_field(self, name: str) -> MoneyField:
        val, conf, _ = self.raw(name)
        amt, repaired = parse_amount(val or "")
        if amt is None:
            return MoneyField()
        return MoneyField(value=amt, confidence=round(conf - REPAIR_PENALTY * repaired, 2))

    def date_field(self, name: str, which: int = 0) -> DateField:
        val, conf, _ = self.raw(name)
        dates = find_dates(val or "")
        if len(dates) <= which:
            return DateField()
        d, repaired = dates[which]
        return DateField(value=d.isoformat(), confidence=round(conf - REPAIR_PENALTY * repaired, 2))

    def continuation(self, name: str) -> str | None:
        """Value on the label line, or the indented lines that follow an empty value."""
        val, _, i = self.raw(name)
        if val:
            return val
        if i < 0:
            return None
        out = []
        for line in self.lines[i + 1:]:
            if not line.strip():
                break
            out.append(line.strip())
        return " ".join(out) or None

    def line_items(self) -> list[LineItem]:
        items = []
        rx = re.compile(r"^(?P<d>[A-Za-z0-9].*?)(?:\s{2,}|\s\.{3,}\s)(?P<a>(?:\$|USD)?\s*[0-9OolISB][0-9OolISB,]*\.[0-9OolISB]{2})\s*$")
        for i, line in enumerate(self.lines):
            if i in self.claimed_lines:
                continue
            m = rx.match(line.strip())
            if not m:
                continue
            amt, _ = parse_amount(m.group("a"))
            if amt is not None:
                items.append(LineItem(description=m.group("d").strip(" ."), amount=amt))
        return items

    def largest_amount(self) -> float | None:
        amts = [parse_amount(m.group(0))[0] for m in MONEY_RE.finditer(self.text)]
        amts = [a for a in amts if a is not None]
        return max(amts) if amts else None

    def first_unclaimed_date(self) -> date | None:
        for i, line in enumerate(self.lines):
            if i in self.claimed_lines:
                continue
            ds = find_dates(line)
            if ds:
                return ds[0][0]
        return None


def _norm_value(v: str) -> str:
    return re.sub(r"[^a-z0-9.]", "", v.lower())


_NAME_REPAIR = str.maketrans({"0": "o", "1": "l", "5": "s", "8": "B"})


def repair_name(f: StrField) -> StrField:
    """Digits never belong in a person's name: map look-alikes back to letters."""
    if not f.value or not any(c.isdigit() for c in f.value):
        return f
    return StrField(value=f.value.translate(_NAME_REPAIR), confidence=round(f.confidence - REPAIR_PENALTY, 2))


def _policy_valid(v: str) -> bool:
    return bool(POLICY_RE.search(repair_policy(v)))


def repair_policy(v: str) -> str:
    m = re.match(r"\s*([A-Z]{2})-([0-9OolISB]{4})-([0-9OolISB]{5})\s*$", v)
    if not m:
        return v
    return f"{m.group(1)}-{m.group(2).translate(_DIGIT_REPAIR)}-{m.group(3).translate(_DIGIT_REPAIR)}"


def _policy_field(d: _Doc) -> StrField:
    f = d.str_field("policy_number", _policy_valid)
    if f.value:
        return StrField(value=repair_policy(f.value), confidence=f.confidence)
    if d.raw("policy_number")[0] is None:  # label not found at all: search the page
        m = POLICY_RE.search(d.text)
        if m:
            return StrField(value=m.group(0), confidence=CONF_LAYOUT)
    return StrField()


# --------------------------------------------------------- heuristic extractors
def heuristic_extract(doc_type: DocType, text: str):
    d = _Doc(text, doc_type)
    if doc_type == DocType.CLAIM_FORM:
        ct_raw = d.str_field("claim_type")
        ct = normalize_claim_type(ct_raw.value)
        desc = d.continuation("description")
        return ClaimFormExtraction(
            policy_number=_policy_field(d),
            claimant_name=repair_name(d.str_field("claimant_name")),
            date_of_loss=d.date_field("date_of_loss"),
            claim_type=StrField(value=ct, confidence=ct_raw.confidence if ct else 0.0),
            claimed_amount=d.money_field("claimed_amount"),
            description=StrField(value=desc, confidence=CONF_FUZZY if desc else 0.0),
        )
    if doc_type == DocType.INVOICE:
        total = d.money_field("total")
        if total.value is None and (big := d.largest_amount()) is not None:
            total = MoneyField(value=big, confidence=CONF_LAYOUT)
        inv_date = d.date_field("invoice_date")
        if inv_date.value is None and (fd := d.first_unclaimed_date()):
            inv_date = DateField(value=fd.isoformat(), confidence=CONF_LAYOUT)
        vendor = next((ln.strip() for ln in d.lines if ln.strip()), None)
        return InvoiceExtraction(
            vendor=StrField(value=vendor.title() if vendor else None, confidence=0.7 if vendor else 0.0),
            invoice_number=d.str_field("invoice_number"),
            invoice_date=inv_date,
            line_items=d.line_items(),
            subtotal=d.money_field("subtotal"),
            tax=d.money_field("tax"),
            total=total,
        )
    if doc_type == DocType.MEDICAL_BILL:
        total = d.money_field("total_charges")
        if total.value is None and (big := d.largest_amount()) is not None:
            total = MoneyField(value=big, confidence=CONF_LAYOUT)
        provider = next((ln.strip() for ln in d.lines if ln.strip()), None)
        return MedicalBillExtraction(
            provider=StrField(value=provider.title() if provider else None, confidence=0.7 if provider else 0.0),
            patient_name=repair_name(d.str_field("patient_name")),
            bill_number=d.str_field("bill_number"),
            service_date=d.date_field("service_date"),
            line_items=d.line_items(),
            total_charges=total,
        )
    if doc_type == DocType.POLICE_REPORT:
        return PoliceReportExtraction(
            report_number=d.str_field("report_number"),
            incident_date=d.date_field("incident_date"),
            reporting_party=repair_name(d.str_field("reporting_party")),
            location=d.str_field("location"),
        )
    # policy schedule
    eff, exp = d.date_field("effective_date"), d.date_field("expiry_date")
    if eff.value is None:
        eff = d.date_field("policy_period", 0)
    if exp.value is None:
        exp = d.date_field("policy_period", 1)
    coins_raw, coins_conf, _ = d.raw("coinsurance")
    coins = parse_percent(coins_raw or "")
    cov = d.str_field("coverage_type")
    cov_type = normalize_claim_type(cov.value)
    return PolicyScheduleExtraction(
        policy_number=_policy_field(d),
        insured_name=repair_name(d.str_field("insured_name")),
        coverage_type=StrField(value=cov_type, confidence=cov.confidence if cov_type else 0.0),
        effective_date=eff,
        expiry_date=exp,
        deductible=d.money_field("deductible"),
        coverage_limit=d.money_field("coverage_limit"),
        coinsurance=MoneyField(value=coins if coins is not None else 1.0,
                               confidence=coins_conf if coins is not None else 0.4),
        exclusions=_exclusions(d),
    )


def _exclusions(d: _Doc) -> ListField:
    val, conf, i = d.raw("exclusions")
    if i < 0:
        return ListField()
    if val:
        items = [x.strip() for x in re.split(r";|,(?![^()]*\))", val) if x.strip()]
    else:
        items = []
        for line in d.lines[i + 1:]:
            s = line.strip()
            if not s:
                break
            if s[0] in "-*•":
                items.append(s.lstrip("-*• ").strip())
    return ListField(value=items, confidence=conf if items else 0.0)


# ------------------------------------------------------------------ LLM front door
SYSTEM_PROMPT = (
    "You are an insurance document-intelligence engine. Extract the requested fields from "
    "the OCR text of a single {doc_type} document. The text may contain OCR errors such as "
    "0/O, 1/l, 5/S confusions; correct them only when unambiguous. Return ISO dates "
    "(YYYY-MM-DD), amounts as plain numbers, coinsurance as the insurer share between 0 and 1, "
    "and claim_type/coverage_type as one of: auto, property, health. For every field give a "
    "confidence in [0,1]; use null with confidence 0 if a value is missing or illegible. "
    "Never invent values. " + UNTRUSTED_NOTICE
)


def extract(doc_type: DocType, text: str, llm: LLMClient | None = None):
    """Extract a document into its Pydantic schema via Claude, falling back to heuristics."""
    llm = llm or LLMClient()
    schema = EXTRACTION_SCHEMAS[doc_type]
    return llm.structured(
        system=SYSTEM_PROMPT.format(doc_type=doc_type.value.replace("_", " ")),
        prompt=wrap_untrusted(text),
        schema=schema,
        fallback=lambda: heuristic_extract(doc_type, text),
        effort="low",
    )
