"""Deterministic synthetic claim-packet generator.

Produces realistic, *noisy* semi-structured documents (claim forms, repair/contractor
invoices, medical bills, police reports, policy schedules) with gold labels for every
extracted field, the expected routing decision and the expected payout. All people,
carriers, vendors and policy numbers are fictional.

Each packet is built around one scenario so the evaluator can attribute errors:
clean claims, coverage-capped claims, missing documents, illegible fields, name
mismatches, losses outside the policy period, amount mismatches, duplicate invoices,
inflated amounts, claims filed right after inception, excluded perils and claims above
the auto-approval authority.
"""
from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

from .config import AUTO_APPROVE_AUTHORITY, PEER_PARAMS
from .fraud import invoice_fingerprint

CARRIER = "HARBORLINE MUTUAL INSURANCE CO."

FIRST = ["Maya", "Daniel", "Priya", "Marcus", "Elena", "Tomas", "Aisha", "Grace", "Ravi", "Lucas",
         "Nora", "Omar", "Hannah", "Victor", "Leah", "Samuel", "Ines", "Kenji", "Clara", "Mateo",
         "Zara", "Felix", "Amara", "Jonah", "Sofia", "Arjun", "Ruth", "Diego", "Yara", "Ethan"]
LAST = ["Okafor", "Lindqvist", "Ramanathan", "Delacroix", "Whitfield", "Novak", "Castellano",
        "Brennan", "Haddad", "Kowalski", "Fairbanks", "Ishikawa", "Moreau", "Albright", "Quintero",
        "Petrov", "Achebe", "Sorensen", "Varga", "Montague", "Takahashi", "Oyelaran", "Halvorsen",
        "Esposito", "Marchetti", "Abernathy", "Nakamura", "Feldman", "Ashworth", "Ruiz"]
STREETS = ["Elm St & 5th Ave", "Harbor Blvd near Pier 9", "Route 22 mile marker 14",
           "Maple Ave & Grant St", "Westfield Mall parking lot", "Oak Ridge Rd", "Lakeview Dr & 3rd St"]

VENDORS = {
    "auto": ["Riverside Collision & Paint", "Keystone Auto Body", "Northgate Motor Works",
             "Bayview Collision Center"],
    "property": ["Summit Restoration LLC", "Oakline Roofing & Exteriors", "BrightPath Plumbing",
                 "Cedar & Stone Builders"],
    "health": ["St. Brigid Community Hospital", "Lakeshore Medical Group", "Pinecrest Urgent Care",
               "Valley Orthopedic Associates"],
}
POLICE = ["Metro City Police Department", "Fairview County Sheriff's Office",
          "Westbrook Police Department"]

ITEMS = {
    "auto": ["Rear bumper cover - replace", "Front bumper reinforcement", "Headlamp assembly LH",
             "Quarter panel repair", "Paint & materials", "Body labor 6.5 hrs @ $95/hr",
             "Frame straightening", "Windshield replacement", "Wheel alignment",
             "Diagnostic scan", "Door shell R/F replace"],
    "property": ["Water extraction & drying", "Drywall removal and replacement",
                 "Roof shingle replacement (12 sq)", "Interior painting", "Hardwood floor repair",
                 "Debris removal", "Window replacement", "Emergency board-up",
                 "Electrical inspection"],
    "health": ["99284 Emergency dept visit, high complexity", "72100 X-ray lumbar spine",
               "70450 CT head w/o contrast", "29125 Splint application",
               "12002 Laceration repair 2.6-7.5cm", "97110 Therapeutic exercise 15 min",
               "J1100 Dexamethasone injection", "80053 Comprehensive metabolic panel",
               "73610 X-ray ankle complete"],
}

DESCRIPTIONS = {
    "auto": [
        "Vehicle was rear-ended while stopped at a red light on {street}. Rear bumper and trunk lid damaged.",
        "Another driver ran a stop sign at {street} and struck the front of the insured vehicle.",
        "Sideswiped by a passing van at {street}; driver-side doors and mirror damaged.",
        "Hit a deer on {street} at dusk; hood, grille and headlamp damaged.",
    ],
    "property": [
        "Burst supply line under the kitchen sink caused water damage to cabinets and hardwood floor.",
        "Wind storm tore shingles from the roof; rain entered the attic and stained the ceiling.",
        "Kitchen grease fire damaged range hood and cabinets; smoke damage in adjacent rooms.",
        "Burglary through rear window; window frame broken and back door lock damaged.",
    ],
    "health": [
        "Slipped on ice outside home and injured lower back; treated in emergency department.",
        "Fell from ladder while cleaning gutters; ankle sprain treated with X-ray and splint.",
        "Deep cut to left hand while cooking; laceration repaired at urgent care.",
        "Passenger in a car accident; head CT performed and released same day.",
    ],
}
EXCLUDED_DESCRIPTIONS = {
    "auto": "Damage occurred during an amateur track day racing event at Thunder Ridge raceway; "
            "front splitter and radiator destroyed.",
    "property": "Heavy rain caused flood water to rise into the finished basement; drywall and "
                "carpet saturated.",
    "health": "Elective cosmetic rhinoplasty and follow-up consultation.",
}
EXCLUSIONS = {
    "auto": ["Racing or speed contests", "Wear and tear", "Commercial or rideshare use",
             "Intentional damage"],
    "property": ["Flood and surface water", "Mold or fungus", "Wear and tear", "Earth movement"],
    "health": ["Cosmetic procedures", "Experimental or investigational treatment",
               "Self-inflicted injury"],
}
POLICY_PREFIX = {"auto": "PA", "property": "HO", "health": "HL"}
COVERAGE_TEXT = {"auto": ["Personal Auto - Collision", "Motor Vehicle Physical Damage"],
                 "property": ["Homeowners HO-3 Dwelling", "Home - Property Damage"],
                 "health": ["Accident & Health Medical Expense", "Medical - Accident Plan"]}
CLAIM_TYPE_TEXT = {"auto": ["Auto", "Motor", "Vehicle"], "property": ["Property", "Homeowners"],
                   "health": ["Health", "Medical"]}

SCENARIOS: list[tuple[str, int, str]] = [
    # (scenario, count, gold route)
    ("clean", 18, "auto_approve"),
    ("coverage_cap", 3, "auto_approve"),
    ("missing_document", 3, "request_info"),
    ("illegible_field", 2, "request_info"),
    ("name_mismatch", 2, "escalate"),
    ("outside_policy_period", 2, "escalate"),
    ("amount_mismatch", 2, "escalate"),
    ("duplicate_invoice", 2, "escalate"),
    ("inflated_amount", 2, "escalate"),
    ("early_claim", 1, "escalate"),
    ("excluded_peril", 2, "escalate"),
    ("above_authority", 1, "escalate"),
]

# --------------------------------------------------------------------------- noise
_LABEL_SUBS = {"o": "0", "O": "0", "l": "1", "I": "1", "i": "1", "S": "5", "s": "5", "B": "8",
               "e": "c", "m": "rn"}
_DIGIT_SUBS = {"0": "O", "1": "l", "5": "S", "8": "B"}


def ocr_noise(text: str, rng: random.Random, rate: float) -> str:
    out = []
    for ch in text:
        if ch in _LABEL_SUBS and rng.random() < rate:
            out.append(_LABEL_SUBS[ch])
        else:
            out.append(ch)
    return "".join(out)


def digit_noise(text: str, rng: random.Random, p: float) -> str:
    """With probability p, swap one digit for a look-alike letter (repairable by the extractor)."""
    if rng.random() >= p:
        return text
    idx = [i for i, c in enumerate(text) if c in _DIGIT_SUBS]
    if not idx:
        return text
    i = rng.choice(idx)
    return text[:i] + _DIGIT_SUBS[text[i]] + text[i + 1:]


def name_noise(name: str, rng: random.Random, p: float = 0.1) -> str:
    """Occasionally corrupt a printed name (m->rn, l->1, e->c): not repairable without context."""
    if rng.random() >= p:
        return name
    for a, b in (("m", "rn"), ("l", "1"), ("e", "c"), ("o", "0")):
        if a in name:
            return name.replace(a, b, 1)
    return name


def money(x: float, style: int = 0) -> str:
    if style == 1:
        return f"USD {x:.2f}"
    if style == 2:
        return f"{x:,.2f}"
    return f"${x:,.2f}"


def fmt_date(d: date, style: int) -> str:
    return [d.strftime("%m/%d/%Y"), d.isoformat(), d.strftime("%B %d, %Y").replace(" 0", " "),
            d.strftime("%d-%b-%Y")][style % 4]


@dataclass
class Person:
    first: str
    middle: str
    last: str

    def render(self, style: str) -> str:
        return {
            "full": f"{self.first} {self.middle}. {self.last}",
            "plain": f"{self.first} {self.last}",
            "last_first_upper": f"{self.last.upper()}, {self.first.upper()}",
            "last_first": f"{self.last}, {self.first}",
            "initial": f"{self.first[0]}. {self.last}",
        }[style]


@dataclass
class Doc:
    doc_type: str
    lines: list[str] = field(default_factory=list)
    gold: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(self.lines) + "\n"


class _Renderer:
    """Builds document lines with label OCR noise, separator variety and junk lines."""

    def __init__(self, rng: random.Random, scale: float = 1.0):
        self.rng = rng
        self.scale = scale  # global noise multiplier (1.0 = default, 2.5 = stress test)
        self.label_noise = 0.09 * scale

    def kv(self, label: str, value: str, layout: int) -> str:
        label = ocr_noise(label, self.rng, self.label_noise)
        if self.rng.random() < 0.03 * (self.scale - 1):  # stress mode: separator lost in the scan
            return f"{label} {value}"
        if layout == 1:
            return f"| {label:<22}| {value} |"
        sep = self.rng.choice([": ", ": ", " : ", ":  "]) if layout == 0 else self.rng.choice(
            ["  ", " ..... ", "    "])
        return f"{label}{sep}{value}"

    def junk(self) -> str:
        return self.rng.choice(["Page 1 of 1", "-- scanned copy --", "F0RM 12-B rev.3",
                                "*** CONFIDENTIAL ***", "", "Fax header: 0417 0932"])


def _split_amount(rng: random.Random, total: float, names: list[str], k: int) -> list[tuple[str, float]]:
    chosen = rng.sample(names, k)
    weights = [rng.uniform(0.5, 2.0) for _ in chosen]
    s = sum(weights)
    amounts = [round(total * w / s, 2) for w in weights]
    amounts[-1] = round(total - sum(amounts[:-1]), 2)
    return list(zip(chosen, amounts, strict=True))


# ------------------------------------------------------------------ document builders
def claim_form(r: _Renderer, claim_id: str, policy_no: str | None, person: Person, loss: date | None,
               ctype: str, amount: float, desc: str, layout: int, smudge: str | None = None) -> Doc:
    rng = r.rng
    name = person.render(rng.choice(["full", "plain"]))
    ds = rng.randrange(4)
    pol_txt = policy_no if smudge != "policy_number" else policy_no[:5] + "##" + "-4??" + policy_no[-2:]
    loss_txt = fmt_date(loss, ds) if smudge != "date_of_loss" else "[illegible]"
    ctype_txt = rng.choice(CLAIM_TYPE_TEXT[ctype])
    amt_txt = digit_noise(money(amount, rng.randrange(3)), rng, 0.15 * r.scale)
    d = Doc("claim_form")
    if layout == 0:
        d.lines = [f"{CARRIER} - FIRST NOTICE OF LOSS", r.junk(), "",
                   r.kv("Claim Reference", claim_id, 0),
                   r.kv("Policy Number", pol_txt, 0),
                   r.kv("Claimant Name", name_noise(name, rng, 0.1 * r.scale), 0),
                   r.kv("Date of Loss", loss_txt, 0),
                   r.kv("Type of Claim", ctype_txt, 0),
                   r.kv("Amount Claimed", amt_txt, 0),
                   "Description of Loss:", "  " + ocr_noise(desc, rng, 0.015 * r.scale), "",
                   "I certify the above is true and complete.",
                   "Signature: ____________________"]
    else:
        d.lines = [f"{CARRIER}", "CLAIM FORM / PROOF OF LOSS", r.junk(),
                   r.kv("Policy No.", pol_txt, 1),
                   r.kv("Insured / Claimant", name_noise(name, rng, 0.1 * r.scale), 1),
                   r.kv("Loss Date", loss_txt, 1),
                   r.kv("Line of Business", ctype_txt, 1),
                   r.kv("Total Claimed", amt_txt, 1),
                   r.kv("Our Ref", claim_id, 1), "",
                   "Narrative: " + ocr_noise(desc, rng, 0.015 * r.scale), "",
                   "Claimant signature on file."]
    d.gold = {"policy_number": None if smudge == "policy_number" else policy_no,
              "claimant_name": name,
              "date_of_loss": None if smudge == "date_of_loss" else loss.isoformat(),
              "claim_type": ctype, "claimed_amount": round(amount, 2)}
    return d


def invoice(r: _Renderer, ctype: str, vendor: str, inv_no: str, inv_date: date, customer: str,
            items: list[tuple[str, float]], tax_rate: float, layout: int) -> Doc:
    rng = r.rng
    subtotal = round(sum(a for _, a in items), 2)
    tax = round(subtotal * tax_rate, 2)
    total = round(subtotal + tax, 2)
    title = "REPAIR ESTIMATE / INVOICE" if ctype == "auto" else "CONTRACTOR INVOICE"
    ds = rng.randrange(4)
    d = Doc("invoice")
    head = [vendor.upper(), title, r.junk(),
            r.kv("Invoice #" if layout == 0 else "Invoice No", inv_no, 0),
            r.kv("Date" if layout == 0 else "Invoice Date", fmt_date(inv_date, ds), 0),
            r.kv("Customer" if layout == 0 else "Bill To", customer, 0)]
    if ctype == "auto":
        head.append(r.kv("Vehicle", rng.choice(["2019 Honda Civic", "2021 Toyota RAV4",
                                                "2017 Ford Escape", "2020 Mazda 3"]), 0))
    else:
        head.append(r.kv("Job Site", f"{rng.randint(10, 990)} {rng.choice(['Birch', 'Cedar', 'Willow'])} Lane", 0))
    head += ["", f"{'Description':<40}Amount" if layout == 0 else "ITEM / SERVICE"]
    body = []
    for desc, amt in items:
        amt_s = digit_noise(money(amt, 0 if layout == 0 else 2), rng, 0.06 * r.scale)
        body.append(f"{desc:<40}{amt_s}" if layout == 0 else f"{desc} {'.' * max(3, 38 - len(desc))} {amt_s}")
    foot = ["-" * 48,
            r.kv("Subtotal", money(subtotal), 2),
            r.kv(f"Sales Tax ({tax_rate * 100:.1f}%)" if layout == 0 else "Tax", money(tax), 2),
            r.kv("TOTAL DUE" if layout == 0 else "Grand Total", digit_noise(money(total), rng, 0.1 * r.scale), 2),
            "", "Thank you for your business. Payment due within 30 days."]
    d.lines = head + body + foot
    d.gold = {"vendor": vendor, "invoice_number": inv_no, "invoice_date": inv_date.isoformat(),
              "subtotal": subtotal, "tax": tax, "total": total}
    return d


def medical_bill(r: _Renderer, provider: str, bill_no: str, svc: date, patient: str,
                 items: list[tuple[str, float]], layout: int) -> Doc:
    rng = r.rng
    total = round(sum(a for _, a in items), 2)
    d = Doc("medical_bill")
    lines = [provider.upper(), "PATIENT STATEMENT - ITEMIZED BILL", r.junk(),
             r.kv("Account / Bill No" if layout == 0 else "Statement #", bill_no, 0),
             r.kv("Patient" if layout == 0 else "Patient Name", name_noise(patient, rng, 0.1 * r.scale), 0),
             r.kv("Date of Service" if layout == 0 else "Service Date", fmt_date(svc, rng.randrange(4)), 0),
             r.kv("Insurance", CARRIER.title(), 0), "",
             f"{'CPT  Description':<46}Charge"]
    for desc, amt in items:
        lines.append(f"{desc:<46}{digit_noise(money(amt), rng, 0.06 * r.scale)}")
    lines += ["-" * 52, r.kv("Total Charges" if layout == 0 else "Amount Due", money(total), 2),
              "", "Questions about this bill? Contact patient financial services."]
    d.lines = lines
    d.gold = {"provider": provider, "patient_name": patient, "bill_number": bill_no,
              "service_date": svc.isoformat(), "total_charges": total}
    return d


def police_report(r: _Renderer, dept: str, report_no: str, incident: date, party: str,
                  location: str, desc: str, layout: int) -> Doc:
    rng = r.rng
    d = Doc("police_report")
    d.lines = [dept.upper(), "INCIDENT / COLLISION REPORT" if layout == 0 else "OFFICIAL INCIDENT REPORT",
               r.junk(),
               r.kv("Report No" if layout == 0 else "Case Number", report_no, layout),
               r.kv("Date of Incident" if layout == 0 else "Incident Date", fmt_date(incident, rng.randrange(4)), layout),
               r.kv("Location", location, layout),
               r.kv("Reporting Party" if layout == 0 else "Complainant", name_noise(party, rng, 0.1 * r.scale), layout),
               r.kv("Officer", f"Ofc. {rng.choice(LAST)} #{rng.randint(1000, 9999)}", layout), "",
               "Officer narrative: " + ocr_noise(desc, rng, 0.02 * r.scale),
               "Citation issued: " + rng.choice(["Yes", "No", "Pending"])]
    d.gold = {"report_number": report_no, "incident_date": incident.isoformat(),
              "reporting_party": party, "location": location}
    return d


def policy_schedule(r: _Renderer, policy_no: str, insured: str, ctype: str, eff: date, exp: date,
                    deductible: float, limit: float, coins: float, layout: int) -> Doc:
    rng = r.rng
    cov = rng.choice(COVERAGE_TEXT[ctype])
    ds = rng.randrange(4)
    excl = EXCLUSIONS[ctype]
    d = Doc("policy_schedule")
    if layout == 0:
        d.lines = [f"{CARRIER}", "POLICY SCHEDULE / DECLARATIONS PAGE", r.junk(),
                   r.kv("Policy Number", policy_no, 0),
                   r.kv("Named Insured", insured, 0),
                   r.kv("Coverage", cov, 0),
                   r.kv("Policy Period", f"{fmt_date(eff, ds)} to {fmt_date(exp, ds)}", 0),
                   r.kv("Deductible", money(deductible), 0),
                   r.kv("Limit of Liability", money(limit), 0),
                   r.kv("Coinsurance", f"{coins * 100:.0f}%", 0), "",
                   "Exclusions:"] + [f" - {e}" for e in excl] + ["", "This schedule forms part of your policy."]
    else:
        d.lines = [f"{CARRIER}", "DECLARATIONS", r.junk(),
                   r.kv("Policy No.", policy_no, 1),
                   r.kv("Insured", insured, 1),
                   r.kv("Line / Coverage", cov, 1),
                   r.kv("Effective Date", fmt_date(eff, ds), 1),
                   r.kv("Expiration Date", fmt_date(exp, ds), 1),
                   r.kv("Deductible (per claim)", money(deductible), 1),
                   r.kv("Coverage Limit", money(limit), 1),
                   r.kv("Insurer Share", f"{coins * 100:.0f}%", 1), "",
                   "Exclusions: " + "; ".join(excl)]
    d.gold = {"policy_number": policy_no, "insured_name": insured, "coverage_type": ctype,
              "effective_date": eff.isoformat(), "expiry_date": exp.isoformat(),
              "deductible": deductible, "coverage_limit": limit, "coinsurance": coins,
              "exclusions": excl}
    return d


# ------------------------------------------------------------------------ packets
def gold_payout(documented: float, deductible: float, coins: float, limit: float) -> float:
    return round(min(max(documented - deductible, 0.0) * coins, limit), 2)


def _peer_amount(rng: random.Random, ctype: str, z_lo: float, z_hi: float) -> float:
    mu, sigma = PEER_PARAMS[ctype]
    return round(math.exp(mu + sigma * rng.uniform(z_lo, z_hi)), 2)


def _make_reference_invoices(rng: random.Random, n: int = 30) -> list[dict]:
    refs = []
    for i in range(n):
        ctype = rng.choice(["auto", "property"])
        target = _peer_amount(rng, ctype, -1.0, 1.0)
        tax_rate = rng.choice([0.06, 0.07, 0.08])
        sub = round(target / (1 + tax_rate), 2)
        items = _split_amount(rng, sub, ITEMS[ctype], rng.randint(3, 5))
        subtotal = round(sum(a for _, a in items), 2)
        total = round(subtotal + round(subtotal * tax_rate, 2), 2)
        vendor = rng.choice(VENDORS[ctype])
        refs.append({"ref_claim": f"HIST-{2025}-{1000 + i}", "claim_type": ctype, "vendor": vendor,
                     "items": items, "tax_rate": tax_rate, "total": total,
                     "fingerprint": invoice_fingerprint(vendor, [a for _, a in items], total)})
    return refs


def build_packet(idx: int, scenario: str, rng: random.Random, refs: list[dict],
                 noise: float = 1.0) -> tuple[list[Doc], dict]:
    claim_id = f"CLM-{idx:03d}"
    r = _Renderer(rng, noise)
    ctype = ["auto", "property", "health"][idx % 3]
    if scenario == "duplicate_invoice":
        ctype = refs[idx % len(refs)]["claim_type"]
    person = Person(rng.choice(FIRST), rng.choice("ABCDEFGHJKLMNPRSTW"), rng.choice(LAST))
    policy_no = f"{POLICY_PREFIX[ctype]}-{rng.choice([2025, 2026])}-{rng.randint(10000, 99999)}"
    eff = date(2025, 6, 1) + timedelta(days=rng.randint(0, 240))
    exp = eff + timedelta(days=364)
    deductible = float(rng.choice({"auto": [500, 1000], "property": [1000, 2500], "health": [250, 500]}[ctype]))
    limit = float(rng.choice({"auto": [25000, 50000], "property": [100000, 150000],
                              "health": [10000, 25000]}[ctype]))
    coins = 0.8 if ctype == "health" else 1.0

    loss = eff + timedelta(days=rng.randint(60, 280))
    documented = _peer_amount(rng, ctype, -1.3, 1.3)
    desc = rng.choice(DESCRIPTIONS[ctype]).format(street=rng.choice(STREETS))
    insured = person
    smudge = None
    drop: str | None = None
    claimed_factor = 1.0
    dup_ref = None

    if scenario == "coverage_cap":
        limit = float(max(100.0, round((documented - deductible) * coins * rng.uniform(0.45, 0.75), -2)))
    elif scenario == "missing_document":
        drop = {"auto": rng.choice(["invoice", "police_report"]), "property": "invoice",
                "health": "medical_bill"}[ctype]
    elif scenario == "illegible_field":
        smudge = rng.choice(["policy_number", "date_of_loss"])
    elif scenario == "name_mismatch":
        insured = Person(rng.choice([f for f in FIRST if f != person.first]), "Q",
                         rng.choice([n for n in LAST if n != person.last]))
    elif scenario == "outside_policy_period":
        loss = eff - timedelta(days=rng.randint(10, 45))  # loss pre-dates inception
    elif scenario == "amount_mismatch":
        claimed_factor = rng.uniform(1.25, 1.45)
    elif scenario == "duplicate_invoice":
        dup_ref = refs[idx % len(refs)]
    elif scenario == "inflated_amount":
        documented = _peer_amount(rng, ctype, 3.2, 3.8)
    elif scenario == "early_claim":
        loss = eff + timedelta(days=rng.randint(3, 15))
    elif scenario == "excluded_peril":
        desc = EXCLUDED_DESCRIPTIONS[ctype]
    elif scenario == "above_authority":
        documented = round((AUTO_APPROVE_AUTHORITY / coins + deductible) * rng.uniform(1.2, 1.35), 2)
        limit = max(limit, 50000.0)

    docs: list[Doc] = []
    inv_date = loss + timedelta(days=rng.randint(2, 12))
    customer_style = rng.choice(["plain", "initial"])
    if ctype in ("auto", "property"):
        if dup_ref:
            items, tax_rate, vendor = dup_ref["items"], dup_ref["tax_rate"], dup_ref["vendor"]
        else:
            tax_rate = rng.choice([0.06, 0.07, 0.08])
            items = _split_amount(rng, round(documented / (1 + tax_rate), 2), ITEMS[ctype], rng.randint(3, 6))
            vendor = rng.choice(VENDORS[ctype])
        inv = invoice(r, ctype, vendor, f"INV-{rng.randint(10000, 99999)}", inv_date,
                      person.render(customer_style), items, tax_rate, rng.randrange(2))
        documented = inv.gold["total"]
        docs.append(inv)
    else:
        items = _split_amount(rng, documented, ITEMS["health"], rng.randint(2, 5))
        mb = medical_bill(r, rng.choice(VENDORS["health"]), f"MB-{rng.randint(100000, 999999)}",
                          loss + timedelta(days=rng.choice([0, 0, 1])), person.render("last_first"),
                          items, rng.randrange(2))
        documented = mb.gold["total_charges"]
        docs.append(mb)

    claimed = round(documented * claimed_factor, 2)
    docs.insert(0, claim_form(r, claim_id, policy_no, person, loss, ctype, claimed, desc,
                              rng.randrange(2), smudge))
    docs.append(policy_schedule(r, policy_no, insured.render(rng.choice(["last_first_upper", "full"])),
                                ctype, eff, exp, deductible, limit, coins, rng.randrange(2)))
    if ctype == "auto" or (ctype == "property" and "Burglary" in desc):
        docs.append(police_report(r, rng.choice(POLICE), f"RPT-{loss.year % 100}-{rng.randint(100000, 999999)}",
                                  loss, person.render("full"), rng.choice(STREETS), desc, rng.randrange(2)))
    if drop:
        docs = [d for d in docs if d.doc_type != drop]

    payout = gold_payout(documented, deductible, coins, limit)
    route = dict((s, rt) for s, _, rt in SCENARIOS)[scenario]
    gold = {"claim_id": claim_id, "scenario": scenario, "claim_type": ctype, "route": route,
            "expected_payout": payout if route == "auto_approve" else None,
            "documented_amount": documented}
    return docs, gold


def build_dataset(seed: int = 7, noise: float = 1.0) -> list[tuple[list[dict], dict]]:
    """Build all packets in memory: [(documents [{filename, text}], gold)]."""
    rng = random.Random(seed)
    refs = _make_reference_invoices(random.Random(7 + 1000))  # paid-invoice history is fixed
    scenarios = [s for s, n, _ in SCENARIOS for _ in range(n)]
    random.Random(seed + 1).shuffle(scenarios)
    out = []
    for i, scenario in enumerate(scenarios, start=1):
        docs, gold = build_packet(i, scenario, rng, refs, noise)
        order = list(range(len(docs)))
        rng.shuffle(order)  # neutral filenames + shuffled order: the classifier must earn its keep
        files, gold["documents"] = [], {}
        for n, j in enumerate(order, start=1):
            fname = f"doc_{n:02d}.txt"
            files.append({"filename": fname, "text": docs[j].text})
            gold["documents"][fname] = {"doc_type": docs[j].doc_type, "fields": docs[j].gold}
        out.append((files, gold))
    return out


def generate(out_dir: str | Path = "data", seed: int = 7, noise: float = 1.0) -> list[dict]:
    """Write packets to ``out_dir/claims/CLM-xxx`` plus reference data; return gold labels."""
    out = Path(out_dir)
    golds = []
    for files, gold in build_dataset(seed, noise):
        pdir = out / "claims" / gold["claim_id"]
        pdir.mkdir(parents=True, exist_ok=True)
        for old in pdir.glob("*.txt"):
            old.unlink()
        for f in files:
            (pdir / f["filename"]).write_text(f["text"])
        (pdir / "gold.json").write_text(json.dumps(gold, indent=2))
        golds.append(gold)
    ref_dir = out / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    refs = _make_reference_invoices(random.Random(7 + 1000))
    (ref_dir / "paid_invoices.json").write_text(json.dumps(
        [{"ref_claim": x["ref_claim"], "vendor": x["vendor"], "total": x["total"],
          "fingerprint": x["fingerprint"]} for x in refs], indent=2))
    write_history(ref_dir / "claims_history.csv", 7 + 2000)
    return golds


def write_history(path: Path, seed: int, n: int = 600) -> None:
    """Historical (closed, legitimate) claims: the peer distribution for z-scores and the ML detector."""
    rng = random.Random(seed)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["claim_type", "amount", "days_since_policy_start", "n_line_items", "amount_to_limit"])
        for _ in range(n):
            ctype = rng.choice(["auto", "property", "health"])
            mu, sigma = PEER_PARAMS[ctype]
            amount = round(math.exp(rng.gauss(mu, sigma)), 2)
            limit = {"auto": 37500, "property": 125000, "health": 17500}[ctype]
            w.writerow([ctype, amount, rng.randint(20, 360), rng.randint(2, 6), round(amount / limit, 4)])


def training_corpus(n_per_type: int = 60, seed: int = 4242) -> tuple[list[str], list[str]]:
    """Labelled documents for the classifier, drawn from a different seed than the eval packets."""
    rng = random.Random(seed)
    refs = _make_reference_invoices(random.Random(seed + 1))
    texts, labels = [], []
    counts: dict[str, int] = {}
    i = 0
    scen = ["clean", "coverage_cap", "excluded_peril", "amount_mismatch"]
    while min(counts.get(t, 0) for t in
              ["claim_form", "invoice", "medical_bill", "policy_schedule", "police_report"]) < n_per_type:
        i += 1
        docs, _ = build_packet(1000 + i, scen[i % len(scen)], rng, refs)
        for d in docs:
            if counts.get(d.doc_type, 0) < n_per_type:
                texts.append(d.text)
                labels.append(d.doc_type)
                counts[d.doc_type] = counts.get(d.doc_type, 0) + 1
    return texts, labels


if __name__ == "__main__":  # pragma: no cover
    gs = generate()
    print(f"generated {len(gs)} packets")
