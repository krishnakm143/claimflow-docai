"""Typed contracts for every stage of the pipeline.

Extraction schemas double as LLM structured-output schemas, so every model that can be
sent to the model uses ``extra="forbid"`` (strict JSON schema requires it). Every scalar
field carries its own confidence so downstream routing can reason per field, not per doc.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class DocType(str, Enum):
    CLAIM_FORM = "claim_form"
    INVOICE = "invoice"
    MEDICAL_BILL = "medical_bill"
    POLICY_SCHEDULE = "policy_schedule"
    POLICE_REPORT = "police_report"


class ClaimType(str, Enum):
    AUTO = "auto"
    PROPERTY = "property"
    HEALTH = "health"


class Route(str, Enum):
    AUTO_APPROVE = "auto_approve"
    REQUEST_INFO = "request_info"
    ESCALATE = "escalate"


class ClaimStatus(str, Enum):
    PROCESSING = "processing"
    APPROVED = "approved"
    DENIED = "denied"
    AWAITING_INFO = "awaiting_info"
    PENDING_REVIEW = "pending_review"


# --------------------------------------------------------------------------- fields
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StrField(_Strict):
    value: str | None = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class MoneyField(_Strict):
    value: float | None = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class DateField(_Strict):
    value: str | None = Field(None, description="ISO-8601 date, YYYY-MM-DD")
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class ListField(_Strict):
    value: list[str] = Field(default_factory=list)
    confidence: float = Field(0.0, ge=0.0, le=1.0)


class LineItem(_Strict):
    description: str
    amount: float


# ------------------------------------------------------------------ doc extractions
class ClaimFormExtraction(_Strict):
    policy_number: StrField = Field(default_factory=StrField)
    claimant_name: StrField = Field(default_factory=StrField)
    date_of_loss: DateField = Field(default_factory=DateField)
    claim_type: StrField = Field(default_factory=StrField)
    claimed_amount: MoneyField = Field(default_factory=MoneyField)
    description: StrField = Field(default_factory=StrField)


class InvoiceExtraction(_Strict):
    vendor: StrField = Field(default_factory=StrField)
    invoice_number: StrField = Field(default_factory=StrField)
    invoice_date: DateField = Field(default_factory=DateField)
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: MoneyField = Field(default_factory=MoneyField)
    tax: MoneyField = Field(default_factory=MoneyField)
    total: MoneyField = Field(default_factory=MoneyField)


class MedicalBillExtraction(_Strict):
    provider: StrField = Field(default_factory=StrField)
    patient_name: StrField = Field(default_factory=StrField)
    bill_number: StrField = Field(default_factory=StrField)
    service_date: DateField = Field(default_factory=DateField)
    line_items: list[LineItem] = Field(default_factory=list)
    total_charges: MoneyField = Field(default_factory=MoneyField)


class PoliceReportExtraction(_Strict):
    report_number: StrField = Field(default_factory=StrField)
    incident_date: DateField = Field(default_factory=DateField)
    reporting_party: StrField = Field(default_factory=StrField)
    location: StrField = Field(default_factory=StrField)


class PolicyScheduleExtraction(_Strict):
    policy_number: StrField = Field(default_factory=StrField)
    insured_name: StrField = Field(default_factory=StrField)
    coverage_type: StrField = Field(default_factory=StrField)
    effective_date: DateField = Field(default_factory=DateField)
    expiry_date: DateField = Field(default_factory=DateField)
    deductible: MoneyField = Field(default_factory=MoneyField)
    coverage_limit: MoneyField = Field(default_factory=MoneyField)
    coinsurance: MoneyField = Field(default_factory=MoneyField, description="insurer share 0-1")
    exclusions: ListField = Field(default_factory=ListField)


EXTRACTION_SCHEMAS: dict[DocType, type[_Strict]] = {
    DocType.CLAIM_FORM: ClaimFormExtraction,
    DocType.INVOICE: InvoiceExtraction,
    DocType.MEDICAL_BILL: MedicalBillExtraction,
    DocType.POLICE_REPORT: PoliceReportExtraction,
    DocType.POLICY_SCHEDULE: PolicyScheduleExtraction,
}


class ExclusionAssessment(_Strict):
    matched_exclusions: list[str] = Field(default_factory=list)
    rationale: str = ""


# --------------------------------------------------------------- pipeline outputs
class ClassifiedDoc(BaseModel):
    filename: str
    doc_type: DocType
    confidence: float
    text_sha256: str
    # ok | unreadable (blank page) | unrecognised (not one of the 5 types); only "ok" pages are extracted
    status: str = "ok"
    injection_markers: list[str] = Field(default_factory=list)
    currencies: list[str] = Field(default_factory=list)


class Check(BaseModel):
    name: str
    passed: bool
    severity: str = Field(description="info | missing | hard")
    detail: str = ""


class FraudSignal(BaseModel):
    name: str
    score: float = Field(ge=0.0, le=1.0)
    severity: str = Field(description="low | medium | high")
    detail: str = ""


class Payout(BaseModel):
    documented_amount: float
    deductible: float
    coinsurance: float
    coverage_limit: float
    payable: float
    capped_by_limit: bool
    explanation: str


class AuditEvent(BaseModel):
    ts: str
    node: str
    action: str
    detail: dict = Field(default_factory=dict)


class HumanReview(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, str_strip_whitespace=True)

    decision: str = Field(pattern="^(approve|deny|request_info)$")
    reviewer: str = Field("adjuster", min_length=1, max_length=100)
    notes: str = Field("", max_length=2000)
    payout_override: float | None = Field(None, ge=0, le=10_000_000)


class ReviewBrief(_Strict):
    """Adjuster-facing summary attached to an escalation (LLM-written, template fallback)."""

    summary: str
    key_risks: list[str] = Field(default_factory=list)
    recommended_action: str = Field(description="approve | deny | request_info")
