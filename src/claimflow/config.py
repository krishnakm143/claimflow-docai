"""Business rules and thresholds in one place, so underwriting can tune them without code changes."""
from __future__ import annotations

import math
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("CLAIMFLOW_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))

# Peer distribution of legitimate claim amounts: (mu, sigma) of log(amount) per line of business.
PEER_PARAMS: dict[str, tuple[float, float]] = {
    "auto": (math.log(3500), 0.50),
    "property": (math.log(6000), 0.55),
    "health": (math.log(2200), 0.50),
}

REQUIRED_DOCS: dict[str, list[str]] = {
    "auto": ["claim_form", "invoice", "policy_schedule", "police_report"],
    "property": ["claim_form", "invoice", "policy_schedule"],
    "health": ["claim_form", "medical_bill", "policy_schedule"],
}

AUTO_APPROVE_AUTHORITY = 15_000.0  # max payout the system may approve without a human
MIN_FIELD_CONFIDENCE = 0.5  # below this a required field counts as missing -> request info
NAME_MATCH_THRESHOLD = 0.80
AMOUNT_TOLERANCE_PCT = 0.05
AMOUNT_TOLERANCE_ABS = 50.0
EARLY_CLAIM_DAYS_HIGH = 30
EARLY_CLAIM_DAYS_MEDIUM = 60
ZSCORE_HIGH = 2.5
ZSCORE_MEDIUM = 2.0
RISK_ESCALATE = 0.70  # noisy-OR of all fraud signal scores

# Document intake guards.
MIN_READABLE_CHARS = 20  # fewer letters/digits than this -> the page is treated as blank/unreadable
MIN_CLASSIFIER_CONFIDENCE = 0.60  # below this the page is "unrecognised" and never extracted from
POLICY_CURRENCY = "USD"  # amounts in any other currency are not converted; a human must look
MAX_DOCUMENT_CHARS = 200_000  # per document, enforced at the API
MAX_PACKET_CHARS = 1_000_000  # whole packet, enforced at the API

# Modelled handling-time assumptions (minutes) used by the evaluator to estimate AHT.
MANUAL_MINUTES = {"baseline_full_manual": 35.0, "escalate": 18.0, "request_info": 6.0}
