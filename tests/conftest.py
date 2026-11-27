import os
from pathlib import Path

import pytest

os.environ.setdefault("LLM_OFFLINE", "1")  # tests never touch the network

ROOT = Path(__file__).resolve().parents[1]
CLAIMS = ROOT / "data" / "claims"


def packet(claim_id: str) -> Path:
    return CLAIMS / claim_id


def first_with(scenario: str) -> str:
    import json
    for gold in sorted(CLAIMS.glob("CLM-*/gold.json")):
        g = json.loads(gold.read_text())
        if g["scenario"] == scenario:
            return g["claim_id"]
    raise LookupError(scenario)


@pytest.fixture()
def service():
    from claimflow.service import ClaimService
    return ClaimService()
