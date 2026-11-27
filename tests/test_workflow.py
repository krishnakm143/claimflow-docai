import json

import pytest

from claimflow.schemas import HumanReview
from claimflow.service import InvalidTransition

from .conftest import first_with, packet


def test_classifier_routes_every_shipped_document():
    from claimflow.classifier import default_classifier
    from claimflow.service import load_packet
    clf = default_classifier()
    gold = json.loads((packet("CLM-001") / "gold.json").read_text())
    for d in load_packet(packet("CLM-001")):
        assert clf.classify(d["filename"], d["text"]).doc_type.value == gold["documents"][d["filename"]]["doc_type"]


def test_clean_claim_is_straight_through_with_exact_payout(service):
    cid = first_with("clean")
    gold = json.loads((packet(cid) / "gold.json").read_text())
    rec = service.submit_dir(packet(cid))
    assert rec["route"] == "auto_approve" and rec["status"] == "approved"
    assert rec["payout"]["payable"] == pytest.approx(gold["expected_payout"], abs=0.01)
    assert [e["node"] for e in rec["audit"]] == ["classify", "extract", "validate", "assess", "decide",
                                                 "settle", "finalize"]


def test_missing_document_requests_information(service):
    rec = service.submit_dir(packet(first_with("missing_document")))
    assert rec["route"] == "request_info" and rec["status"] == "awaiting_info"
    assert rec["payout"] is None


def test_escalation_interrupts_then_resumes_from_checkpoint(service):
    cid = first_with("duplicate_invoice")
    rec = service.submit_dir(packet(cid))
    assert rec["status"] == "pending_review"
    assert [q["claim_id"] for q in service.queue()] == [cid]
    assert rec["review_brief"]["recommended_action"] in {"approve", "deny", "request_info"}
    done = service.review(cid, HumanReview(decision="deny", reviewer="sr-adjuster", notes="resubmitted invoice"))
    assert done["status"] == "denied" and done["payout"] is None
    assert done["audit"][-2]["node"] == "human_review" and done["audit"][-2]["detail"]["reviewer"] == "sr-adjuster"
    assert service.queue() == []
    with pytest.raises(InvalidTransition):
        service.review(cid, HumanReview(decision="approve"))


def test_human_approval_with_payout_override(service):
    cid = first_with("excluded_peril")
    service.submit_dir(packet(cid))
    done = service.review(cid, HumanReview(decision="approve", reviewer="lead", payout_override=250.0))
    assert done["status"] == "approved" and done["payout"]["payable"] == 250.0
    assert "overridden by lead" in done["payout"]["explanation"]


@pytest.mark.parametrize("scenario", ["name_mismatch", "outside_policy_period", "amount_mismatch",
                                      "inflated_amount", "early_claim", "above_authority"])
def test_risky_scenarios_escalate(service, scenario):
    assert service.submit_dir(packet(first_with(scenario)))["route"] == "escalate"


def test_evaluator_reports_real_metrics():
    from claimflow.evaluate import evaluate_dataset
    from claimflow.generator import build_dataset
    m = evaluate_dataset(build_dataset(seed=7)[:12])
    assert m["claims"] == 12
    assert m["extraction_field_accuracy"] > 0.9 and m["decision_accuracy"] > 0.8
    assert 0 < m["stp_rate"] < 1
