from claimflow.fraud import InvoiceRegistry, combined_risk, fraud_signals, invoice_fingerprint, peer_model
from claimflow.payout import calculate_payout
from claimflow.schemas import FraudSignal
from claimflow.validation import keyword_exclusions, name_similarity


def test_name_fuzzy_match_handles_order_initials_and_mismatch():
    assert name_similarity("SMITH, JOHN", "John A. Smith") >= 0.9
    assert name_similarity("J. Smith", "John Smith") >= 0.8
    assert name_similarity("Maya Okafor", "Daniel Q. Lindqvist") < 0.5


def test_payout_deductible_coinsurance_and_limit():
    p = calculate_payout(3000, 500, 0.8, 10000)
    assert p.payable == 2000.0 and not p.capped_by_limit
    capped = calculate_payout(9000, 1000, 1.0, 5000)
    assert capped.payable == 5000.0 and capped.capped_by_limit
    assert calculate_payout(300, 500).payable == 0.0


def test_exclusion_keywords_respect_word_boundaries():
    excl = ["Flood and surface water", "Wear and tear"]
    assert keyword_exclusions("Flood water rose into the basement", excl).matched_exclusions == ["Flood and surface water"]
    assert keyword_exclusions("Burst pipe damaged hardwood flooring", excl).matched_exclusions == []


def test_duplicate_invoice_fingerprint_ignores_number_and_date():
    reg = InvoiceRegistry()
    fp = invoice_fingerprint("Keystone Auto Body", [812.0, 420.0], 1330.56)
    reg.register("CLM-OLD", fp, [])
    ex = {"invoice": {"vendor": {"value": "KEYSTONE AUTO BODY"}, "total": {"value": 1330.56},
                      "line_items": [{"description": "a", "amount": 420.0}, {"description": "b", "amount": 812.0}]}}
    signals, _ = fraud_signals("CLM-NEW", "auto", {}, ex, [], reg)
    assert any(s.name == "duplicate_invoice" and s.severity == "high" for s in signals)
    # the same claim re-processed is not its own duplicate
    assert not fraud_signals("CLM-OLD", "auto", {}, ex, [], reg)[0]


def test_zscore_and_early_claim_signals():
    model = peer_model()
    facts = {"documented_amount": 3500 * 6, "days_since_policy_start": 9}
    names = {s.name for s in fraud_signals("X", "auto", facts, {}, [], InvoiceRegistry(), model)[0]}
    assert {"inflated_amount", "early_claim"} <= names
    assert combined_risk([FraudSignal(name="a", score=0.5, severity="medium")] * 2) == 0.75
