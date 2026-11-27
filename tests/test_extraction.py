from claimflow.extraction import canon, find_dates, heuristic_extract, parse_amount, repair_numeric_tokens
from claimflow.schemas import DocType

INVOICE = """KEYSTONE AUTO BODY
REPAIR ESTIMATE / INVOICE
Inv0ice #: INV-48213
Date : 03/18/2026
Customer: M. Okafor

Description                             Amount
Rear bumper cover - replace             $812.00
Paint & materials                       $42O.00
------------------------------------------------
Subtotal  $1,232.00
Sales Tax (8.0%) ..... $98.56
T0TAL DUE  $1,33O.56
"""


def test_ocr_repair_in_amounts_and_dates():
    assert parse_amount("$1,2O5.0O") == (1205.0, True)
    assert parse_amount("USD 4312.50") == (4312.5, False)
    assert repair_numeric_tokens("2O26-1l-05")[0] == "2026-11-05"
    # month names must survive repair ("Jul" is not "Ju1")
    assert find_dates("28-Jul-2026")[0][0].isoformat() == "2026-07-28"


def test_fuzzy_label_canonicalisation():
    assert canon("Inv0ice #") == canon("invoice #")
    assert canon("P0licy Nurnber") == canon("Policy Number")


def test_invoice_heuristic_extraction_with_noise():
    ex = heuristic_extract(DocType.INVOICE, INVOICE)
    assert ex.invoice_number.value == "INV-48213"
    assert ex.invoice_date.value == "2026-03-18"
    assert ex.total.value == 1330.56 and ex.total.confidence < 0.95  # repaired -> lower confidence
    assert [li.amount for li in ex.line_items] == [812.0, 420.0]
    assert ex.subtotal.value == 1232.0 and ex.tax.value == 98.56


def test_illegible_field_is_missing_not_guessed():
    text = "CLAIM FORM\nPolicy Number: PA-20##-4??13\nClaimant Name: Ana Ruiz\nDate of Loss: [illegible]\n"
    ex = heuristic_extract(DocType.CLAIM_FORM, text)
    assert ex.policy_number.value is None and ex.policy_number.confidence == 0
    assert ex.date_of_loss.value is None
    assert ex.claimant_name.value == "Ana Ruiz"
