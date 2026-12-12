"""Endpoints used by the reviewer UI (/ui, /queue, /claims/{id}, /claims/{id}/documents, /review)
and the API's input validation."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from claimflow.api import app, get_service, seed_service
from claimflow.config import MAX_DOCUMENT_CHARS
from claimflow.service import ClaimService, load_packet

from .conftest import CLAIMS, first_with, packet

STATIC = Path(__file__).resolve().parents[1] / "src" / "claimflow" / "static"


@pytest.fixture()
def svc():
    return ClaimService()


@pytest.fixture()
def client(svc):
    app.dependency_overrides[get_service] = lambda: svc
    yield TestClient(app)
    app.dependency_overrides.clear()


def _submit(client, scenario, claim_id=None):
    cid = claim_id or first_with(scenario)
    return client.post("/claims", json={"claim_id": cid, "documents": load_packet(packet(first_with(scenario)))})


# ------------------------------------------------------------------ the page itself
def test_ui_page_and_assets_are_served_with_a_strict_csp(client):
    r = client.get("/ui")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp and "unsafe-inline" not in csp
    assert r.headers["x-frame-options"] == "DENY" and r.headers["x-content-type-options"] == "nosniff"
    for asset in re.findall(r'(?:src|href)="(/ui/static/[^"]+)"', r.text):
        a = client.get(asset)
        assert a.status_code == 200 and "content-security-policy" in a.headers
    assert client.get("/", follow_redirects=False).headers["location"] == "/ui"


def test_ui_page_has_no_inline_script_or_style():
    html = (STATIC / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", html)  # every script is an external file
    assert "<style" not in html and " style=" not in html and "onclick=" not in html


def test_ui_script_never_renders_document_text_as_html():
    js = (STATIC / "app.js").read_text()
    code = "\n".join(ln for ln in js.splitlines() if not ln.strip().startswith("//"))
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert sink not in code, sink


def test_static_path_traversal_is_refused(client):
    for path in ("/ui/static/../api.py", "/ui/static/%2e%2e/api.py", "/ui/static/..%2fapi.py"):
        r = client.get(path)
        assert r.status_code == 404 and "FastAPI" not in r.text


# ------------------------------------------------------------------ endpoints the page calls
def test_queue_items_carry_what_the_list_shows(client):
    assert client.get("/queue").json() == {"count": 0, "items": []}  # empty state
    _submit(client, "inflated_amount")
    _submit(client, "duplicate_invoice")
    _submit(client, "clean")  # auto-approved: never in the queue
    items = client.get("/queue").json()["items"]
    assert len(items) == 2
    assert items[0]["risk_score"] >= items[1]["risk_score"]
    for it in items:
        assert {"claim_id", "risk_score", "reasons", "recommended_action", "proposed_payout", "claim_type",
                "submitted_at"} <= it.keys()


def test_claim_documents_endpoint_pairs_text_with_its_extraction(client):
    cid = _submit(client, "inflated_amount").json()["claim_id"]
    r = client.get(f"/claims/{cid}/documents")
    assert r.status_code == 200
    body = r.json()
    files = {f.name: f.read_text(encoding="utf-8") for f in packet(cid).glob("*.txt")}
    assert body["count"] == len(files)
    claim = client.get(f"/claims/{cid}").json()
    sources = {ex["_source"] for ex in claim["extractions"].values()}
    for d in body["documents"]:
        assert d["text"] == files[d["filename"]]
        assert d["status"] == "ok" and d["role"] == ("extracted" if d["filename"] in sources else "not used")


def test_claim_documents_marks_unusable_and_compared_pages(client):
    docs = load_packet(packet(first_with("clean")))
    extra = [{"filename": "blank.txt", "text": " "}, {"filename": "copy.txt", "text": docs[0]["text"]}]
    client.post("/claims", json={"claim_id": "MIX", "documents": docs + extra})
    roles = {d["filename"]: (d["status"], d["role"]) for d in client.get("/claims/MIX/documents").json()["documents"]}
    assert roles["blank.txt"] == ("unreadable", "not used")
    assert "compared" in {roles["copy.txt"][1], roles[docs[0]["filename"]][1]}


def test_documents_and_claim_404_and_bad_ids(client):
    assert client.get("/claims/NOPE/documents").status_code == 404
    assert client.get("/claims/NOPE").status_code == 404
    assert client.get("/claims/bad%20id!/documents").status_code == 422
    assert client.post("/claims/NOPE/review", json={"decision": "deny"}).status_code == 404


def test_review_from_the_page_resumes_and_leaves_the_queue(client):
    cid = _submit(client, "early_claim").json()["claim_id"]
    r = client.post(f"/claims/{cid}/review", json={"decision": "request_info", "reviewer": "  adj-3  ",
                                                   "notes": "need proof of purchase"})
    assert r.status_code == 200 and r.json()["status"] == "awaiting_info"
    assert r.json()["review"]["reviewer"] == "adj-3"  # whitespace trimmed
    assert client.get("/queue").json()["count"] == 0
    assert client.post(f"/claims/{cid}/review", json={"decision": "approve"}).status_code == 409


@pytest.mark.parametrize("body", [
    {"decision": "approve", "payout_override": -1},
    {"decision": "approve", "payout_override": "Infinity"},
    {"decision": "approve", "payout_override": "NaN"},
    {"decision": "approve", "payout_override": 1e12},
    {"decision": "approve", "reviewer": ""},
    {"decision": "approve", "reviewer": "x" * 101},
    {"decision": "approve", "notes": "x" * 2001},
    {"decision": "APPROVE"},
    {},
])
def test_review_payload_validation(client, body):
    cid = _submit(client, "excluded_peril").json()["claim_id"]
    assert client.post(f"/claims/{cid}/review", json=body).status_code == 422
    assert client.get("/queue").json()["count"] == 1  # nothing changed


def test_approval_without_a_computable_payout_needs_an_override(client):
    docs = load_packet(packet(first_with("clean")))
    docs = [d if "INVOICE" not in d["text"].upper()[:200] else {**d, "text": d["text"].replace("$", "€")}
            for d in docs]
    rec = client.post("/claims", json={"claim_id": "FX", "documents": docs}).json()
    assert rec["status"] == "pending_review" and rec["proposed_payout"] is None  # EUR amounts are not converted
    r = client.post("/claims/FX/review", json={"decision": "approve"})
    assert r.status_code == 409 and "payout_override" in r.json()["detail"]
    r = client.post("/claims/FX/review", json={"decision": "approve", "reviewer": "lead", "payout_override": 100})
    assert r.status_code == 200 and r.json()["payout"]["payable"] == 100


# ------------------------------------------------------------------ submission validation
@pytest.mark.parametrize("body,needle", [
    ({"documents": [{"filename": "a.txt", "text": "x"}, {"filename": "a.txt", "text": "y"}]}, "duplicate filenames"),
    ({"documents": [{"filename": "a.txt", "text": "x" * (MAX_DOCUMENT_CHARS + 1)}]}, "at most"),
    ({"documents": [{"filename": "", "text": "x"}]}, "filename"),
    ({"documents": [{"filename": "../../etc/passwd", "text": "x"}]}, "filename"),
    ({"documents": [{"filename": "a.txt", "text": ""}]}, "text"),
    ({"documents": [{"filename": "a.txt", "text": 42}]}, "text"),
    ({"documents": "not a list"}, "documents"),
    ({"claim_id": "../x", "documents": [{"filename": "a.txt", "text": "x"}]}, "claim_id"),
    ({"documents": [{"filename": f"d{i}.txt", "text": "x"} for i in range(26)]}, "documents"),
])
def test_bad_submissions_are_rejected_with_422(client, body, needle):
    r = client.post("/claims", json=body)
    assert r.status_code == 422
    assert needle in r.text


def test_whitespace_only_packet_is_processed_not_crashed(client):
    r = client.post("/claims", json={"claim_id": "WS", "documents": [{"filename": "a.txt", "text": "   "}]})
    assert r.status_code == 201 and r.json()["route"] == "request_info"


def test_processing_failure_returns_500_and_no_ghost_claim(client, svc):
    class Broken:
        def classify(self, filename, text):
            raise RuntimeError("boom")

    good = svc.deps.classifier
    svc.deps.classifier = Broken()
    try:
        # build_graph captured deps by reference, so the broken classifier is used by the graph
        r = client.post("/claims", json={"claim_id": "GH", "documents": [{"filename": "a.txt", "text": "abc"}]})
    finally:
        svc.deps.classifier = good
    assert r.status_code == 500 and "boom" not in r.text  # no internals leaked
    assert client.get("/claims/GH").status_code == 404


def test_seed_service_loads_the_shipped_packets():
    svc = ClaimService()
    n = seed_service(svc, CLAIMS)
    assert n == len([p for p in CLAIMS.iterdir() if p.is_dir()])
    assert 0 < len(svc.queue()) < n
