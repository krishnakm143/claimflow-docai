import pytest
from fastapi.testclient import TestClient

from claimflow.api import app, get_service
from claimflow.service import ClaimService, load_packet

from .conftest import first_with, packet


@pytest.fixture()
def client():
    svc = ClaimService()
    app.dependency_overrides[get_service] = lambda: svc
    yield TestClient(app)
    app.dependency_overrides.clear()


def _submit(client, scenario):
    cid = first_with(scenario)
    return client.post("/claims", json={"claim_id": cid, "documents": load_packet(packet(cid))})


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["llm_mode"] == "offline-heuristic"


def test_submit_and_get_claim(client):
    r = _submit(client, "clean")
    assert r.status_code == 201 and r.json()["status"] == "approved"
    cid = r.json()["claim_id"]
    got = client.get(f"/claims/{cid}").json()
    assert got["payout"]["payable"] > 0 and len(got["audit"]) == 7
    assert _submit(client, "clean").status_code == 409  # idempotency guard
    assert client.get("/claims/NOPE").status_code == 404


def test_queue_and_review_resume(client):
    cid = _submit(client, "inflated_amount").json()["claim_id"]
    q = client.get("/queue").json()
    assert q["count"] == 1 and q["items"][0]["claim_id"] == cid
    r = client.post(f"/claims/{cid}/review", json={"decision": "approve", "reviewer": "adj-7"})
    assert r.status_code == 200 and r.json()["status"] == "approved"
    assert client.get("/queue").json()["count"] == 0
    assert client.post(f"/claims/{cid}/review", json={"decision": "deny"}).status_code == 409


def test_validation_errors(client):
    assert client.post("/claims", json={"documents": []}).status_code == 422
    cid = _submit(client, "excluded_peril").json()["claim_id"]
    assert client.post(f"/claims/{cid}/review", json={"decision": "maybe"}).status_code == 422
