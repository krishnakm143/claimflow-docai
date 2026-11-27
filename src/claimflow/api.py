"""FastAPI surface.

    POST /claims                  submit a packet (documents as text) -> runs the graph
    GET  /claims/{id}             full record: extractions, checks, signals, payout, audit trail
    POST /claims/{id}/review      human decision -> resumes the paused graph from its checkpoint
    GET  /queue                   claims awaiting human review, highest risk first
    GET  /health
"""
from __future__ import annotations

import uuid
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .schemas import HumanReview
from .service import ClaimNotFound, ClaimService, InvalidTransition

app = FastAPI(title="ClaimFlow", version=__version__,
              description="Agentic insurance-claim processing with human-in-the-loop review.")


class DocumentIn(BaseModel):
    filename: str = Field(..., examples=["claim_form.txt"])
    text: str = Field(..., min_length=1)


class ClaimIn(BaseModel):
    claim_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    documents: list[DocumentIn] = Field(..., min_length=1, max_length=25)


@lru_cache(maxsize=1)
def get_service() -> ClaimService:
    return ClaimService()


@app.get("/health")
def health(svc: ClaimService = Depends(get_service)) -> dict:
    return {"status": "ok", "version": __version__, "llm_mode": svc.deps.llm.mode,
            "claims": len(svc.list_claims())}


@app.post("/claims", status_code=201)
def submit_claim(body: ClaimIn, svc: ClaimService = Depends(get_service)) -> dict:
    claim_id = body.claim_id or f"CLM-{uuid.uuid4().hex[:8].upper()}"
    try:
        return svc.submit(claim_id, [d.model_dump() for d in body.documents])
    except InvalidTransition as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/claims/{claim_id}")
def get_claim(claim_id: str, svc: ClaimService = Depends(get_service)) -> dict:
    try:
        return svc.get(claim_id)
    except ClaimNotFound as exc:
        raise HTTPException(404, f"claim {claim_id} not found") from exc


@app.post("/claims/{claim_id}/review")
def review_claim(claim_id: str, review: HumanReview, svc: ClaimService = Depends(get_service)) -> dict:
    try:
        return svc.review(claim_id, review)
    except ClaimNotFound as exc:
        raise HTTPException(404, f"claim {claim_id} not found") from exc
    except InvalidTransition as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/queue")
def review_queue(svc: ClaimService = Depends(get_service)) -> dict:
    items = svc.queue()
    return {"count": len(items), "items": items}
