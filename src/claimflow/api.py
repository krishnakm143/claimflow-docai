"""FastAPI surface.

    POST /claims                    submit a packet (documents as text) -> runs the graph
    GET  /claims/{id}               full record: extractions, checks, signals, payout, audit trail
    GET  /claims/{id}/documents     the submitted documents with their classification (for review)
    POST /claims/{id}/review        human decision -> resumes the paused graph from its checkpoint
    GET  /queue                     claims awaiting human review, highest risk first
    GET  /ui                        reviewer page on top of /queue (document and extracted fields side by side)
    GET  /health

Set CLAIMFLOW_SEED_DIR to a directory of packets (e.g. data/claims) to load them at start-up for a demo.
"""
from __future__ import annotations

import logging
import os
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import __version__
from .config import MAX_DOCUMENT_CHARS, MAX_PACKET_CHARS
from .schemas import HumanReview
from .service import ClaimNotFound, ClaimService, InvalidTransition, ProcessingError

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"
CLAIM_ID = r"^[A-Za-z0-9_-]{1,64}$"

app = FastAPI(title="ClaimFlow", version=__version__,
              description="Agentic insurance-claim processing with human-in-the-loop review.")
app.mount("/ui/static", StaticFiles(directory=STATIC_DIR), name="ui-static")

# The reviewer page shows claimant-supplied text, so it gets a strict CSP: no inline script,
# nothing loaded from other origins, no framing.
UI_CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
          "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    if request.url.path == "/ui" or request.url.path.startswith("/ui/"):
        response.headers["Content-Security-Policy"] = UI_CSP
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
    return response


class DocumentIn(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255, pattern=r"^[^\x00-\x1f/\\]+$",
                          examples=["claim_form.txt"])
    text: str = Field(..., min_length=1, max_length=MAX_DOCUMENT_CHARS)


class ClaimIn(BaseModel):
    claim_id: str | None = Field(None, pattern=CLAIM_ID)
    documents: list[DocumentIn] = Field(..., min_length=1, max_length=25)

    @field_validator("documents")
    @classmethod
    def _unique_and_bounded(cls, docs: list[DocumentIn]) -> list[DocumentIn]:
        names = [d.filename for d in docs]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate filenames: {', '.join(dupes)}")
        if sum(len(d.text) for d in docs) > MAX_PACKET_CHARS:
            raise ValueError(f"packet text exceeds {MAX_PACKET_CHARS:,} characters")
        return docs


@lru_cache(maxsize=1)
def get_service() -> ClaimService:
    svc = ClaimService()
    seed = os.getenv("CLAIMFLOW_SEED_DIR")
    if seed:
        seed_service(svc, Path(seed))
    return svc


def seed_service(svc: ClaimService, claims_dir: Path) -> int:
    """Load every packet directory under ``claims_dir`` (demo start-up). Returns how many loaded."""
    n = 0
    for pdir in sorted(p for p in claims_dir.glob("*") if p.is_dir() and any(p.glob("*.txt"))):
        try:
            svc.submit_dir(pdir)
            n += 1
        except (InvalidTransition, ProcessingError, ValueError) as exc:
            log.warning("seed: skipped %s (%s)", pdir.name, exc)
    return n


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse("/ui")


@app.get("/ui", include_in_schema=False)
def reviewer_ui() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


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
    except ProcessingError as exc:
        log.exception("claim processing failed")
        raise HTTPException(500, str(exc)) from exc


@app.get("/claims/{claim_id}")
def get_claim(claim_id: str = PathParam(..., pattern=CLAIM_ID), svc: ClaimService = Depends(get_service)) -> dict:
    try:
        return svc.get(claim_id)
    except ClaimNotFound as exc:
        raise HTTPException(404, f"claim {claim_id} not found") from exc


@app.get("/claims/{claim_id}/documents")
def get_claim_documents(claim_id: str = PathParam(..., pattern=CLAIM_ID),
                        svc: ClaimService = Depends(get_service)) -> dict:
    try:
        docs = svc.documents(claim_id)
    except ClaimNotFound as exc:
        raise HTTPException(404, f"claim {claim_id} not found") from exc
    return {"claim_id": claim_id, "count": len(docs), "documents": docs}


@app.post("/claims/{claim_id}/review")
def review_claim(review: HumanReview, claim_id: str = PathParam(..., pattern=CLAIM_ID),
                 svc: ClaimService = Depends(get_service)) -> dict:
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
