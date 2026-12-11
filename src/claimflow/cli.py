"""Command-line interface.

    claimflow process data/claims/CLM-001 [--json] [--review approve|deny|request_info]
    claimflow batch data/claims
    claimflow generate [--out data] [--noise 1.0]
    claimflow evaluate [--json reports/metrics.json]
    claimflow serve [--port 8000] [--seed data/claims]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .schemas import HumanReview


def _summary(rec: dict) -> str:
    lines = [f"Claim {rec['claim_id']}  status={rec['status']}  route={rec['route']}  "
             f"risk={rec['risk_score']:.2f}  handled in {rec['handling_ms']:.0f} ms"]
    lines.append("Documents:")
    for c in rec["classified"]:
        lines.append(f"  {c['filename']:<12} -> {c['doc_type']:<16} ({c['confidence']:.2f})")
    lines.append("Checks:")
    for c in rec["checks"]:
        mark = "PASS" if c["passed"] else "FAIL"
        lines.append(f"  [{mark}] {c['name']:<28} {c['detail']}")
    if rec["signals"]:
        lines.append("Fraud signals:")
        for s in rec["signals"]:
            lines.append(f"  [{s['severity'].upper():<6}] {s['name']:<18} {s['detail']}")
    lines.append("Decision reasons:")
    lines += [f"  - {r}" for r in rec["route_reasons"]]
    pay = rec.get("payout") or rec.get("proposed_payout")
    if pay:
        label = "Payout" if rec.get("payout") else "Proposed payout"
        lines.append(f"{label}: {pay['payable']:,.2f}  ({pay['explanation']})")
    if rec.get("review_brief"):
        b = rec["review_brief"]
        lines.append(f"Adjuster brief: {b['summary']}  -> recommended: {b['recommended_action']}")
    lines.append(f"Audit trail: {' -> '.join(e['node'] for e in rec['audit'])}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="claimflow", description="Agentic insurance-claim processing")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("process", help="process one claim packet directory")
    p.add_argument("packet")
    p.add_argument("--json", action="store_true", help="print the full record as JSON")
    p.add_argument("--review", choices=["approve", "deny", "request_info"],
                   help="if escalated, resume the graph with this human decision")
    p.add_argument("--reviewer", default="cli-adjuster")
    p.add_argument("--notes", default="")

    b = sub.add_parser("batch", help="process every packet under a directory")
    b.add_argument("claims_dir")

    g = sub.add_parser("generate", help="regenerate the synthetic dataset")
    g.add_argument("--out", default="data")
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--noise", type=float, default=1.0)

    e = sub.add_parser("evaluate", help="score the pipeline against gold labels")
    e.add_argument("--json")
    e.add_argument("--no-stress", action="store_true")

    s = sub.add_parser("serve", help="run the FastAPI app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--seed", metavar="CLAIMS_DIR",
                   help="load every packet under this directory at start-up (e.g. data/claims) for a UI demo")

    args = ap.parse_args(argv)

    if args.cmd == "process":
        from .service import ClaimService
        svc = ClaimService()
        rec = svc.submit_dir(args.packet)
        if args.review and rec["status"] == "pending_review":
            from .service import InvalidTransition
            try:
                rec = svc.review(rec["claim_id"], HumanReview(decision=args.review, reviewer=args.reviewer,
                                                              notes=args.notes))
            except InvalidTransition as exc:
                print(f"review not applied: {exc}", file=sys.stderr)
        print(json.dumps(rec, indent=2, default=str) if args.json else _summary(rec))
        return 0
    if args.cmd == "batch":
        from .service import ClaimService
        svc = ClaimService()
        for pdir in sorted(Path(args.claims_dir).glob("*")):
            if pdir.is_dir() and any(pdir.glob("*.txt")):
                rec = svc.submit_dir(pdir)
                pay = (rec.get("payout") or {}).get("payable")
                print(f"{rec['claim_id']:<10} {rec['route']:<13} {rec['status']:<15} risk={rec['risk_score']:.2f}"
                      + (f"  payout={pay:,.2f}" if pay is not None else ""))
        print(f"\nReview queue: {len(svc.queue())} claim(s)")
        return 0
    if args.cmd == "generate":
        from .generator import generate
        golds = generate(args.out, args.seed, args.noise)
        print(f"wrote {len(golds)} packets to {args.out}/claims")
        return 0
    if args.cmd == "evaluate":
        from .evaluate import main as eval_main
        eval_main((["--json", args.json] if args.json else []) + (["--no-stress"] if args.no_stress else []))
        return 0
    if args.cmd == "serve":
        import os

        import uvicorn
        if args.seed:
            os.environ["CLAIMFLOW_SEED_DIR"] = str(Path(args.seed).resolve())
        print(f"Reviewer UI: http://{args.host}:{args.port}/ui")
        uvicorn.run("claimflow.api:app", host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
