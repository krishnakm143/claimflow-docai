"""Offline evaluator: runs every packet through the full graph and scores it against gold.

Metrics
  * document classification accuracy (+ 5-fold CV on the training corpus)
  * field-level extraction accuracy (overall and per document type)
  * decision (routing) accuracy vs gold, with a confusion matrix and per-scenario breakdown
  * straight-through-processing (STP) rate: share of claims closed with no human touch
  * payout accuracy on auto-approved claims (exact to the cent)
  * fraud-scenario recall: share of seeded fraud packets that were escalated
  * handling time: measured system latency + modelled average handling time (AHT)

Two datasets are scored: the shipped packets (default noise) and a stress set generated
with a different seed and 2.5x OCR noise, to show how the pipeline degrades.

    python -m claimflow.evaluate [--json reports/metrics.json] [--no-stress]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from .classifier import cross_validated_accuracy
from .config import DATA_DIR, MANUAL_MINUTES
from .generator import build_dataset
from .service import ClaimService, load_packet

SKIP_FIELDS = {"description"}
FRAUD_SCENARIOS = {"duplicate_invoice", "inflated_amount", "early_claim"}


def _norm(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    if isinstance(v, list):
        return sorted(_norm(x) for x in v)
    return re.sub(r"[^a-z0-9]", "", str(v).lower())


def load_shipped(data_dir: Path) -> list[tuple[list[dict], dict]]:
    out = []
    for pdir in sorted((data_dir / "claims").glob("CLM-*")):
        out.append((load_packet(pdir), json.loads((pdir / "gold.json").read_text())))
    return out


def evaluate_dataset(dataset: list[tuple[list[dict], dict]], service: ClaimService | None = None) -> dict:
    svc = service or ClaimService()
    cls_ok = cls_n = 0
    field_ok: Counter = Counter()
    field_n: Counter = Counter()
    errors: list[dict] = []
    confusion: dict[str, Counter] = defaultdict(Counter)
    per_scenario: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    payout_ok = payout_n = 0
    fraud_hit = fraud_n = 0
    latencies, modelled = [], []

    for files, gold in dataset:
        rec = svc.submit(gold["claim_id"], files, replace=True)
        latencies.append(rec["handling_ms"])
        # classification
        for c in rec["classified"]:
            cls_n += 1
            cls_ok += c["doc_type"] == gold["documents"][c["filename"]]["doc_type"]
        # extraction (score each extracted doc against the gold fields of its source file)
        by_source = {ex["_source"]: (k, ex) for k, ex in rec["extractions"].items()}
        for fname, g in gold["documents"].items():
            k, ex = by_source.get(fname, (None, {}))
            for f, gv in g["fields"].items():
                if f in SKIP_FIELDS:
                    continue
                field_n[g["doc_type"]] += 1
                pv = (ex.get(f) or {}).get("value") if k == g["doc_type"] else "<misrouted>"
                if _norm(pv) == _norm(gv):
                    field_ok[g["doc_type"]] += 1
                elif len(errors) < 25:
                    errors.append({"claim": gold["claim_id"], "doc": g["doc_type"], "field": f,
                                   "gold": gv, "pred": pv})
        # decision
        route = rec["route"]
        confusion[gold["route"]][route] += 1
        per_scenario[gold["scenario"]][0] += route == gold["route"]
        per_scenario[gold["scenario"]][1] += 1
        if gold["route"] == "auto_approve" and route == "auto_approve":
            payout_n += 1
            payout_ok += abs((rec["payout"] or {}).get("payable", -1) - gold["expected_payout"]) < 0.01
        if gold["scenario"] in FRAUD_SCENARIOS:
            fraud_n += 1
            fraud_hit += route == "escalate"
        if route == "auto_approve":
            modelled.append(rec["handling_ms"] / 60000)
        else:
            modelled.append(MANUAL_MINUTES[route] + rec["handling_ms"] / 60000)

    n = len(dataset)
    correct = sum(confusion[g][g] for g in confusion)
    stp = sum(c["auto_approve"] for c in confusion.values())
    return {
        "claims": n,
        "classification_accuracy": round(cls_ok / max(cls_n, 1), 4),
        "extraction_field_accuracy": round(sum(field_ok.values()) / max(sum(field_n.values()), 1), 4),
        "extraction_by_doc_type": {k: round(field_ok[k] / field_n[k], 4) for k in sorted(field_n)},
        "fields_scored": sum(field_n.values()),
        "decision_accuracy": round(correct / n, 4),
        "confusion": {g: dict(c) for g, c in confusion.items()},
        "per_scenario_accuracy": {s: f"{a}/{b}" for s, (a, b) in sorted(per_scenario.items())},
        "stp_rate": round(stp / n, 4),
        "gold_stp_rate": round(sum(1 for _, g in dataset if g["route"] == "auto_approve") / n, 4),
        "payout_exact_accuracy": round(payout_ok / max(payout_n, 1), 4),
        "fraud_scenario_recall": round(fraud_hit / max(fraud_n, 1), 4),
        "avg_system_latency_ms": round(statistics.mean(latencies), 1),
        "p95_system_latency_ms": round(sorted(latencies)[int(0.95 * (n - 1))], 1),
        "modelled_aht_minutes": round(statistics.mean(modelled), 2),
        "baseline_manual_aht_minutes": MANUAL_MINUTES["baseline_full_manual"],
        "llm_mode": svc.deps.llm.mode,
        "sample_extraction_errors": errors[:8],
    }


def _print(name: str, m: dict) -> None:
    print(f"\n== {name} ({m['claims']} claims, LLM mode: {m['llm_mode']}) ==")
    rows = [
        ("Document classification accuracy", f"{m['classification_accuracy']:.1%}"),
        ("Extraction field-level accuracy", f"{m['extraction_field_accuracy']:.1%}  ({m['fields_scored']} fields)"),
        ("Decision accuracy vs gold", f"{m['decision_accuracy']:.1%}"),
        ("Straight-through processing rate", f"{m['stp_rate']:.1%}  (gold {m['gold_stp_rate']:.1%})"),
        ("Payout exact (auto-approved)", f"{m['payout_exact_accuracy']:.1%}"),
        ("Fraud-scenario recall", f"{m['fraud_scenario_recall']:.1%}"),
        ("Avg / p95 system latency", f"{m['avg_system_latency_ms']:.0f} ms / {m['p95_system_latency_ms']:.0f} ms"),
        ("Modelled AHT", f"{m['modelled_aht_minutes']:.1f} min vs {m['baseline_manual_aht_minutes']:.0f} min manual"),
    ]
    for k, v in rows:
        print(f"  {k:<36} {v}")
    print("  Extraction by doc type: " + ", ".join(f"{k}={v:.1%}" for k, v in m["extraction_by_doc_type"].items()))
    print("  Confusion (gold -> predicted): " + json.dumps(m["confusion"]))
    misses = {s: v for s, v in m["per_scenario_accuracy"].items() if v.split("/")[0] != v.split("/")[1]}
    print("  Scenarios with misses: " + (json.dumps(misses) if misses else "none"))


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="Evaluate ClaimFlow on the synthetic claim packets")
    ap.add_argument("--data", default=str(DATA_DIR))
    ap.add_argument("--json", help="write metrics JSON to this path")
    ap.add_argument("--no-stress", action="store_true", help="skip the 2.5x-noise stress set")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    results = {"cv_classifier_accuracy_5fold": round(cross_validated_accuracy(), 4)}
    results["standard"] = evaluate_dataset(load_shipped(Path(args.data)))
    _print("Shipped packets (default OCR noise)", results["standard"])
    if not args.no_stress:
        results["stress"] = evaluate_dataset(build_dataset(seed=99, noise=2.5))
        _print("Stress set (seed 99, 2.5x OCR noise)", results["stress"])
    print(f"\nClassifier 5-fold CV accuracy on training corpus: {results['cv_classifier_accuracy_5fold']:.1%}")
    print(f"Evaluation wall time: {time.perf_counter() - t0:.1f}s")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    main()
