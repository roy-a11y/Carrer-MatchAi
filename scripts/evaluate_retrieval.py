"""Read-only retrieval evaluation against explicitly labeled demo jobs."""
import argparse
import hashlib
import json
from pathlib import Path

from sqlalchemy import select

from app.db.database import SessionLocal
from app.db.models import Candidate, Job
from app.services.evaluation import mean_defined, precision_at_k, recall_at_k, reciprocal_rank
from app.services.matcher import is_eligible
from app.services.recommendation import recommend
from app.services.semantic import semantic_search

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "evaluation_cases.json"


def evaluate() -> dict:
    raw = DATASET.read_bytes()
    dataset = json.loads(raw)
    cases = dataset["cases"]
    if not cases or len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Evaluation cases must be nonempty and have unique IDs")
    report = {"label_status": dataset["label_status"], "dataset_sha256": hashlib.sha256(raw).hexdigest(),
              "dataset_size": len(cases), "k": 3, "cases": []}
    with SessionLocal() as db:
        jobs = list(db.scalars(select(Job)).all())
        by_id = {job.id: job for job in jobs}
        for case in cases:
            candidate = db.get(Candidate, case["candidate_id"])
            if candidate is None:
                raise ValueError(f"Missing candidate in case {case['case_id']}")
            labels = [item["job_id"] for item in case["relevant_jobs"]]
            if len(set(labels)) != len(labels):
                raise ValueError(f"Duplicate relevance label in case {case['case_id']}")
            eligible = [job for job in jobs if is_eligible(candidate, job, case["remote_only"], case["strict_location"])]
            eligible_ids = {job.id for job in eligible}
            for item in case["relevant_jobs"]:
                job = by_id.get(item["job_id"])
                if job is None or job.title != item["title"] or job.id not in eligible_ids:
                    raise ValueError(f"Missing, changed or ineligible labeled job in case {case['case_id']}")
            depth = min(100, max(1, len(eligible)))
            semantic_ids = [item["job_id"] for item in semantic_search(case["query"], eligible, db, depth)]
            result = recommend(candidate, jobs, db, query=case["query"],
                               top_k=min(20, depth), retrieval_k=depth,
                               remote_only=case["remote_only"], strict_location=case["strict_location"])
            ranked_ids = [item["job_id"] for item in result.recommendations]
            row = {"case_id": case["case_id"], "eligible_count": len(eligible),
                   "relevant_job_ids": labels, "semantic_job_ids": semantic_ids,
                   "recommendation_job_ids": ranked_ids}
            for name, ids in (("semantic", semantic_ids), ("recommendation", ranked_ids)):
                row[name] = {"precision_at_3": precision_at_k(ids, labels, 3),
                             "recall_at_3": recall_at_k(ids, labels, 3),
                             "reciprocal_rank": reciprocal_rank(ids, labels)}
            report["cases"].append(row)
    report["aggregate"] = {
        name: {metric: mean_defined(row[name][metric] for row in report["cases"])
               for metric in ("precision_at_3", "recall_at_3", "reciprocal_rank")}
        for name in ("semantic", "recommendation")
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "phase6_retrieval.json")
    args = parser.parse_args()
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"dataset_size": report["dataset_size"], "aggregate": report["aggregate"],
                      "report": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
