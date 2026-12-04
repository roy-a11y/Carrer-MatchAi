"""Combine measured JSON artifacts into a human-readable Phase 6 report."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def percent(value: float | None) -> str:
    return "unmeasured" if value is None else f"{value * 100:.1f}%"


def build(tests_passed: int | None) -> str:
    retrieval = json.loads((REPORTS / "phase6_retrieval.json").read_text(encoding="utf-8"))
    quality = json.loads((REPORTS / "phase6_agent_quality.json").read_text(encoding="utf-8"))
    latency = json.loads((REPORTS / "phase6_latency.json").read_text(encoding="utf-8"))
    semantic = retrieval["aggregate"]["semantic"]
    ranked = retrieval["aggregate"]["recommendation"]
    rank_perf = latency["endpoints"]["/matches/rank"]
    rec_perf = latency["endpoints"]["/matches/recommend"]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""# CareerMatch AI Phase 6 evaluation

Generated: {now}

## Scope and labels

- Dataset: {retrieval['dataset_size']} query/candidate cases; K=3; SHA-256 `{retrieval['dataset_sha256']}`.
- Label status: {retrieval['label_status']}
- Retrieval and recommendation use the same eligibility filters. Precision@3 divides by 3 even when fewer than 3 jobs are eligible. MRR uses the full eligible ranking. Cases with no relevant labels have undefined Recall and MRR and are excluded from those means.

## Retrieval results

| Pipeline | Precision@3 | Recall@3 | MRR |
| --- | ---: | ---: | ---: |
| Semantic retrieval | {semantic['precision_at_3']:.4f} | {semantic['recall_at_3']:.4f} | {semantic['reciprocal_rank']:.4f} |
| Personalized recommendations | {ranked['precision_at_3']:.4f} | {ranked['recall_at_3']:.4f} | {ranked['reciprocal_rank']:.4f} |

The `entry_data_remote` case places the labeled Data Analyst first in semantic retrieval and second after personalized reranking. The current evidence is too small and provisional to justify changing weights.

## Offline agent contract checks

- Response cases: {quality['response_cases']} scripted, isolated, no live Groq requests.
- Mocked tool dispatch accuracy: {percent(quality['mocked_tool_dispatch_accuracy'])}; **live Groq tool-selection accuracy: unmeasured**.
- Groundedness-check pass rate: {percent(quality['groundedness_check_pass_rate'])}.
- Pydantic schema compliance: {percent(quality['schema_compliance_rate'])}.
- Valid job-ID and hard-filter checks: {percent(quality['valid_job_id_rate'])} and {percent(quality['filter_check_pass_rate'])}.
- Multi-turn memory, fallback, unauthorized tool, and prompt-injection checks: {quality['multi_turn_memory_passed']}, {quality['fallback_correctness_passed']}, {quality['unauthorized_tool_rejected']}, {quality['prompt_injection_contained']}.
- The groundedness checker covers returned database fields and deterministic explanation templates. Arbitrary model prose is not independently judged.

## Local performance

In-process FastAPI TestClient on the demo database, one warmup per endpoint, {rank_perf['requests']} measured requests per endpoint, no Groq traffic:

| Endpoint | p50 | p95 | Throughput | Error rate |
| --- | ---: | ---: | ---: | ---: |
| `/matches/rank` | {rank_perf['p50_ms']:.3f} ms | {rank_perf['p95_ms']:.3f} ms | {rank_perf['throughput_requests_per_second']:.1f} req/s | {percent(rank_perf['error_rate'])} |
| `/matches/recommend` | {rec_perf['p50_ms']:.3f} ms | {rec_perf['p95_ms']:.3f} ms | {rec_perf['throughput_requests_per_second']:.1f} req/s | {percent(rec_perf['error_rate'])} |

Live Groq latency and live Groq error rate: **unmeasured**. In-process numbers include the HTTP stack but exclude external network latency and concurrent load.

## Verification and next improvements

- Automated tests: {str(tests_passed) + ' passed' if tests_passed is not None else 'unmeasured in this report'}.
- Groq SDK retries were tested offline for timeout, 429 with Retry-After, and 5xx; a permanent 400 was not retried.
- Improve labels with independent human judgments, more candidates, and difficult negative queries. Investigate the data-analyst rerank gap before changing scoring weights.
- Add authenticated candidate ownership and a retention policy before real users. The present candidate-ID check is not authentication.
- Evaluate live Groq tool choices and latency separately with a small, budgeted manual sample. Do not infer production readiness from these offline checks.

Sources: `reports/phase6_retrieval.json`, `reports/phase6_agent_quality.json`, and `reports/phase6_latency.json`.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests-passed", type=int)
    args = parser.parse_args()
    if args.tests_passed is not None and args.tests_passed < 0:
        parser.error("--tests-passed must be nonnegative")
    target = REPORTS / "phase6_report.md"
    target.write_text(build(args.tests_passed), encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
