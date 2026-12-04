# CareerMatch AI Phase 6 evaluation

Generated: 2026-12-04 10:13 UTC

## Scope and labels

- Dataset: 4 query/candidate cases; K=3; SHA-256 `debad12de21810073f1df712a3f0892adef838b1ebbff09a077b18185ae09df4`.
- Label status: Provisional project judgments based on the 2026-12-04 demo database; not independently verified relevance labels.
- Retrieval and recommendation use the same eligibility filters. Precision@3 divides by 3 even when fewer than 3 jobs are eligible. MRR uses the full eligible ranking. Cases with no relevant labels have undefined Recall and MRR and are excluded from those means.

## Retrieval results

| Pipeline | Precision@3 | Recall@3 | MRR |
| --- | ---: | ---: | ---: |
| Semantic retrieval | 0.4167 | 1.0000 | 0.8750 |
| Personalized recommendations | 0.4167 | 1.0000 | 0.7500 |

The `entry_data_remote` case places the labeled Data Analyst first in semantic retrieval and second after personalized reranking. The current evidence is too small and provisional to justify changing weights.

## Offline agent contract checks

- Response cases: 3 scripted, isolated, no live Groq requests.
- Mocked tool dispatch accuracy: 100.0%; **live Groq tool-selection accuracy: unmeasured**.
- Groundedness-check pass rate: 100.0%.
- Pydantic schema compliance: 100.0%.
- Valid job-ID and hard-filter checks: 100.0% and 100.0%.
- Multi-turn memory, fallback, unauthorized tool, and prompt-injection checks: True, True, True, True.
- The groundedness checker covers returned database fields and deterministic explanation templates. Arbitrary model prose is not independently judged.

## Local performance

In-process FastAPI TestClient on the demo database, one warmup per endpoint, 30 measured requests per endpoint, no Groq traffic:

| Endpoint | p50 | p95 | Throughput | Error rate |
| --- | ---: | ---: | ---: | ---: |
| `/matches/rank` | 3.084 ms | 4.252 ms | 314.1 req/s | 0.0% |
| `/matches/recommend` | 16.827 ms | 19.930 ms | 57.5 req/s | 0.0% |

Live Groq latency and live Groq error rate: **unmeasured**. In-process numbers include the HTTP stack but exclude external network latency and concurrent load.

## Verification and next improvements

- Automated tests: 101 passed.
- Groq SDK retries were tested offline for timeout, 429 with Retry-After, and 5xx; a permanent 400 was not retried.
- Improve labels with independent human judgments, more candidates, and difficult negative queries. Investigate the data-analyst rerank gap before changing scoring weights.
- Add authenticated candidate ownership and a retention policy before real users. The present candidate-ID check is not authentication.
- Evaluate live Groq tool choices and latency separately with a small, budgeted manual sample. Do not infer production readiness from these offline checks.

Sources: `reports/phase6_retrieval.json`, `reports/phase6_agent_quality.json`, and `reports/phase6_latency.json`.
