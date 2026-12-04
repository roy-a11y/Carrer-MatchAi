# CareerMatch AI

A FastAPI backend for storing jobs and candidates, retrieving jobs, and producing deterministic candidate-to-job recommendations. SQLite stores the demo data. The separate semantic search endpoint is unchanged by Phase 2.

## Setup and run

Use Python 3.14 and run commands from the project root. Create a virtual environment, install `requirements.txt`, then start the API:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.seed_jobs
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API. Run tests with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The seed script uses stable `seed_key` values, updates only company and remote status on existing jobs, and avoids duplicate inserts. It does not delete or recreate the database. For a database created before the additional columns existed, apply the migrations in order before seeding.

## Recommendation API

`POST /matches/rank` accepts `candidate_id`, `top_k` (default 5, range 1–100), `remote_only` (default false), and `strict_location` (optional). Existing requests containing only `candidate_id` and `top_k` still work. An unknown candidate returns 404; invalid parameters return 422.

### Eligibility filters

1. A job is excluded when its minimum experience exceeds the candidate's experience. A candidate with zero experience can match zero-experience jobs. A missing or negative candidate experience value is treated as zero; a missing or negative job requirement is excluded conservatively. The normal API schemas reject negative values.
2. `remote_only: true` keeps only jobs with `is_remote: true`. A `null` remote status is unknown and is excluded. With `remote_only: false`, all remote statuses are allowed.
3. `strict_location` compares the job's location text after trimming and ignoring case. It does not reinterpret city names or automatically include remote jobs. It is separate from the candidate's preferred location.

### Scoring and order

For each eligible job, the weights are 60% required-skill coverage, 25% preferred-role relevance, and 15% preferred-location relevance. The constants are in `app/services/matcher.py`.

- Skills are trimmed, case-insensitive, and deduplicated. The skill score is the percentage of distinct required skills present in the candidate's skills. Matched and missing skills are returned. A job with no required skills has `skill_score: null`; the skill factor is omitted.
- Role relevance compares distinct words and numbers in the preferred role with words and numbers in the job title. The score is the percentage of preferred-role tokens found in the title. For example, `AI Engineer` scores 100 against `Senior AI Engineer` and 50 against `Backend Engineer`.
- Location relevance is 100 for an exact normalized location match. If the candidate prefers a city, an explicitly remote job at another location scores 50 because it may be workable without being an exact city match. Other locations score 0. If the candidate prefers `Remote`, only `is_remote: true` scores 100; unknown remote status scores 0.
- An absent or blank role or location preference is neutral: its factor is omitted rather than scored zero. The final score is the weighted average over the applicable factors, rounded to two decimals. If no factors apply, the final score is 0 because there is no matching evidence.

Eligible jobs are sorted by descending final score and then ascending job ID. `top_k` is applied only after filtering and sorting. `total_eligible` counts all eligible jobs; `returned` counts the jobs in the response. The legacy `total` field also counts returned jobs. The legacy `match_score` remains the skill-only score, and `location_match` remains the exact-location flag.

### Example requests and responses

Create a candidate with `POST /candidates/`:

```json
{"name":"Demo","skills":["Python","SQL"],"experience":0,"preferred_role":"AI Engineer","preferred_location":"Remote"}
```

A successful response includes the assigned candidate `id` and the submitted fields. Use that ID in the ranking request:

```json
{"candidate_id":1,"top_k":2,"remote_only":true,"strict_location":" Remote "}
```

An illustrative response for one eligible, fully matching job is:

```json
{
  "candidate_id": 1,
  "total": 1,
  "total_eligible": 1,
  "returned": 1,
  "matches": [{
    "job_id": 10,
    "title": "AI Engineer",
    "company": null,
    "location": "Remote",
    "is_remote": true,
    "matched_skills": ["python", "sql"],
    "missing_skills": [],
    "skill_score": 100.0,
    "role_score": 100.0,
    "location_score": 100.0,
    "final_score": 100.0,
    "match_score": 100.0,
    "location_match": true
  }]
}
```

`GET /health` returns a status object. `GET /jobs/` lists saved jobs, and `GET /jobs/{job_id}` returns a single job or 404. For example, `GET /jobs/10` returns the stored job fields, including `id`, `title`, `description`, `skills`, `location`, `min_experience`, `company`, and `is_remote` when that ID exists. `POST /jobs/` creates a job using those fields except `id`.

## Current limits

The role score is token overlap, not semantic understanding. Location matching uses the stored text and a simple remote compatibility rule; it does not verify regional remote-work restrictions. Jobs with unknown remote status remain unknown. Phase 2 does not use embeddings or an LLM for ranking.

## Persistent semantic search (Phase 3)

For an existing SQLite database, run the additive migration, then backfill its jobs from the project root:

```powershell
.\.venv\Scripts\python.exe migrations\003_add_job_embeddings.py
.\.venv\Scripts\python.exe -m scripts.backfill_embeddings
```

The backfill prints generated and reused counts. A second run with unchanged job content should print `Generated: 0`. The first run may download the configured Sentence Transformers model; `EMBEDDING_MODEL` in `.env` selects the model. New jobs created through `POST /jobs/` or inserted by the seed script receive embeddings in the same database transaction. A model failure rolls back the new job. Direct database edits to title, description, or skills make the stored content hash stale; rerun backfill before searching. Company, location, and remote status do not change the embedding content.

Embeddings are stored as portable JSON arrays in `job_embeddings`, keyed by job ID and model name, with dimensions, a SHA-256 content hash, and an updated-at UTC timestamp. The service validates finite, nonzero vector values and dimensions and normalizes vectors before storage and comparison. The embedding model is cached once per model name per process. Changing `EMBEDDING_MODEL` requires a new backfill; vectors from different models are never compared.

Example request to `POST /matches/semantic`:

```json
{"query":"Python API engineering","top_k":5}
```

The response contains the query and ranked job results with `job_id`, `title`, `location`, and `similarity_score`. A blank query or a top-K outside 1–100 returns 422. If any job lacks a current embedding for the configured model, the endpoint returns 503 with a backfill instruction rather than returning an incomplete list. Model loading or encoding failures also return 503. No jobs returns an empty result list.

Cosine similarity is computed by scanning the persisted vectors in memory. This is appropriate for the current small demo dataset, but search cost grows with the number of jobs. Embedding generation during job creation is synchronous and can delay requests; a production system would use a durable background workflow and a larger-scale search index. The personalized ranking formula and separate `/matches/rank` endpoint do not use embeddings.

## Unified recommendations (Phase 4)

`POST /matches/recommend` uses **filter-first retrieval**. It accepts `candidate_id`, optional `query`, `top_k` (1–20, default 5), optional `retrieval_k` or `candidate_count` (two names for the same retrieval depth), `remote_only`, and `strict_location`. Specify only one retrieval-depth name. It must be at least `top_k` and at most 100; the default is `top_k * 5`. When query is omitted, the service deterministically joins the candidate's preferred role and sorted, normalized skills. A blank effective query returns 422.

Experience, remote-only, and strict-location eligibility use the existing Phase 2 rules before semantic retrieval. Unknown remote status fails `remote_only: true`. A preferred role or location affects ranking, not eligibility. If no jobs are eligible, the endpoint returns 200 with zero counts and an empty list.

The service validates **all eligible jobs** for active-model embeddings, content hashes, and consistent vector dimensions before searching. It does not validate ineligible jobs. The existing `/matches/semantic` endpoint still validates all jobs it searches. A missing or stale eligible embedding or model failure returns 503 with no partial recommendations. The query is encoded once; job embeddings are read from SQLite and never regenerated by a search request.

Eligible jobs are first sorted by cosine similarity and job ID, and up to `retrieval_k` are retained. These candidates are reranked by a weighted average: semantic 35%, skills 40%, role 15%, and location 10%. Weights are constants in `app/services/recommendation.py`. Raw cosine similarity in [-1, 1] becomes a 0–100 semantic score by `50 * (cosine + 1)`, clamped to the range. Skill, role, and location scores reuse the Phase 2 matcher. A factor with no available evidence, such as an unspecified preferred role or no required job skills, is omitted from the denominator. Final scores are rounded to two decimals and ties use ascending job ID. The response includes the eligible, retrieved, and returned counts plus a deterministic reason based on these factors.

Example request using the existing demo candidate:

```json
{"candidate_id":2,"top_k":3,"retrieval_k":10,"remote_only":true}
```

On the current demo database this returned HTTP 200 with `query_used` of `Role: AI Engineer. Skills: fastapi, python, sql`, `total_eligible: 1`, `retrieved_count: 1`, and `returned_count: 1`. The recommendation was Data Analyst (job 3), with semantic 77.33, skill 66.67, role 0, location 100, and final score 63.73. Results depend on the stored jobs and embedding model.

The current implementation scans eligible vectors in memory and computes scores in Python. That is practical for this small demo but will not scale like an indexed vector search service. Reranking only the retrieved candidates means a job outside the semantic retrieval depth cannot win on skills or preferences; increase `retrieval_k` to explore that tradeoff. This endpoint does not use an LLM, and it does not change `/matches/rank` or `/matches/semantic`.

## Career agent with Groq (Phase 5)

Install the requirements and apply the additive conversation migration once to an existing database:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe migrations\004_add_conversations.py
```

Create a local `.env` file from `.env.example` and set `GROQ_API_KEY` there. Keep `.env` out of version control. `GROQ_MODEL` defaults to `openai/gpt-oss-120b`; the `openai/` prefix is Groq's model ID, and requests use the official Groq SDK and Groq API. No OpenAI API key or billing account is used. `LLM_TIMEOUT_SECONDS` defaults to 20 (maximum 60), and `LLM_MAX_RETRIES` defaults to 1 (maximum 2). An absent Groq key returns clearly labeled deterministic recommendations.

`POST /agent/chat` accepts a candidate ID, optional session ID, and message:

```json
{"candidate_id":2,"session_id":null,"message":"Find Python AI jobs suitable for me"}
```

The response includes `session_id`, `answer`, `recommended_jobs` with verified database IDs and factual explanations, `tools_used`, and `source`. `source` is `llm` when a valid Groq tool-and-answer sequence completed, or `fallback` when deterministic recommendations were used. Send the returned session ID with the same candidate ID for follow-up requests such as `Only show remote ones` and `Which one matches my SQL skills best?`. An unknown session returns 404; a session belonging to another candidate returns 403.

The agent offers three read-only tools: `get_candidate_profile`, `search_jobs`, and `recommend_jobs`. Groq selects a function and supplies JSON arguments; Python validates the tool name, argument schema, and candidate ID, then runs the existing search and recommendation services. At most three calls are executed per request. Tool-enabled Groq turns cannot use strict structured output, so the final answer is requested separately without tools using strict JSON schema output, then validated again with Pydantic. Candidate and job facts returned to the user are reconstructed from database records; model-authored job facts are not trusted. The API stores only user and assistant messages and compact search constraints, not API keys, tool transcripts, or private reasoning.

Timeouts, rate limits, provider errors, missing keys, and malformed final output cause a labeled deterministic fallback. Invalid tool names or arguments and candidate ID mismatches are rejected. The fallback can use the Phase 2 deterministic ranker if embeddings are missing or stale. This keeps the chat route usable, but fallback ordering may differ from semantic recommendations. Conversation sessions and messages are stored in SQLite in order; the prompt loads only the eight most recent turns. There is no automatic retention or deletion policy yet, and the API has no real user authentication: candidate IDs alone are not secure ownership proof. Add authentication, authorization, retention controls, and a durable background workflow before using real candidate data in production. The in-memory embedding scan and synchronous provider calls are intended for a small interview demo.

The selected Groq model is listed as supporting tool use and strict JSON schema responses, but Groq currently does not combine both in one request. The free tier has rate and token limits that vary by account; a multi-step agent request can consume several Groq requests. Check the limits for your account and keep fallback handling enabled.

## Evaluation and reliability (Phase 6)

Run these commands from the project root. Retrieval evaluation and the benchmark read the existing database; agent-quality evaluation uses a separate in-memory SQLite database and a fake embedding model. None of these commands calls Groq.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m scripts.evaluate_retrieval
.\.venv\Scripts\python.exe -m scripts.evaluate_agent_quality
.\.venv\Scripts\python.exe -m scripts.benchmark_local --requests 30
.\.venv\Scripts\python.exe -m scripts.build_evaluation_report --tests-passed 101
```

Use the test count actually printed by your run for `--tests-passed`. The scripts write `reports/phase6_retrieval.json`, `reports/phase6_agent_quality.json`, `reports/phase6_latency.json`, and `reports/phase6_report.md`.

`data/evaluation_cases.json` contains four provisional relevance judgments based on the current demo job IDs and candidate 2. These labels are **not independently verified ground truth**. The evaluator checks that each referenced job still has the expected title and is eligible under the case filters; it fails rather than silently scoring a changed dataset. It compares semantic retrieval with the final personalized ordering over the same eligible pool. Precision@3 counts distinct hits over three slots, Recall@3 counts distinct labeled relevant jobs recovered, and MRR uses the full eligible ranking. Duplicate predictions are deduplicated. With no relevant labels, Recall and reciprocal rank are undefined and omitted from averages; invalid K raises an error.

The offline agent checks verify tool dispatch, valid IDs, hard filters, database facts, deterministic explanations, Pydantic response shape, follow-up memory, fallback, and blocked unauthorized tools. The scripted tool-dispatch result does not measure the live model's tool-choice accuracy. Malicious job descriptions remain data: current tool payloads do not send descriptions to Groq, and application code rejects unknown or cross-candidate tools. These checks cover known factual fields and explanation templates; they do not prove arbitrary model text is grounded.

Groq's official SDK handles bounded retries according to `LLM_MAX_RETRIES` (0–2 in this app). Mocked transport tests confirm a timeout and 5xx are retried once when configured, a 429 honors `Retry-After`, and a permanent 400 is not retried. The agent returns a labeled deterministic fallback for provider failures or invalid structured output; malformed or unauthorized tool calls are rejected. Never print the `.env` key or full candidate data while diagnosing failures.

API logs contain a generated request ID, route template, status, monotonic total duration, and stage times where measured (`embedding_retrieval`, `ranking`, `provider`). The response includes `X-Request-ID`. Logs omit bodies, credentials, conversation text, and full profiles. The benchmark uses in-process FastAPI requests to `/matches/rank` and `/matches/recommend`, with one warmup per endpoint and 30 measured calls by default; it reports nearest-rank p95, median p50, throughput, and error rate. It sends **no live Groq traffic**. Its latency is a local baseline, not a concurrent production load test or a Groq latency measurement.

The current demo remains unsuitable for production candidate data without authentication, access controls, retention/deletion controls, and a larger independently labeled evaluation set. Do not change the ranking weights based solely on these four provisional cases.
