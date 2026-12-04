"""Read-only in-process HTTP benchmark; never calls Groq."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

from fastapi.testclient import TestClient

from app.main import app

ROOT = Path(__file__).resolve().parents[1]


def percentile(values: list[float], percentile_value: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile_value * len(ordered)) - 1)]


def measure(client: TestClient, endpoint: str, payload: dict, count: int) -> dict:
    samples = []
    errors = 0
    client.post(endpoint, json=payload)  # Warm model and caches; exclude this request.
    batch_started = perf_counter()
    for _ in range(count):
        started = perf_counter()
        response = client.post(endpoint, json=payload)
        samples.append((perf_counter() - started) * 1000)
        errors += response.status_code >= 400
    elapsed = perf_counter() - batch_started
    return {"requests": count, "errors": errors, "error_rate": errors / count,
            "p50_ms": round(median(samples), 3),
            "p95_ms": round(percentile(samples, 0.95), 3),
            "throughput_requests_per_second": round(count / elapsed, 3)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-id", type=int, default=2)
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "phase6_latency.json")
    args = parser.parse_args()
    if not 1 <= args.requests <= 200:
        parser.error("--requests must be between 1 and 200")
    payload = {"candidate_id": args.candidate_id, "top_k": 3}
    with TestClient(app) as client:
        report = {"mode": "in_process_read_only_no_groq", "candidate_id": args.candidate_id,
                  "warmup_requests_per_endpoint": 1,
                  "endpoints": {
                      "/matches/rank": measure(client, "/matches/rank", payload, args.requests),
                      "/matches/recommend": measure(client, "/matches/recommend", payload, args.requests),
                  },
                  "live_groq_latency": None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
