"""Pure retrieval metrics. Labels are supplied by the caller, never inferred here."""
from collections.abc import Iterable


def _unique_ids(ids: Iterable[int]) -> list[int]:
    result: list[int] = []
    seen: set[int] = set()
    for job_id in ids:
        if isinstance(job_id, bool) or not isinstance(job_id, int) or job_id <= 0:
            raise ValueError("Job IDs must be positive integers")
        if job_id not in seen:
            seen.add(job_id)
            result.append(job_id)
    return result


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("K must be a positive integer")


def precision_at_k(predicted: Iterable[int], relevant: Iterable[int], k: int) -> float:
    """Unique hits divided by K; unfilled slots count as misses."""
    _validate_k(k)
    predictions = _unique_ids(predicted)[:k]
    labels = set(_unique_ids(relevant))
    return len(set(predictions) & labels) / k


def recall_at_k(predicted: Iterable[int], relevant: Iterable[int], k: int) -> float | None:
    """None means recall is undefined because no jobs were labeled relevant."""
    _validate_k(k)
    predictions = set(_unique_ids(predicted)[:k])
    labels = set(_unique_ids(relevant))
    return len(predictions & labels) / len(labels) if labels else None


def reciprocal_rank(predicted: Iterable[int], relevant: Iterable[int]) -> float | None:
    """Reciprocal rank of the first relevant unique job; None for no labels."""
    predictions = _unique_ids(predicted)
    labels = set(_unique_ids(relevant))
    if not labels:
        return None
    return next((1 / rank for rank, job_id in enumerate(predictions, 1) if job_id in labels), 0.0)


def mean_defined(values: Iterable[float | None]) -> float | None:
    defined = [value for value in values if value is not None]
    return sum(defined) / len(defined) if defined else None
