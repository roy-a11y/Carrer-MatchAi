import pytest

from scripts.benchmark_local import percentile


def test_percentile_nearest_rank_and_empty():
    assert percentile([], 0.95) is None
    assert percentile([5, 1, 3, 2, 4], 0.5) == 3
    assert percentile([5, 1, 3, 2, 4], 0.95) == 5
