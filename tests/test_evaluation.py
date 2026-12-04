import pytest

from app.services.evaluation import mean_defined, precision_at_k, recall_at_k, reciprocal_rank


def test_precision_recall_and_reciprocal_rank():
    predicted = [4, 2, 3, 1]
    relevant = [2, 3, 7]
    assert precision_at_k(predicted, relevant, 3) == pytest.approx(2 / 3)
    assert recall_at_k(predicted, relevant, 3) == pytest.approx(2 / 3)
    assert reciprocal_rank(predicted, relevant) == 0.5


def test_duplicates_do_not_inflate_metrics():
    assert precision_at_k([2, 2, 3], [2, 3, 3], 3) == pytest.approx(2 / 3)
    assert recall_at_k([2, 2, 3], [2, 3], 3) == 1.0
    assert reciprocal_rank([9, 9, 2], [2]) == 0.5


def test_empty_results_and_no_relevance_labels():
    assert precision_at_k([], [2], 3) == 0
    assert recall_at_k([], [2], 3) == 0
    assert reciprocal_rank([], [2]) == 0
    assert precision_at_k([2], [], 3) == 0
    assert recall_at_k([2], [], 3) is None
    assert reciprocal_rank([2], []) is None
    assert mean_defined([None, 0.5, 1.0]) == 0.75
    assert mean_defined([None]) is None


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "3"])
def test_invalid_k(k):
    with pytest.raises(ValueError):
        precision_at_k([1], [1], k)
    with pytest.raises(ValueError):
        recall_at_k([1], [1], k)


def test_invalid_job_ids():
    with pytest.raises(ValueError):
        precision_at_k([0], [1], 3)
    with pytest.raises(ValueError):
        reciprocal_rank([1], [True])
