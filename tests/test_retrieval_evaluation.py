import pytest

from evaluation.evaluate_retrieval import calculate_retrieval_metrics


def test_retrieval_metrics_calculated_correctly():
    """Test calculation of aggregate retrieval metrics."""

    results = [
        {
            "hit": 1,
            "precision_at_k": 1.0,
            "reciprocal_rank": 1.0,
        },
        {
            "hit": 1,
            "precision_at_k": 0.5,
            "reciprocal_rank": 0.5,
        },
        {
            "hit": 0,
            "precision_at_k": 0.0,
            "reciprocal_rank": 0.0,
        },
    ]

    metrics = calculate_retrieval_metrics(
        results=results,
        top_k=4,
    )

    assert metrics["total_questions"] == 3
    assert metrics["top_k"] == 4
    assert metrics["hit_rate_at_k"] == pytest.approx(2 / 3)
    assert metrics["precision_at_k"] == pytest.approx(0.5)
    assert metrics["mean_reciprocal_rank"] == pytest.approx(0.5)


def test_empty_evaluation_results_rejected():
    """Test that empty evaluation results raise an error."""

    with pytest.raises(
        ValueError,
        match="Evaluation results cannot be empty.",
    ):
        calculate_retrieval_metrics([], top_k=4)