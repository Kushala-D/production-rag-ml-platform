
import json
import mlflow
from pathlib import Path

from src.retrieval.vector_store import search_similar_chunks
from src.utils.logger import get_logger
from src.utils.config import EMBEDDING_MODEL
from datetime import datetime

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "evaluation" / "retrieval_dataset.json"

TOP_K = 4

MLFLOW_TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

MLFLOW_EXPERIMENT_NAME = "Production RAG Retrieval Evaluation"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

def calculate_retrieval_metrics(results, top_k):
    """
    Calculate aggregate retrieval evaluation metrics.
    """

    if not results:
        raise ValueError("Evaluation results cannot be empty.")

    total_questions = len(results)

    hit_rate = sum(
        item["hit"] for item in results
    ) / total_questions

    precision = sum(
        item["precision_at_k"] for item in results
    ) / total_questions

    mean_reciprocal_rank = sum(
        item["reciprocal_rank"] for item in results
    ) / total_questions

    return {
        "total_questions": total_questions,
        "top_k": top_k,
        "hit_rate_at_k": hit_rate,
        "precision_at_k": precision,
        "mean_reciprocal_rank": mean_reciprocal_rank,
    }

def evaluate_retrieval():
    """
    Evaluate document retrieval using a labeled question dataset.
    """

    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    total_questions = len(dataset)

    if total_questions == 0:
        raise ValueError("Evaluation dataset is empty.")

    total_hits = 0
    total_precision = 0.0
    total_reciprocal_rank = 0.0

    results = []

    for item in dataset:
        question = item["question"]
        expected_source = item["expected_source"]

        retrieved_chunks = search_similar_chunks(
            query=question,
            top_k=TOP_K,
        )

        retrieved_sources = [
            chunk["metadata"]["source"]
            for chunk in retrieved_chunks
        ]

        relevant_ranks = [
            rank
            for rank, source in enumerate(retrieved_sources, start=1)
            if source == expected_source
        ]

        hit = 1 if relevant_ranks else 0

        precision = (
            sum(
                1
                for source in retrieved_sources
                if source == expected_source
            )
            / TOP_K
        )

        reciprocal_rank = (
            1 / relevant_ranks[0]
            if relevant_ranks
            else 0.0
        )

        total_hits += hit
        total_precision += precision
        total_reciprocal_rank += reciprocal_rank

        results.append(
            {
                "question": question,
                "expected_source": expected_source,
                "retrieved_sources": retrieved_sources,
                "hit": hit,
                "precision_at_k": precision,
                "reciprocal_rank": reciprocal_rank,
            }
        )

        logger.info(
            "Question evaluated | Hit: %d | Precision@%d: %.4f | MRR: %.4f",
            hit,
            TOP_K,
            precision,
            reciprocal_rank,
        )

    metrics = {
        "total_questions": total_questions,
        "top_k": TOP_K,
        "hit_rate_at_k": total_hits / total_questions,
        "precision_at_k": total_precision / total_questions,
        "mean_reciprocal_rank": (
            total_reciprocal_rank / total_questions
        ),
    }

    evaluation_output = {
        "evaluation_timestamp": datetime.now().isoformat(),
        "metrics": metrics,
        "question_results": results,
    }

    output_path = (
        PROJECT_ROOT
        / "evaluation"
        / "retrieval_evaluation_results.json"
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            evaluation_output,
            file,
            indent=4,
            ensure_ascii=False,
        )

        # Track evaluation results using MLflow.
    with mlflow.start_run():

        # Log experiment parameters.
        mlflow.log_param("top_k", TOP_K)
        mlflow.log_param("embedding_model", EMBEDDING_MODEL)
        mlflow.log_param("evaluation_dataset", DATASET_PATH.name)

        # Log retrieval performance metrics.
        mlflow.log_metrics({
            "hit_rate_at_k": metrics["hit_rate_at_k"],
            "precision_at_k": metrics["precision_at_k"],
            "mean_reciprocal_rank": metrics["mean_reciprocal_rank"],
        })

        # Save evaluation files as MLflow artifacts.
        mlflow.log_artifact(
            str(DATASET_PATH),
            artifact_path="evaluation",
        )

        mlflow.log_artifact(
            str(output_path),
            artifact_path="evaluation",
        )

        logger.info("MLflow experiment run completed.")

    logger.info("Evaluation results saved to: %s", output_path)

    print("\nRETRIEVAL EVALUATION RESULTS")
    print("-" * 40)

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    return metrics, results


if __name__ == "__main__":
    evaluate_retrieval()
