
from typing import Dict

from src.generation.answer_generator import generate_answer
from src.retrieval.vector_store import search_similar_chunks
from src.utils.logger import get_logger

logger = get_logger(__name__)


def ask_question(
    question: str,
    top_k: int = 4,
) -> Dict:
    """
    Execute the complete RAG question-answering workflow.

    Steps:
        1. Validate the question.
        2. Retrieve relevant document chunks.
        3. Generate an answer using retrieved context.
        4. Return answer and source references.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    logger.info("Received question: %s", question)

    # Step 1: Retrieve relevant document chunks.
    retrieved_chunks = search_similar_chunks(
        query=question,
        top_k=top_k,
    )

    logger.info(
        "Retrieved %d relevant chunks.",
        len(retrieved_chunks),
    )

    # Step 2: Generate an answer using retrieved context.
    result = generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks,
    )

    # Step 3: Return the complete response.
    response = {
        "question": question,
        "answer": result["answer"],
        "sources": result["sources"],
        "model": result["model"],
        "retrieved_chunks": len(retrieved_chunks),
    }

    logger.info("RAG pipeline completed.")

    return response
