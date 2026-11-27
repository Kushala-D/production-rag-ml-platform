from typing import List, Optional

from pydantic import BaseModel, Field


class QuestionRequest(BaseModel):
    """
    Request schema for submitting a question.
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Question to ask the RAG system.",
    )

    top_k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Number of document chunks to retrieve.",
    )


class SourceReference(BaseModel):
    """
    Reference to a source document and page.
    """

    source: str
    page: int


class QuestionResponse(BaseModel):
    """
    Response schema containing the generated answer.
    """

    question: str
    answer: str
    sources: List[SourceReference]
    model: Optional[str] = None
    retrieved_chunks: int

class IngestionResponse(BaseModel):
    """
    Response schema returned after successful PDF ingestion.
    """

    filename: str
    pages_processed: int
    chunks_added: int
    total_vectors: int
    message: str
