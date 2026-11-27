from typing import List

from sentence_transformers import SentenceTransformer

from src.utils.config import EMBEDDING_MODEL
from src.utils.logger import get_logger

logger = get_logger(__name__)

_model = None


def get_embedding_model() -> SentenceTransformer:
    """
    Load the embedding model once and reuse it.
    """

    global _model

    if _model is None:
        logger.info("Loading embedding model: %s", EMBEDDING_MODEL)
        _model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Embedding model loaded successfully.")

    return _model


def generate_embeddings(texts: List[str]):
    """
    Convert a list of text chunks into numerical embeddings.
    """

    if not texts:
        raise ValueError("Cannot generate embeddings for an empty text list.")

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    logger.info(
        "Generated embeddings for %d text chunks. Shape: %s",
        len(texts),
        embeddings.shape,
    )

    return embeddings