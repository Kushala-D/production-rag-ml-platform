from typing import List, Dict

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils.config import CHUNK_SIZE, CHUNK_OVERLAP
from src.utils.logger import get_logger

logger = get_logger(__name__)


def split_documents(
    documents: List[Dict],
) -> List[Dict]:
    """
    Split extracted PDF pages into smaller overlapping chunks.
    Preserve source and page metadata for citations.
    """

    if not documents:
        logger.warning("No documents provided for splitting.")
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []

    for document in documents:
        text_chunks = splitter.split_text(document["text"])

        for chunk_number, chunk_text in enumerate(text_chunks, start=1):
            chunks.append(
                {
                    "text": chunk_text,
                    "metadata": {
                        **document["metadata"],
                        "chunk": chunk_number,
                    },
                }
            )

    logger.info(
        "Created %d chunks from %d extracted pages",
        len(chunks),
        len(documents),
    )

    return chunks