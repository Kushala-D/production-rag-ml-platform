
import json
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np

from src.retrieval.embeddings import generate_embeddings
from src.utils.config import TOP_K, VECTOR_STORE_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)

INDEX_FILE = VECTOR_STORE_PATH / "faiss.index"
METADATA_FILE = VECTOR_STORE_PATH / "metadata.json"


def build_vector_store(chunks: List[Dict]) -> None:
    """
    Generate embeddings and save them in a FAISS index.
    Store chunk metadata separately for source citations.
    """

    if not chunks:
        raise ValueError("Cannot build a vector store from empty chunks.")

    texts = [chunk["text"] for chunk in chunks]
    embeddings = generate_embeddings(texts)

    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Inner product on normalized vectors gives cosine similarity.
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_FILE))

    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)

    logger.info(
        "FAISS vector store saved. Vectors: %d, Dimensions: %d",
        index.ntotal,
        index.d,
    )


def load_vector_store():
    """
    Load the saved FAISS index and its corresponding metadata.
    """

    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {INDEX_FILE}. Build it first."
        )

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Vector metadata not found: {METADATA_FILE}."
        )

    index = faiss.read_index(str(INDEX_FILE))

    with open(METADATA_FILE, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    if index.ntotal != len(metadata):
        raise ValueError(
            "FAISS index and metadata counts do not match."
        )

    logger.info(
        "Loaded FAISS index with %d vectors.",
        index.ntotal,
    )

    return index, metadata



def search_similar_chunks(
    query: str,
    top_k: int = TOP_K,
) -> List[Dict]:
    """
    Retrieve relevant chunks and expand context using adjacent
    chunks from the same source document and page.
    """

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    index, metadata = load_vector_store()

    query_embedding = generate_embeddings([query])
    query_embedding = np.asarray(query_embedding, dtype=np.float32)

    number_of_results = min(top_k, index.ntotal)

    scores, indices = index.search(
        query_embedding,
        number_of_results,
    )

    # Collect directly retrieved chunks.
    retrieved_results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue

        retrieved_results.append(
            {
                **metadata[int(idx)],
                "score": float(score),
            }
        )

    # Build a lookup for chunks belonging to the same source and page.
    chunk_lookup = {}

    for chunk in metadata:
        chunk_metadata = chunk.get("metadata", {})

        source = chunk_metadata.get("source")
        page = chunk_metadata.get("page")
        chunk_number = chunk_metadata.get("chunk")

        if source is not None and page is not None and chunk_number is not None:
            key = (source, page, chunk_number)
            chunk_lookup[key] = chunk

    # Expand each retrieved chunk with its immediate neighbors.
    expanded_results = []
    seen_chunks = {}

    for result in retrieved_results:
        chunk_metadata = result.get("metadata", {})

        source = chunk_metadata.get("source")
        page = chunk_metadata.get("page")
        chunk_number = chunk_metadata.get("chunk")

        if (
            source is None
            or page is None
            or not isinstance(chunk_number, int)
        ):
            candidates = [(result, True)]
        else:
            candidates = []

            for number in (
                chunk_number - 1,
                chunk_number,
                chunk_number + 1,
            ):
                neighbor = chunk_lookup.get(
                    (source, page, number)
                )

                if neighbor is not None:
                    candidates.append(
                        (
                            neighbor,
                            number == chunk_number,
                        )
                    )

        for candidate, directly_retrieved in candidates:
            candidate_metadata = candidate.get("metadata", {})

            source = candidate_metadata.get(
            "source", candidate.get("source")
            )
            page = candidate_metadata.get(
            "page", candidate.get("page")
            )
            chunk_number = candidate_metadata.get(
            "chunk", candidate.get("chunk")
            )

            if source is None or page is None or not isinstance(chunk_number, int):
                key = ("retrieved", id(candidate))
            else:
                key = (source, page, chunk_number)

            if key in seen_chunks:
                # Preserve the similarity score if this chunk
                # is also directly retrieved by FAISS.
                if directly_retrieved:
                    position = seen_chunks[key]
                    expanded_results[position] = {
                        **candidate,
                        "score": result["score"],
                    }

                continue

            candidate_result = dict(candidate)

            if directly_retrieved:
                candidate_result["score"] = result["score"]

            seen_chunks[key] = len(expanded_results)
            expanded_results.append(candidate_result)

    logger.info(
        "Retrieved %d relevant chunks and expanded context to %d chunks.",
        len(retrieved_results),
        len(expanded_results),
    )

    return expanded_results


def add_documents_to_vector_store(chunks: List[Dict]) -> Dict:
    """
    Add new document chunks to the existing FAISS index
    without removing previously indexed documents.
    """

    if not chunks:
        raise ValueError("Cannot add empty chunks to the vector store.")

    # Load the existing index and metadata.
    index, metadata = load_vector_store()

    # Extract text from the new chunks.
    texts = [chunk["text"] for chunk in chunks]

    # Generate embeddings for the new chunks.
    embeddings = generate_embeddings(texts)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    # Ensure the new embeddings match the existing index dimensions.
    if embeddings.shape[1] != index.d:
        raise ValueError(
            "Embedding dimensions do not match the existing FAISS index."
        )

    # Add new vectors to the existing index.
    index.add(embeddings)

    # Append new metadata records.
    metadata.extend(chunks)

    # Save the updated index.
    faiss.write_index(index, str(INDEX_FILE))

    # Save the updated metadata.
    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    logger.info(
        "Added %d chunks. Total vectors: %d",
        len(chunks),
        index.ntotal,
    )

    return {
        "chunks_added": len(chunks),
        "total_vectors": index.ntotal,
    }
