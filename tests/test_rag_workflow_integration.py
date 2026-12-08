import numpy as np

from src.ingestion import pdf_loader, text_splitter
from src.retrieval import vector_store
import src.rag_pipeline as rag_module


def test_end_to_end_rag_workflow(monkeypatch, tmp_path):
    """Test PDF loading through retrieval and mocked answer generation."""

    # Create a temporary PDF file.
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 test content")

    # Mock PDF parsing while using the real PDF loader.
    class FakePage:
        def extract_text(self):
            return (
                "Attention is a mechanism used in Transformer models. "
                "It helps the model focus on relevant information. "
            ) * 15

    class FakePdfReader:
        def __init__(self, file_path):
            self.pages = [FakePage()]

    monkeypatch.setattr(pdf_loader, "PdfReader", FakePdfReader)

    # Use smaller chunks to ensure the real splitter creates multiple chunks.
    monkeypatch.setattr(text_splitter, "CHUNK_SIZE", 100)
    monkeypatch.setattr(text_splitter, "CHUNK_OVERLAP", 20)

    # Redirect FAISS files to the temporary test directory.
    vector_store_path = tmp_path / "vector_store"

    monkeypatch.setattr(
        vector_store,
        "VECTOR_STORE_PATH",
        vector_store_path,
    )
    monkeypatch.setattr(
        vector_store,
        "INDEX_FILE",
        vector_store_path / "faiss.index",
    )
    monkeypatch.setattr(
        vector_store,
        "METADATA_FILE",
        vector_store_path / "metadata.json",
    )

    # Mock embeddings but retain the real FAISS storage and retrieval.
    def fake_embeddings(texts):
        if texts == ["What is attention?"]:
            return np.array([[1.0, 0.0]], dtype=np.float32)

        embeddings = np.zeros((len(texts), 2), dtype=np.float32)
        embeddings[0] = [1.0, 0.0]

        for index in range(1, len(texts)):
            embeddings[index] = [0.0, 1.0]

        return embeddings

    monkeypatch.setattr(
        vector_store,
        "generate_embeddings",
        fake_embeddings,
    )

    # Mock only the final LLM answer generation.
    monkeypatch.setattr(
        rag_module,
        "generate_answer",
        lambda question, retrieved_chunks: {
            "answer": "Attention helps Transformers focus on relevant information.",
            "sources": ["sample.pdf"],
            "model": "mock-model",
        },
    )

    # Step 1: Load the PDF using the real PDF loader.
    documents = pdf_loader.load_pdf(pdf_path)

    assert len(documents) == 1
    assert documents[0]["metadata"]["source"] == "sample.pdf"

    # Step 2: Split the extracted text using the real text splitter.
    chunks = text_splitter.split_documents(documents)

    assert len(chunks) > 1
    assert all("text" in chunk for chunk in chunks)

    # Step 3: Build the real FAISS vector store.
    vector_store.build_vector_store(chunks)

    assert vector_store.INDEX_FILE.exists()
    assert vector_store.METADATA_FILE.exists()

    # Step 4: Run the RAG pipeline with real similarity retrieval.
    result = rag_module.ask_question(
        question="What is attention?",
        top_k=2,
    )

    retrieved_chunks = vector_store.search_similar_chunks(
        "What is attention?",
        top_k=2,
    )

    assert len(retrieved_chunks) >= 2
    assert all(
        chunk["metadata"]["source"] == "sample.pdf"
        for chunk in retrieved_chunks
    )
    assert all(
        chunk["metadata"]["page"] == 1
        for chunk in retrieved_chunks
    )

    # Step 5: Validate the complete workflow.
    assert result["question"] == "What is attention?"
    assert result["answer"] == (
        "Attention helps Transformers focus on relevant information."
    )
    assert result["sources"] == ["sample.pdf"]
    assert result["model"] == "mock-model"
    assert result["retrieved_chunks"] == len(
    vector_store.search_similar_chunks(
        "What is attention?",
        top_k=2,
    )
)