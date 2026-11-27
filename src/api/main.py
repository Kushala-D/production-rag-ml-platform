
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File

from src.api.schemas import (
    QuestionRequest,
    QuestionResponse,
    IngestionResponse,
)
from src.rag_pipeline import ask_question
from src.ingestion.pdf_loader import load_pdf
from src.ingestion.text_splitter import split_documents
from src.retrieval.vector_store import add_documents_to_vector_store
from src.utils.config import APP_NAME, DOCUMENTS_PATH
from src.utils.logger import get_logger

logger = get_logger(__name__)

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024

app = FastAPI(
    title=APP_NAME,
    description="A production-oriented Retrieval-Augmented Generation API.",
    version="1.0.0",
)


@app.get("/")
def root():
    """Return basic API information."""

    return {
        "message": "Welcome to the Production RAG Platform API",
        "status": "running",
        "version": "1.0.0",
    }


@app.get("/health")
def health_check():
    """Check whether the API application is running."""

    return {
        "status": "healthy",
        "application": APP_NAME,
    }


@app.post("/ask", response_model=QuestionResponse)
def ask(request: QuestionRequest):
    """Accept a question and return a RAG-generated answer."""

    try:
        logger.info("API received a question.")

        result = ask_question(
            question=request.question,
            top_k=request.top_k,
        )

        return result

    except ValueError as error:
        logger.warning("Invalid question request: %s", error)
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except RuntimeError as error:
        logger.error("RAG configuration error: %s", error)
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    except Exception:
        logger.exception("Unexpected error while processing question.")
        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred while processing the question.",
        )


@app.post("/ingest", response_model=IngestionResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF, extract its text, split it into chunks,
    and add its embeddings to the existing FAISS index.
    """

    saved_path = None
    file_saved = False

    try:
        # Validate the uploaded filename.
        if not file.filename:
            raise HTTPException(
                status_code=400,
                detail="A filename is required.",
            )

        filename = Path(file.filename).name

        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are supported.",
            )

        # Prevent overwriting an existing document.
        DOCUMENTS_PATH.mkdir(parents=True, exist_ok=True)

        saved_path = DOCUMENTS_PATH / filename

        if saved_path.exists():
            raise HTTPException(
                status_code=409,
                detail="A document with this filename already exists.",
            )

        # Read and validate the uploaded file.
        file_content = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)

        if len(file_content) > MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="PDF file exceeds the 10 MB upload limit.",
            )

        if not file_content.startswith(b"%PDF-"):
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is not a valid PDF.",
            )

        # Save the PDF.
        saved_path.write_bytes(file_content)
        file_saved = True

        logger.info("Saved uploaded PDF: %s", filename)

        # Extract text from the PDF.
        documents = load_pdf(saved_path)

        if not documents:
            raise HTTPException(
                status_code=422,
                detail="No extractable text was found in the PDF.",
            )

        # Split extracted text into chunks.
        chunks = split_documents(documents)

        if not chunks:
            raise HTTPException(
                status_code=422,
                detail="No text chunks could be generated from the PDF.",
            )

        # Add new embeddings without replacing existing vectors.
        indexing_result = add_documents_to_vector_store(chunks)

        logger.info(
            "PDF ingestion completed: %s, pages: %d, chunks: %d",
            filename,
            len(documents),
            len(chunks),
        )

        return {
            "filename": filename,
            "pages_processed": len(documents),
            "chunks_added": indexing_result["chunks_added"],
            "total_vectors": indexing_result["total_vectors"],
            "message": "PDF uploaded and indexed successfully.",
        }

    except HTTPException:
        if file_saved and saved_path and saved_path.exists():
            saved_path.unlink()
        raise

    except ValueError as error:
        if file_saved and saved_path and saved_path.exists():
            saved_path.unlink()

        logger.warning("PDF ingestion validation error: %s", error)

        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception:
        if file_saved and saved_path and saved_path.exists():
            saved_path.unlink()

        logger.exception("Unexpected error during PDF ingestion.")

        raise HTTPException(
            status_code=500,
            detail="An unexpected error occurred during PDF ingestion.",
        )

    finally:
        await file.close()
