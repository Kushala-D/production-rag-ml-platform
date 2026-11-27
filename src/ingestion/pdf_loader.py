from pathlib import Path
from typing import List, Dict

from pypdf import PdfReader

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_pdf(file_path: str | Path) -> List[Dict]:
    """
    Extract text from a PDF file page by page.

    Returns:
        A list of dictionaries containing page text and metadata.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    logger.info("Loading PDF: %s", file_path.name)

    reader = PdfReader(str(file_path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            documents.append(
                {
                    "text": text.strip(),
                    "metadata": {
                        "source": file_path.name,
                        "page": page_number,
                    },
                }
            )

    logger.info(
        "Extracted text from %d pages out of %d pages",
        len(documents),
        len(reader.pages),
    )

    if not documents:
        logger.warning("No extractable text found in PDF: %s", file_path.name)

    return documents