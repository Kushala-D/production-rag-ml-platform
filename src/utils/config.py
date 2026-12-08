
import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables from project root
load_dotenv(PROJECT_ROOT / ".env")


def _get_int(name: str, default: int, minimum: int = 0) -> int:
    """Read and validate an integer environment variable."""
    value = os.getenv(name, str(default))

    try:
        result = int(value)
    except ValueError as error:
        raise ValueError(
            f"{name} must be an integer. Received: {value!r}"
        ) from error

    if result < minimum:
        raise ValueError(
            f"{name} must be >= {minimum}. Received: {result}"
        )

    return result


# Application settings
APP_NAME = os.getenv(
    "APP_NAME", "Production RAG Platform"
).strip()

APP_ENV = os.getenv("APP_ENV", "development").strip().lower()

if APP_ENV not in {"development", "testing", "production"}:
    raise ValueError(
        "APP_ENV must be development, testing, or production."
    )

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").strip().upper()

if LOG_LEVEL not in logging.getLevelNamesMapping():
    raise ValueError(
        f"Invalid LOG_LEVEL: {LOG_LEVEL}"
    )

# LLM settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()

SUPPORTED_LLM_PROVIDERS = {"openai", "gemini"}

if LLM_PROVIDER not in SUPPORTED_LLM_PROVIDERS:
    raise ValueError(
        f"Unsupported LLM_PROVIDER: {LLM_PROVIDER}. "
        "Currently supported providers: openai, gemini."
    )

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini").strip()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

# Embedding settings
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
).strip()

# Document settings
DOCUMENTS_PATH = PROJECT_ROOT / os.getenv(
    "DOCUMENTS_PATH", "data/documents"
)

VECTOR_STORE_PATH = PROJECT_ROOT / os.getenv(
    "VECTOR_STORE_PATH", "data/vector_store"
)

CHUNK_SIZE = _get_int("CHUNK_SIZE", 800, minimum=1)
CHUNK_OVERLAP = _get_int("CHUNK_OVERLAP", 150, minimum=0)

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError(
        "CHUNK_OVERLAP must be smaller than CHUNK_SIZE."
    )

# Retrieval settings
TOP_K = _get_int("TOP_K", 4, minimum=1)
