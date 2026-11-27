import os
from pathlib import Path

from dotenv import load_dotenv

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables from project root
load_dotenv(PROJECT_ROOT / ".env")

# Application settings
APP_NAME = os.getenv("APP_NAME", "Production RAG Platform")
APP_ENV = os.getenv("APP_ENV", "development")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# LLM settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4.1-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Embedding settings
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Document settings
DOCUMENTS_PATH = PROJECT_ROOT / os.getenv(
    "DOCUMENTS_PATH", "data/documents"
)

VECTOR_STORE_PATH = PROJECT_ROOT / os.getenv(
    "VECTOR_STORE_PATH", "data/vector_store"
)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval settings
TOP_K = int(os.getenv("TOP_K", "4"))