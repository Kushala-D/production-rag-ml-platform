# Production RAG Platform with MLOps

A containerized Retrieval-Augmented Generation (RAG) platform that ingests PDF documents, performs semantic search using FAISS, and provides a FastAPI backend and Streamlit interface for document-based question answering.

The platform is designed with modular architecture, persistent vector storage, retrieval evaluation, automated testing, experiment tracking, and Docker-based local deployment.

> **Implementation status:** PDF ingestion, embedding generation, FAISS retrieval with adjacent chunk expansion, API, Streamlit frontend, Docker services, and CI are implemented and tested. Live LLM answer generation has been successfully validated using the Google Gemini API. OpenAI integration is implemented, but live OpenAI answer generation has not yet been validated.

## Architecture

### RAG pipeline architecture

```text
                 PDF Documents
                      |
                      v
                PDF Extraction
                      |
                      v
                 Text Chunking
                      |
                      v
              Embedding Generation
             Sentence Transformers
                      |
                      v
                FAISS Vector Store
                      |
             Semantic Similarity Search
                      |
                      v
              Adjacent Chunk Expansion
                      |
                      v
               Retrieved Context
                      |
                      v
                Answer Generation
                 /            \
           OpenAI API       Gemini API
                 \            /
                      |
                      v
                Answer + Sources
```

### Application architecture

```text
             Streamlit Frontend
                  Port 8501
                      |
                 HTTP Requests
                      |
                      v
               FastAPI Backend
                  Port 8000
                      |
                  RAG Pipeline
                 /           \
            Retrieval     Generation
                |          /       \
              FAISS    OpenAI     Gemini
```

### Adjacent Chunk Expansion

The retrieval module improves context completeness through adjacent chunk expansion.

- Retrieves the top-k most relevant chunks using FAISS similarity search.
- Identifies neighboring chunks from the same source document and page.
- Expands the retrieved context with preceding and following chunks when available.
- Removes duplicate chunks while preserving original retrieval scores for direct matches.
- Keeps expansion within the same document page to avoid mixing unrelated page content.

This improves answer quality when relevant information spans multiple text chunks, helping the LLM generate more complete and contextually accurate responses.

## Key Features

- PDF document upload and text extraction.
- Page-level source metadata preservation.
- Configurable recursive text chunking.
- Semantic embeddings using Sentence Transformers.
- Persistent FAISS vector indexing and retrieval.
- Cosine-similarity search using normalized embeddings.
- Configurable top-k retrieval.
- Source-aware answer generation with an optional OpenAI integration.
- FastAPI REST endpoints and interactive Swagger documentation.
- Streamlit chat interface with chat history.
- Incremental document ingestion and duplicate-upload protection.
- Retrieval evaluation using Hit Rate, Precision, and MRR.
- MLflow experiment tracking.
- Docker Compose orchestration with service health checks.
- GitHub Actions continuous integration.
- Automated unit, API, and integration tests.

## Technology Stack

| Category             | Technologies             |
| -------------------- | ------------------------ |
| Language             | Python 3.11              |
| PDF Processing       | PyPDF                    |
| Text Splitting       | LangChain Text Splitters |
| Embeddings           | Sentence Transformers    |
| Embedding Model      | all-MiniLM-L6-v2         |
| Vector Database      | FAISS CPU                |
| Numerical Processing | NumPy, Pandas            |
| Backend              | FastAPI, Uvicorn         |
| Frontend             | Streamlit                |
| LLM Integration      | Google Gemini API, OpenAI API |
| Experiment Tracking  | MLflow                   |
| Containerization     | Docker, Docker Compose   |
| Testing              | Pytest, HTTPX            |
| CI                   | GitHub Actions           |

## Project Structure

```text
production-rag-ml-platform/
│
├── data/
│   ├── documents/
│   └── vector_store/
│
├── docs/
│   ├── PROJECT_NOTES.md
│   └── TECHNICAL_DOCUMENTATION.md
│
├── evaluation/
│   ├── evaluate_retrieval.py
│   ├── retrieval_dataset.json
│   └── retrieval_evaluation_results.json
│
├── frontend/
│   └── app.py
│
├── src/
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   │
│   ├── generation/
│   │   └── answer_generator.py
│   │
│   ├── ingestion/
│   │   ├── pdf_loader.py
│   │   └── text_splitter.py
│   │
│   ├── retrieval/
│   │   ├── embeddings.py
│   │   └── vector_store.py
│   │
│   ├── utils/
│   │   ├── config.py
│   │   └── logger.py
│   │
│   └── rag_pipeline.py
│
├── tests/
│   ├── test_answer_generator.py
│   ├── test_api.py
│   ├── test_config.py
│   ├── test_embeddings.py
│   ├── test_ingestion_api.py
│   ├── test_logger.py
│   ├── test_pdf_loader.py
│   ├── test_rag_pipeline.py
│   ├── test_rag_workflow_integration.py
│   ├── test_retrieval_evaluation.py
│   ├── test_text_splitter.py
│   └── test_vector_store.py
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .env.example
├── .gitignore
├── .coveragerc
├── compose.yaml
├── Dockerfile.backend
├── Dockerfile.frontend
├── requirements.txt
├── requirements-backend.txt
├── requirements-frontend.txt
└── README.md
```

## How It Works

### 1. Document ingestion

PDF documents are uploaded through the Streamlit interface and processed by the FastAPI backend.

The ingestion workflow:

1. Validates the uploaded PDF.
2. Extracts text page by page.
3. Splits text into smaller overlapping chunks.
4. Preserves source filename and page metadata.
5. Generates embeddings.
6. Adds vectors and metadata to the FAISS index.

Upload validation includes PDF extension and signature checks, duplicate filename protection, and a 10 MB file-size limit.

### 2. Embedding generation

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

The embedding module:

- Generates 384-dimensional text embeddings.
- Uses lazy model initialization and caching.
- Converts embeddings into NumPy arrays.
- Normalizes vectors to unit length.
- Produces float32 vectors for FAISS indexing.

### 3. Vector storage and retrieval

**Technology:** FAISS CPU

The vector store uses `IndexFlatIP` with normalized embeddings to perform cosine-similarity search.

Implemented capabilities:

- Persistent FAISS index storage.
- Separate JSON metadata storage.
- Top-k similarity search.
- Incremental document indexing.
- Index and metadata consistency validation.
- Source, page, and chunk metadata preservation.

Storage files:

```text
data/vector_store/
├── faiss.index
└── metadata.json
```

### 4. Answer generation

The answer-generation module uses retrieved document context to construct prompts for a configurable LLM provider.

Configured provider: OpenAI

Configured model: `gpt-4.1-mini`

The module supports:

- Context construction from retrieved chunks.
- Source filename and page references.
- Context-grounded answer instructions.
- Source citation requests.
- Missing API-key handling.
- Empty-context fallback responses.

**Limitation:** Actual OpenAI response generation has not been validated because an API key has not been configured.

### 5. RAG pipeline

The main orchestration function is:

```python
ask_question(question, top_k=4)
```

It coordinates question validation, query embedding generation, FAISS retrieval, context preparation, and answer generation.

## Dataset and Retrieval Evaluation

The current vector index contains three PDF documents.

| Document                              | Indexed chunks |
| ------------------------------------- | -------------: |
| Attention Is All You Need             |             66 |
| NaviPath HR Recruitment Circular      |             12 |
| Junior Data Scientist Job Description |              2 |
| **Total**                             |         **80** |

**Embedding dimensions:** 384

**Default retrieval count:** 4

### Retrieval evaluation

The evaluation dataset contains six labeled questions covering the indexed documents.

Evaluation script:

```text
evaluation/evaluate_retrieval.py
```

Evaluation metrics:

- Hit Rate\@4
- Precision\@4
- Mean Reciprocal Rank (MRR)

### Evaluation results

| Metric               | Result |
| -------------------- | -----: |
| Evaluation questions |      6 |
| Hit Rate\@4          |   100% |
| Precision\@4         | 83.33% |
| MRR                  |   1.00 |

These results indicate strong retrieval performance on the current evaluation dataset. The dataset is small, and its relevance labels are document-level rather than chunk-level. These results should not be interpreted as a general benchmark of answer quality.

## API Endpoints

The FastAPI backend exposes the following endpoints:

| Method | Endpoint  | Description               |
| ------ | --------- | ------------------------- |
| GET    | `/`       | API information           |
| GET    | `/health` | Backend health check      |
| POST   | `/ask`    | Submit a question         |
| POST   | `/ingest` | Upload and index a PDF    |
| GET    | `/docs`   | Swagger API documentation |
| GET    | `/redoc`  | ReDoc API documentation   |

Example question request:

```json
{
  "question": "What is scaled dot-product attention?",
  "top_k": 4
}
```

Request validation includes:

- Question length between 1 and 2000 characters.
- `top_k` between 1 and 10.
- Default `top_k` of 4.

## Docker Deployment

The application uses two separate Docker services managed by Docker Compose.

| Service            | Container    | Port |
| ------------------ | ------------ | ---: |
| FastAPI backend    | rag-backend  | 8000 |
| Streamlit frontend | rag-frontend | 8501 |

Docker configuration:

- `Dockerfile.backend`
- `Dockerfile.frontend`
- `compose.yaml`
- `.dockerignore`

### Prerequisites

- Docker Desktop
- Docker Compose

### Setup

Clone the repository:

```bash
git clone https://github.com/Kushala-D/production-rag-ml-platform.git
cd production-rag-ml-platform
```

Create your environment configuration:

**Windows CMD:**

```cmd
copy .env.example .env
```

**Linux/macOS:**

```bash
cp .env.example .env
```

Configure `GEMINI_API_KEY` in `.env` to use Google Gemini, or `OPENAI_API_KEY` to use OpenAI. Set `LLM_PROVIDER` and `LLM_MODEL` to select the provider and model. Never commit your actual `.env` file or API keys.

Build and start the services:

```bash
docker compose -f compose.yaml up --build -d
```

Check service status:

```bash
docker compose -f compose.yaml ps
```

View logs:

```bash
docker compose -f compose.yaml logs
```

Stop the services:

```bash
docker compose -f compose.yaml down
```

### Application URLs

| Component             | URL                                                          |
| --------------------- | ------------------------------------------------------------ |
| Streamlit interface   | [http://localhost:8501](http://localhost:8501)               |
| FastAPI backend       | [http://localhost:8000](http://localhost:8000)               |
| Swagger documentation | [http://localhost:8000/docs](http://localhost:8000/docs)     |
| Backend health check  | [http://localhost:8000/health](http://localhost:8000/health) |

### Docker health monitoring

Both services have application-level health checks.

- Backend readiness is checked through `/health`.
- Frontend readiness is checked through Streamlit's `/_stcore/health`.
- The frontend waits for the backend to become healthy before starting.
- Application data is persisted through a mounted `data/` directory.
- Hugging Face model files are persisted using a named Docker volume.

## Configuration

Application configuration is managed through environment variables.

| Variable            | Default                 | Purpose                    |
| ------------------- | ----------------------- | -------------------------- |
| `APP_NAME`          | Production RAG Platform | Application name           |
| `APP_ENV`           | development             | Application environment    |
| `LOG_LEVEL`         | INFO                    | Logging level              |
| `LLM_PROVIDER`      | openai or gemini         | LLM provider               |
| `LLM_MODEL`         | gpt-4.1-mini            | LLM model                  |
| `OPENAI_API_KEY`    | Empty                   | OpenAI credentials         |
| `GEMINI_API_KEY`    | Empty                   | Google Gemini credentials  |
| `EMBEDDING_MODEL`   | all-MiniLM-L6-v2        | Embedding model            |
| `CHUNK_SIZE`        | 800                     | Chunk size                 |
| `CHUNK_OVERLAP`     | 150                     | Chunk overlap              |
| `TOP_K`             | 4                       | Number of retrieved chunks |
| `DOCUMENTS_PATH`    | data/documents          | Document directory         |
| `VECTOR_STORE_PATH` | data/vector_store       | Vector index directory     |

See `.env.example` for the complete configuration.

**Security:** Never commit API keys or other credentials to GitHub. Keep sensitive values in your local `.env` file.

## Automated Testing and Code Coverage

The project includes unit tests, API tests, and integration tests using pytest.

Test coverage includes:

- Configuration validation.
- Logging.
- PDF extraction.
- Text chunking.
- Embedding generation.
- FAISS indexing and retrieval.
- Answer generation.
- RAG pipeline orchestration.
- API endpoints and document ingestion.
- Retrieval evaluation.
- End-to-end RAG workflow integration.

Run the complete test suite:

```bash
python -m pytest -q
```

### Latest verified results

### Test and coverage report

| Metric             | Result |
| ------------------ | -----: |
| Tests passed       |     84 |
| Tests failed       |      0 |
| Statement coverage |   100% |
| Branch coverage    |   100% |
| Source statements  |    381 |
| Source branches    |    118 |

All 10 Python modules under `src/` achieved 100% statement and branch coverage.

One existing MLflow SQLAlchemy deprecation warning remains.

The end-to-end integration test validates PDF loading, text splitting, FAISS indexing, similarity retrieval, adjacent chunk expansion, and RAG pipeline orchestration. External embedding and LLM services are mocked where appropriate to keep tests repeatable.

## Continuous Integration

GitHub Actions automatically runs the automated test suite.

Workflow:

```text
.github/workflows/ci.yml
```

Triggers:

- Push to `main`.
- Pull requests targeting `main`.
- Manual workflow dispatch.

CI pipeline:

1. Checks out the repository.
2. Sets up Python 3.11.
3. Installs project dependencies.
4. Runs pytest on Ubuntu.

**Scope:** Continuous Integration is implemented. Continuous Deployment and cloud deployment are not currently configured.

## Limitations and Future Improvements

Current limitations:

- Live OpenAI answer generation requires API credentials and has not yet been validated.
- Retrieval evaluation uses a relatively small dataset of six questions.
- Answer-generation quality has not been evaluated.
- Cloud deployment has not been implemented.

Potential future improvements:

- Expand the retrieval evaluation dataset.
- Evaluate answer quality and citation correctness.
- Compare embedding models and retrieval strategies.
- Add reranking to improve retrieval relevance.
- Configure live LLM integration and validate generated responses.
- Implement cloud deployment and application monitoring.

## Technical Documentation

Additional project documentation:

- [Project Notes](docs/PROJECT_NOTES.md)
- [Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md)

## Author

**Kushala D**

GitHub: [Kushala-D](https://github.com/Kushala-D)

Project Repository: [Production RAG Platform with MLOps](https://github.com/Kushala-D/production-rag-ml-platform)

---

*This project demonstrates practical implementation of document ingestion, semantic retrieval, RAG orchestration, API development, containerization, automated testing, and retrieval evaluation.*
