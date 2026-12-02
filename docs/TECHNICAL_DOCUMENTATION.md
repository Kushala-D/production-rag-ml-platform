# Production-Ready RAG Platform with MLOps

## Technical Documentation

## 1. Project Overview

This project aims to build a Retrieval-Augmented Generation (RAG) application that answers questions using information retrieved from technical PDF documents.

The application will retrieve relevant document passages, provide them to a language model, and generate answers grounded in the retrieved information with source citations.

## 2. What Is RAG?

Retrieval-Augmented Generation combines two capabilities:

- **Retrieval:** Finds relevant information from a document collection.
- **Generation:** Uses a language model to generate an answer based on the retrieved information.

Unlike a basic chatbot, a RAG application can use an external knowledge base and provide references to its source documents.

## 3. Planned Architecture

PDF Documents → Text Extraction → Text Chunking → Embedding Generation → FAISS Vector Store → Similarity Search → LLM → Answer with Citations

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyPDF | PDF text extraction |
| LangChain Text Splitters | Document chunking |
| Sentence Transformers | Text embeddings |
| FAISS | Vector similarity search |
| FastAPI | Backend API |
| Streamlit | User interface |
| MLflow | Experiment tracking |
| DVC | Data and pipeline versioning |
| Docker | Application containerization |
| Pytest | Automated testing |
| AWS | Planned cloud deployment |

## 5. Project Structure

```text
production-rag-ml-platform/
│
├── data/
│   ├── documents/
│   └── vector_store/
│
├── deployment/
├── docs/
├── evaluation/
├── frontend/
├── tests/
│
├── src/
│   ├── ingestion/
│   ├── retrieval/
│   ├── generation/
│   ├── api/
│   └── utils/
│
├── .github/
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 6. Implemented Modules

### 6.1 Configuration Management

File: `src/utils/config.py`

Responsibilities:
- Load environment variables.
- Configure application settings.
- Define document and vector-store paths.
- Configure chunk size, overlap, and retrieval count.

### 6.2 Logging Utility

File: `src/utils/logger.py`

Responsibilities:
- Configure application logging.
- Record INFO and WARNING messages.
- Include timestamps and module names.
- Support debugging and monitoring.

### 6.3 PDF Ingestion

File: `src/ingestion/pdf_loader.py`

Responsibilities:
- Load PDF documents using PyPDF.
- Extract text page by page.
- Preserve source filename and page number.
- Skip pages without extractable text.

### 6.4 Text Chunking

File: `src/ingestion/text_splitter.py`

Responsibilities:
- Split extracted text into smaller chunks.
- Use recursive character-based splitting.
- Preserve source and page metadata.
- Add chunk identifiers.

Current configuration:
- Chunk size: 800 characters.
- Chunk overlap: 150 characters.

### 6.5 Embedding Generation

**Module:** `src/retrieval/embeddings.py`

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

The embedding module converts document chunks into numerical vector representations using Sentence Transformers.

Implemented features:
- Loads the embedding model lazily.
- Reuses the loaded model to avoid repeated initialization.
- Generates embeddings for multiple text chunks.
- Converts embeddings into NumPy arrays.
- Normalizes embeddings to unit length for similarity search.
- Logs embedding generation details.

**Validation results:**

| Metric | Result |
|---|---:|
| Input chunks | 66 |
| Embedding dimensions | 384 |
| Output shape | (66, 384) |
| Data type | float32 |
| All values finite | True |
| Vector norm | 1.0 |

**Status:** Implemented and validated successfully.

#### 6.6 FAISS Vector Store and Semantic Retrieval

**Module:** `src/retrieval/vector_store.py`

**Technology:** FAISS CPU

The vector-store module provides persistent similarity search over document embeddings.

Implemented features:
- Creates a FAISS `IndexFlatIP` index.
- Uses normalized embeddings for cosine-similarity search.
- Saves the vector index and document metadata separately.
- Loads persisted indexes for subsequent queries.
- Retrieves the top-k most relevant chunks.
- Preserves source filenames, page numbers, and chunk numbers.
- Validates index and metadata consistency.

**Storage:**
- `data/vector_store/faiss.index`
- `data/vector_store/metadata.json`

**Current index statistics:**

| Metric | Value |
|---|---:|
| Indexed chunks | 66 |
| Embedding dimensions | 384 |
| Index type | IndexFlatIP |
| Default top-k | 4 |
| Similarity metric | Cosine similarity |

**Retrieval validation:**

Two natural-language queries were tested:
1. Self-attention and Transformer architecture.
2. Scaled dot-product attention and its scaling factor.

Both tests returned relevant passages with source page metadata.

**Status:** Implemented and functionally validated. Broader retrieval evaluation remains planned.

#### 6.7. Answer Generation

**Module:** `src/generation/answer_generator.py`

**Technology:** OpenAI Python SDK

**Configured model:** `gpt-4.1-mini`

The answer-generation module converts retrieved document context into natural-language answers using a configurable LLM provider.

Implemented features:
- Builds context from retrieved document chunks.
- Includes source filenames and page numbers in context.
- Uses instructions to restrict answers to supplied document context.
- Requests source citations in generated answers.
- Handles missing API credentials gracefully.
- Returns a fallback response when no relevant chunks are available.
- Returns answer text, source references, and model information.

**Validation results:**

| Test | Result |
|---|---|
| Module import | Passed |
| Context construction | Passed |
| Source metadata preservation | Passed |
| Missing API-key handling | Passed |
| Empty-context handling | Passed |
| Actual LLM response | Pending |

**Security:** API credentials are read from environment variables and must not be committed to source control.

**Status:** Implemented and locally validated. Actual LLM response testing remains pending.

### 6.8. Complete RAG Pipeline Integration

**Module:** `src/rag_pipeline.py`

The RAG pipeline integrates document retrieval and answer generation into a single question-answering workflow.

**Main Function:** `ask_question(question, top_k=4)`

**Execution Flow:**
1. Validate the incoming question.
2. Generate embeddings for the question.
3. Retrieve the most relevant document chunks using FAISS.
4. Construct context containing source and page metadata.
5. Generate an answer using the configured LLM.
6. Return the answer, source references, model information, and retrieval count.

**Error Handling:**
- Rejects empty questions.
- Validates retrieval parameters.
- Handles missing vector-store files.
- Handles missing OpenAI API configuration.
- Returns a fallback response when no document context is available.

**Validation:**
- Module import: Passed.
- Empty-question validation: Passed.
- Embedding generation: Passed.
- FAISS retrieval: Passed.
- Missing API key handling: Passed.
- Actual LLM response generation: Pending API configuration.

## 7. Initial Dataset

Document: Attention Is All You Need

Authors: Ashish Vaswani and collaborators.

Year: 2017.

Document type: Research paper.

Initial ingestion results:
- PDF pages extracted: 15.
- Text chunks generated: 66.
- Maximum chunk length: 800 characters.
- Minimum chunk length: 167 characters.
- Source and page metadata preserved.

## 8. Planned Development Stages

1. Complete embedding generation.
2. Build FAISS vector indexing and persistence.
3. Implement semantic similarity retrieval.
4. Build the LLM generation component.
5. Add source-grounded answers and citations.
6. Develop the FastAPI backend.
7. Build the Streamlit interface.
8. Implement RAG evaluation.
9. Add MLflow experiment tracking.
10. Integrate DVC.
11. Add automated testing.
12. Containerize using Docker.
13. Implement GitHub Actions CI/CD.
14. Explore AWS deployment and monitoring.

## 9. Design Considerations

- Use lightweight embedding models suitable for CPU inference.
- Keep hosted LLM integration optional.
- Preserve document metadata for traceable citations.
- Avoid exposing API keys or secrets.
- Evaluate retrieval quality separately from answer quality.
- Avoid claiming production deployment until it has actually been completed and tested.

## 10. Development Status

This document is maintained throughout development.

Implemented and validated:
- Project environment and dependencies.
- Configuration management.
- Logging utility.
- PDF text extraction.
- Text chunking.

In progress:
- Embedding generation.

All other stages are planned and will be documented after implementation and testing.

## 9. FastAPI Backend

### Overview

The project exposes its Retrieval-Augmented Generation functionality through a REST API built with FastAPI.

### API Modules

- `src/api/main.py`: FastAPI application and endpoints.
- `src/api/schemas.py`: Pydantic request and response models.
- `tests/test_api.py`: Automated API tests.

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Application health check |
| POST | `/ask` | Submit a question to the RAG pipeline |
| GET | `/docs` | Interactive Swagger documentation |
| GET | `/redoc` | Alternative API documentation |

### Request Validation

The question endpoint validates:
- Question length between 1 and 2000 characters.
- Retrieval parameter `top_k` between 1 and 10.
- Default retrieval count of 4.

### Error Handling

- 400: Invalid question.
- 422: Request validation failure.
- 503: LLM configuration unavailable.
- 500: Unexpected application error.

### Testing

Framework: pytest and FastAPI TestClient.

Validation results:
- Root endpoint: Passed.
- Health endpoint: Passed.
- Empty question rejection: Passed.
- Invalid top_k rejection: Passed.
- Excessive top_k rejection: Passed.
- Excessive question length rejection: Passed.

Total: 6 automated tests passed.

### Current Implementation Status

The REST API and request validation are implemented and tested.

Actual LLM answer generation has not yet been tested because no OpenAI API key is configured.

## 10. Streamlit Frontend

### Overview

A web-based interface built with Streamlit allows users to interact with the RAG platform through a chat interface.

### Frontend Module

- `frontend/app.py`

### Technologies

- Streamlit: Web interface and chat functionality.
- Requests: HTTP communication with FastAPI.
- FastAPI: Backend question-answering service.

### Implemented Features

- Interactive chat interface.
- Adjustable retrieval parameter (`top_k`).
- Backend health-check functionality.
- Question submission through REST API.
- Answer display.
- Source reference display.
- Chat history using Streamlit session state.
- API error handling and connection feedback.
- PDF document upload through the Streamlit sidebar.
- Incremental document indexing through the FastAPI ingestion endpoint.

### Application URLs

- FastAPI: `http://127.0.0.1:8000`
- Streamlit: `http://localhost:8501`
- Swagger UI: `http://127.0.0.1:8000/docs`

### Validation

- Python syntax validation: Passed.
- Streamlit application launch: Passed.
- Backend connectivity: Passed.
- Health-check functionality: Passed.
- Question submission: Passed.
- Missing API key error handling: Passed.
- PDF upload and indexing workflow: Passed.
- Automated PDF ingestion tests: 6 passed.
- Complete automated test suite: 12 passed.
- Upload cleanup validation: Passed.

### Current Limitations

- Actual LLM answer generation requires OpenAI API configuration.
- Source citation display requires a successful answer response.
- PDF upload and ingestion through the frontend are planned next.

## 11. FastAPI Endpoint Reference

### GET /

Returns basic application information and API status.

### GET /health

Checks whether the backend application is running.

### POST /ask

Accepts a natural-language question and retrieval parameter.

Request example:

{
    "question": "What is scaled dot-product attention?",
    "top_k": 4
}

Returns:
- User question
- Generated answer
- Source references
- LLM model information
- Number of retrieved chunks

Note: Answer generation requires a configured LLM API key.

### POST /ingest

Accepts a PDF document using multipart/form-data.

Features:
- PDF extension validation.
- PDF signature validation.
- 10 MB upload size limit.
- Duplicate filename protection.
- Text extraction and chunking.
- Incremental FAISS indexing.

Returns:
- Uploaded filename.
- Number of processed pages.
- Number of added chunks.
- Total indexed vectors.

### API Documentation

FastAPI Swagger UI:

http://127.0.0.1:8000/docs

## 12. Retrieval Evaluation

### Evaluation Dataset

File: `evaluation/retrieval_dataset.json`

Contains six labeled questions covering three indexed PDF documents.

### Evaluation Script

File: `evaluation/evaluate_retrieval.py`

The script retrieves the top four chunks for each question and calculates:

- Hit Rate@4
- Precision@4
- Mean Reciprocal Rank (MRR)

### Evaluation Results

| Metric | Result |
|---|---:|
| Evaluation questions | 6 |
| Hit Rate@4 | 100% |
| Precision@4 | 83.33% |
| MRR | 1.00 |

### Evaluation Output

File: `evaluation/retrieval_evaluation_results.json`

The report stores evaluation metrics, timestamps, and individual question results.

### Limitations

- Small evaluation dataset.
- Document-level relevance rather than chunk-level semantic relevance.
- Answer generation quality is not yet evaluated.

## 13. Continuous Integration with GitHub Actions

The project uses GitHub Actions to automate testing whenever code changes are pushed to the main branch or a pull request targets it.

### Workflow Configuration

Location: `.github/workflows/ci.yml`

### Execution Pipeline

1. Check out the repository.
2. Configure Python 3.11.
3. Upgrade pip.
4. Install dependencies from `requirements.txt`.
5. Execute automated tests using pytest.

### Workflow Triggers

- Push to `main`
- Pull request targeting `main`
- Manual workflow dispatch

### CI Validation Results

| Metric | Result |
|---|---|
| Environment | GitHub-hosted Ubuntu |
| Python | 3.11 |
| Tests passed | 14 |
| Failures | 0 |
| Warnings | 1 |
| Execution time | 10.74 seconds |
| Workflow status | Successful |

### Outcome

The CI pipeline verifies that the automated test suite passes in a clean GitHub-hosted environment. This helps detect regressions whenever project changes are submitted.

**Scope:** Continuous Integration is implemented. Continuous Deployment is not yet configured.

## 14. Docker Containerization and Local Deployment

### 14.1 Overview

The RAG platform has been containerized using Docker to provide separate, reproducible environments for the backend API and frontend interface.

Docker Compose is used to manage both services and their communication.

### 14.2 Docker Configuration Files

The following files were created:

| File | Purpose |
|---|---|
| `Dockerfile.backend` | Builds the FastAPI backend image |
| `Dockerfile.frontend` | Builds the Streamlit frontend image |
| `compose.yaml` | Defines and manages application services |
| `.dockerignore` | Excludes unnecessary files from Docker build context |
| `requirements-backend.txt` | Backend-specific Python dependencies |
| `requirements-frontend.txt` | Frontend-specific Python dependencies |

Dependencies are separated to avoid installing unnecessary packages in each container.

### 14.3 Container Architecture

The application runs using two Docker services:

**Backend – FastAPI**
- Container name: `rag-backend`
- Port: `8000`
- Runs the FastAPI application using Uvicorn.
- Uses one Uvicorn worker to limit memory consumption.
- Loads the embedding model and FAISS vector store.
- Handles document ingestion, retrieval, and answer generation requests.

**Frontend – Streamlit**
- Container name: `rag-frontend`
- Port: `8501`
- Provides the interactive chat interface.
- Communicates with the backend through the internal Docker service address `http://backend:8000`.

### 14.4 Persistent Storage and Configuration

Docker Compose uses the following volume configurations:

- **Application data:** The local `data/` directory is mounted into the backend container at `/app/data`.
- **Embedding model cache:** A named Docker volume, `huggingface_cache`, stores downloaded Hugging Face model files.
- **Environment configuration:** Application settings and optional LLM credentials are passed through environment variables.

Sensitive credentials are not included in Docker images or committed to source control.

### 14.5 Building and Running the Application

Docker Compose is used to build and start the services.

Build the images:

```bash
docker compose -f compose.yaml build
```

Start the backend:

```bash
docker compose -f compose.yaml up -d backend
```

Start the frontend:

```bash
docker compose -f compose.yaml up -d frontend
```

Check running containers:

```bash
docker compose -f compose.yaml ps
```

View application logs:

```bash
docker compose -f compose.yaml logs
```

Restart the services:

```bash
docker compose -f compose.yaml restart
```

### 14.6 Application URLs

| Component | Local URL |
|---|---|
| FastAPI backend | `http://localhost:8000` |
| Streamlit frontend | `http://localhost:8501` |
| Swagger API documentation | `http://localhost:8000/docs` |
| Backend health check | `http://localhost:8000/health` |

### 14.7 Docker Deployment Validation

The following validations were performed successfully:

| Validation | Result |
|---|---|
| Docker Compose configuration | Passed |
| Backend Docker image build | Passed |
| Frontend Docker image build | Passed |
| Backend container startup | Passed |
| Frontend container startup | Passed |
| Container status verification | Passed |
| FastAPI health check | Passed |
| Streamlit interface launch | Passed |
| Frontend-to-backend communication | Passed |
| FAISS index loading | Passed |
| Embedding model loading | Passed |
| Query embedding generation | Passed |
| Top-4 document retrieval | Passed |
| Service restart | Passed |
| Health check after restart | Passed |

### 14.8 Retrieval Test Results in Docker

The containerized backend successfully loaded the existing FAISS index and embedding model.

Observed results:

| Metric | Result |
|---|---:|
| Indexed vectors | 80 |
| Embedding dimensions | 384 |
| Retrieved chunks per test query | 4 |
| Embedding generation | Successful |
| FAISS retrieval | Successful |

The backend successfully processed a question about Transformer architecture and retrieved relevant document chunks.

### 14.9 LLM Configuration Limitation

The OpenAI API key has not been configured.

When a question reaches the answer-generation stage, the backend returns HTTP 503 with the message:

`OpenAI API key is not configured. Set OPENAI_API_KEY in your .env file.`

This confirms that the missing-credential condition is handled as expected. Actual LLM response generation has not yet been validated.

No paid LLM API requests were made during this testing.

### 14.10 Resource Monitoring

Docker container resource usage was checked using `docker stats`.

Observed memory usage:

| Container | Memory Usage |
|---|---:|
| `rag-frontend` | Approximately 69.41 MiB |
| `rag-backend` | Approximately 

### 14.12 Docker Health Checks

Docker health checks were implemented for both backend and frontend services to monitor application-level availability.

**Backend health check**

- Endpoint: `http://localhost:8000/health`
- Interval: 30 seconds
- Timeout: 10 seconds
- Retries: 3
- Start period: 60 seconds

The backend health check uses Python's `urllib.request` module to send an HTTP request to the FastAPI health endpoint.

**Frontend health check**

- Endpoint: `http://localhost:8501/_stcore/health`
- Interval: 30 seconds
- Timeout: 10 seconds
- Retries: 3
- Start period: 20 seconds

The frontend health check verifies that the Streamlit application is responding.

### 14.13 Health-Based Service Dependency

The frontend service configuration was updated to use:

```yaml
depends_on:
  backend:
    condition: service_healthy
```

This ensures that the frontend starts only after Docker reports the backend as healthy.

This is more reliable than basic startup ordering because a running container does not necessarily mean its application is ready to accept requests.

### 14.14 Health Check Validation

The updated Compose configuration was validated using:

```cmd
docker compose -f compose.yaml config
```

Services were recreated using:

```cmd
docker compose -f compose.yaml up -d
```

Container status was checked using:

```cmd
docker compose -f compose.yaml ps
```

Observed results:

| Validation | Result |
|---|---|
| Backend container health | Healthy |
| Frontend container health | Healthy |
| Backend HTTP health endpoint | Passed |
| Frontend HTTP health endpoint | Passed |
| Backend readiness dependency | Passed |

Backend health response:

```json
{"status":"healthy","application":"Production RAG Platform"}
```

Frontend health response:

```text
ok
```

Both containers remained healthy during subsequent status verification.

### 14.15 Deployment Reliability Improvement

The Docker Compose deployment now includes:

- Application-level health monitoring.
- Separate health checks for backend and frontend.
- Backend readiness-based frontend startup.
- Configurable health-check intervals, timeouts, retries, and start periods.

**Outcome:** Both Docker services successfully passed their health checks. The local deployment now has improved startup coordination and service monitoring.

### 14.16 End-to-End PDF Ingestion, Retrieval, and Persistence Validation

#### PDF Upload and Ingestion

Validated PDF upload through the Streamlit frontend using a temporary copy of the existing Transformer research paper.

The backend successfully:
- Saved the uploaded PDF.
- Extracted text from all 15 pages.
- Generated 66 text chunks.
- Generated 384-dimensional embeddings.
- Added the embeddings to the FAISS index.

The ingestion API returned HTTP 200.

#### Duplicate Upload Protection

Uploading the same PDF again returned HTTP 409 Conflict, confirming that duplicate-file protection works as expected.

#### Semantic Retrieval Validation

Submitted the question:

"What is the Transformer architecture?"

Backend logs confirmed:
- FAISS index loaded successfully.
- Query embedding generated with shape (1, 384).
- Four relevant chunks retrieved.
- Retrieval pipeline completed successfully.

**LLM limitation:** The `/ask` endpoint returned HTTP 503 during answer generation because `OPENAI_API_KEY` was not configured. This does not indicate a retrieval failure. Retrieval was successful, but generated answer quality could not be evaluated.

#### Index Cleanup and Rebuilding

Removed the temporary test document and rebuilt the FAISS index using only the three original PDFs.

| Source document | Indexed chunks |
|---|---:|
| attention_is_all_you_need.pdf | 66 |
| NAVIPATH HR INSTITUTIONAL RECRUITMENT CIRCULAR | 12 |
| Junior Data Scientist JD | 2 |
| **Total** | **80** |

The document directory was checked to confirm that only the three original PDFs and `.gitkeep` remained.

#### Docker Persistence Verification

Verified the FAISS index and metadata from inside the running backend container:

```cmd
docker compose -f compose.yaml exec backend python -c "import json, faiss; index=faiss.read_index('/app/data/vector_store/faiss.index'); metadata=json.load(open('/app/data/vector_store/metadata.json',encoding='utf-8')); print('Docker FAISS vectors:',index.ntotal); print('Docker metadata records:',len(metadata))"
```

Observed output:

```text
Docker FAISS vectors: 80
Docker metadata records: 80
```

This confirms that the Docker persistent data mount exposes the rebuilt index and metadata correctly.

#### Validation Summary

| Test | Result |
|---|---|
| Streamlit PDF upload | Passed |
| PDF extraction and chunking | Passed |
| Embedding generation | Passed |
| FAISS index update | Passed |
| Duplicate upload protection | Passed |
| Semantic retrieval | Passed |
| Temporary document cleanup | Passed |
| Docker index persistence | Passed |
| LLM answer generation | Not validated — API key not configured |

**Outcome:** The end-to-end document ingestion, semantic retrieval, cleanup, and Docker persistence workflows were successfully validated. LLM answer generation remains dependent on configuring an OpenAI API key.


## 14.17 Configuration Validation and Error Handling

The application validates configuration values during startup through `src/utils/config.py`.

Validation includes:

- Application environment (`APP_ENV`)
- Logging level (`LOG_LEVEL`)
- Supported LLM provider (`LLM_PROVIDER`)
- Integer validation for `CHUNK_SIZE`, `CHUNK_OVERLAP`, and `TOP_K`
- Chunk overlap must be smaller than chunk size
- Positive minimum values for chunk size and retrieval count

Invalid configuration values raise descriptive `ValueError` exceptions, preventing the application from starting with invalid settings.

The OpenAI API key is optional during application startup. If answer generation requires an API key that has not been configured, the application reports the configuration error rather than silently failing.

### Configuration test coverage

Automated tests are maintained in `tests/test_config.py`.

Seven parameterized test cases verify that invalid configuration values are rejected.

Tests run in isolated Python subprocesses to prevent environment-variable contamination.

**Latest validation results:**

- Total tests: 21 passed
- Configuration tests: 7 passed
- Existing tests: 14 passed
- Failures: 0
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning


### API integration test coverage

Automated API tests are maintained in `tests/test_api.py`.

The test suite uses FastAPI's `TestClient` to validate endpoint behavior.

Four additional integration tests cover the `/ask` endpoint:

- Successful question answering returns HTTP 200.
- Invalid question processing returns HTTP 400.
- Missing LLM configuration returns HTTP 503.
- Unexpected internal errors return HTTP 500.

The RAG pipeline is mocked during these tests, allowing API behavior to be validated independently of external LLM services.

**Latest validation results:**

- Total tests: 25 passed
- API tests: 10 passed
- Configuration tests: 7 passed
- Failures: 0
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning


### RAG pipeline integration test coverage

Automated RAG pipeline tests are maintained in `tests/test_rag_pipeline.py`.

The test suite validates the orchestration logic independently of external retrieval and LLM services by mocking the underlying dependencies.

Six test cases cover:

- Empty and whitespace-only question validation.
- Successful retrieval and answer generation.
- Correct forwarding of the `top_k` parameter.
- Retrieval error propagation.
- Answer-generation error propagation.

These tests verify that the RAG pipeline correctly coordinates document retrieval and answer generation while handling failures.

**Latest validation results:**

- Total tests: 31 passed
- RAG pipeline tests: 6 passed
- API tests: 10 passed
- Configuration tests: 7 passed
- Failures: 0
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning


### Answer generator unit test coverage

Automated answer generator tests are maintained in `tests/test_answer_generator.py`.

The test suite validates context preparation and answer generation independently of external OpenAI services.

Six test cases cover:

- Context construction with source and page metadata.
- Fallback response when retrieval returns no chunks.
- Missing OpenAI API key handling.
- Unsupported LLM provider validation.
- Empty question validation.
- Successful mocked OpenAI response and source-reference deduplication.

The OpenAI client is mocked to avoid external API calls and ensure repeatable test execution.

**Latest validation results:**

- Total tests: 37 passed
- Answer generator tests: 6 passed
- RAG pipeline tests: 6 passed
- API tests: 10 passed
- Configuration tests: 7 passed
- Failures: 0
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning


### Retrieval module unit test coverage

Automated retrieval tests are maintained in:

- `tests/test_embeddings.py`
- `tests/test_vector_store.py`

**Embedding module coverage**

Three tests validate:

- Lazy initialization and caching of the SentenceTransformer model.
- Rejection of empty text input.
- Embedding generation with NumPy output and normalized vectors.

The SentenceTransformer model is mocked to avoid downloading external model weights during testing.

**Vector store module coverage**

Fourteen tests validate:

- Empty chunk validation.
- FAISS index creation and persistence.
- Metadata serialization and loading.
- Missing index and metadata error handling.
- FAISS index and metadata count consistency.
- Empty query and invalid `top_k` validation.
- Similarity search and result ranking.
- Limiting search results to the available vectors.
- Incremental document addition.
- Embedding dimension mismatch handling.
- Preservation of previously indexed metadata.

Tests use temporary directories and mocked embedding generation to avoid modifying the production vector store.

**Latest validation results:**

- Embedding tests: 3 passed.
- Vector store tests: 14 passed.
- Complete test suite: 54 passed.
- Failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.


### Document ingestion unit test coverage

Automated ingestion tests are maintained in:

- `tests/test_pdf_loader.py`
- `tests/test_text_splitter.py`

**PDF loader coverage**

Six tests validate:

- File existence and PDF extension validation.
- Page-by-page text extraction using a mocked PDF reader.
- Removal of leading and trailing whitespace.
- Skipping blank pages and pages without extractable text.
- Correct source filename and page metadata.
- Support for uppercase `.PDF` extensions.

**Text splitter coverage**

Seven tests validate:

- Empty document handling.
- Text chunk generation.
- Source and page metadata preservation.
- Configured chunk size and overlap.
- Processing multiple document pages.
- Independent chunk numbering for each page.
- Missing text field handling.

The tests use mocked PDF readers and splitters where appropriate, keeping the test suite independent of external documents and production data.

**Latest validation results:**

- PDF loader tests: 6 passed.
- Text splitter tests: 7 passed.
- Complete test suite: 67 passed.
- Failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.

### End-to-end RAG workflow integration test

An end-to-end integration test is maintained in `tests/test_rag_workflow_integration.py`.

The test validates the workflow from PDF loading through document processing, FAISS indexing, similarity retrieval, and RAG pipeline execution.

**Workflow coverage**

1. PDF loading using the PDF loader with a mocked PDF reader.
2. Text splitting using the real RecursiveCharacterTextSplitter implementation.
3. Deterministic embedding generation using mocked NumPy vectors.
4. FAISS index creation and persistence.
5. FAISS index loading and similarity-based retrieval.
6. RAG pipeline execution using the real orchestration logic.
7. Mocked answer generation to avoid external LLM dependencies.
8. Source filename and page metadata verification.

**Testing approach**

- Framework: pytest
- Test isolation: pytest `tmp_path`
- Dependency replacement: pytest `monkeypatch`
- Text splitting: Real implementation
- Vector storage and retrieval: Real FAISS implementation
- Embeddings: Mocked
- LLM answer generation: Mocked

The test uses a temporary vector-store directory to avoid modifying the project's actual FAISS index.

**Latest validation results**

- End-to-end integration test: 1 passed.
- Complete automated test suite: 68 passed.
- Failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.
- Execution time: 128.32 seconds.

**Outcome**

The integration test validates the coordination of the document ingestion, text splitting, vector indexing, similarity retrieval, and RAG orchestration components. Actual embedding-model execution and live LLM response generation are not covered by this test.
