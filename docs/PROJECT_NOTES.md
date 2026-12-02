# Production-Ready RAG Platform with MLOps

## Project Development Notes and Command Log

This document records the commands, code execution steps, installation procedures, and validation results used during project development.

## 1. Environment Setup

**Project directory**
```cmd
mkdir C:\Users\DELL\Documents\production-rag-ml-platform
cd /d C:\Users\DELL\Documents\production-rag-ml-platform
```

**Create and activate virtual environment**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Check Python and pip**
```cmd
python --version
python -m pip --version
```

## 2. Project Structure

```cmd
mkdir src data evaluation tests frontend deployment .github
mkdir src\ingestion src\retrieval src\generation src\api src\utils
```

**Create Python package files**
```cmd
type nul > src\__init__.py
type nul > src\ingestion\__init__.py
type nul > src\retrieval\__init__.py
type nul > src\generation\__init__.py
type nul > src\api\__init__.py
type nul > src\utils\__init__.py
```

## 3. Dependency Installation

```cmd
python -m pip install -r requirements.txt
python -m pip check
```

**Validation:** No broken requirements found.

## 4. Configuration Validation

```cmd
python -c "from src.utils.config import *; print('Project root:', PROJECT_ROOT); print('App:', APP_NAME); print('Embedding model:', EMBEDDING_MODEL); print('Chunk size:', CHUNK_SIZE); print('Chunk overlap:', CHUNK_OVERLAP); print('Top K:', TOP_K)"
```

**Result:** Configuration loaded successfully.

## 5. Logging Utility Validation

```cmd
python -c "from src.utils.logger import get_logger; logger = get_logger('RAG-Platform'); logger.info('Logging utility initialized successfully'); logger.warning('Test warning message')"
```

**Result:** INFO and WARNING messages displayed successfully.

## 6. Data Directory Setup

```cmd
mkdir data\documents data\vector_store
type nul > data\documents\.gitkeep
type nul > data\vector_store\.gitkeep
tree data /A /F
```

**Result:** Both directories created successfully.

## 7. PDF Document Ingestion

**Verify PDF file**
```cmd
dir data\documents
```

**Test PDF loader import**
```cmd
python -c "from src.ingestion.pdf_loader import load_pdf; print('PDF loader imported successfully')"
```

**Extract PDF text**
```cmd
python -c "from src.ingestion.pdf_loader import load_pdf; docs = load_pdf('data/documents/attention_is_all_you_need.pdf'); print('\nTotal extracted pages:', len(docs)); print('\nFirst page metadata:', docs[0]['metadata']); print('\nFirst 500 characters:\n', docs[0]['text'][:500])"
```

**Result:**
- PDF: attention_is_all_you_need.pdf
- Pages extracted: 15
- Text extraction: Successful
- Source and page metadata: Preserved

## 8. Text Chunking

**Test text splitter import**
```cmd
python -c "from src.ingestion.text_splitter import split_documents; print('Text splitter imported successfully')"
```

**Test complete ingestion pipeline**
```cmd
python -c "from src.ingestion.pdf_loader import load_pdf; from src.ingestion.text_splitter import split_documents; docs = load_pdf('data/documents/attention_is_all_you_need.pdf'); chunks = split_documents(docs); print('\nTotal pages:', len(docs)); print('Total chunks:', len(chunks)); print('First chunk metadata:', chunks[0]['metadata']); print('First chunk length:', len(chunks[0]['text'])); print('\nFirst chunk preview:\n', chunks[0]['text'][:500]); print('\nMaximum chunk length:', max(len(c['text']) for c in chunks)); print('Minimum chunk length:', min(len(c['text']) for c in chunks))"
```

**Result:**
- Pages processed: 15
- Chunks created: 66
- Chunk size: 800 characters
- Chunk overlap: 150 characters
- Maximum chunk length: 800
- Minimum chunk length: 167
- Metadata: Preserved

## 9. Embedding Module

**File created:** `src/retrieval/embeddings.py`

**Purpose:**
- Load the Sentence Transformers embedding model.
- Convert text chunks into numerical vectors.
- Normalize embeddings for similarity search.
- Reuse the loaded model instead of loading it repeatedly.

**Model:** `sentence-transformers/all-MiniLM-L6-v2`

**Test embedding module import**
```cmd
python -c "from src.retrieval.embeddings import generate_embeddings, get_embedding_model; print('Embedding module imported successfully')"
```

**Status:** Import successful. Embedding model execution and validation pending.

**Validation command:**
```cmd
python -c "from src.ingestion.pdf_loader import load_pdf; from src.ingestion.text_splitter import split_documents; from src.retrieval.embeddings import generate_embeddings; docs = load_pdf('data/documents/attention_is_all_you_need.pdf'); chunks = split_documents(docs); texts = [chunk['text'] for chunk in chunks]; vectors = generate_embeddings(texts); print('\nTotal chunks:', len(chunks)); print('Embedding matrix shape:', vectors.shape); print('Embedding dimensions:', vectors.shape[1]); print('Data type:', vectors.dtype); print('All embeddings finite:', __import__('numpy').isfinite(vectors).all()); print('First vector norm:', round(float(__import__('numpy').linalg.norm(vectors[0])), 4))"
```

**Validation results:**
- PDF pages extracted: 15
- Text chunks: 66
- Embedding matrix shape: (66, 384)
- Embedding dimensions: 384
- Data type: float32
- All embeddings finite: True
- First vector norm: 1.0

**Status:** Implemented and successfully validated.

### 10. FAISS Vector Store and Semantic Retrieval

**File created:** `src/retrieval/vector_store.py`

**Purpose:**
- Store document embeddings in a FAISS index.
- Save document chunk metadata separately.
- Load the saved index for future searches.
- Retrieve the most relevant chunks using semantic similarity.
- Preserve source, page, and chunk metadata for citations.

**FAISS configuration:**
- Index type: `IndexFlatIP`
- Similarity: Inner product on normalized embeddings (equivalent to cosine similarity)
- Embedding dimensions: 384
- Indexed chunks: 66
- Retrieval default: Top 4 chunks

**Generated files:**
- `data/vector_store/faiss.index`
- `data/vector_store/metadata.json`

**Validation results:**
- FAISS module import: Passed
- Index creation: Passed
- Index loading: Passed
- Vector count: 66
- Metadata count: 66
- Vector dimensions: 384

**Semantic retrieval test 1:**
Question: How does the self-attention mechanism work in the Transformer architecture?

Top results:
- Page 5, score 0.6929
- Page 3, score 0.6750
- Page 6, score 0.5322
- Page 2, score 0.5011

Assessment: Top results contained relevant explanations of multi-head attention and encoder self-attention.

**Semantic retrieval test 2:**
Question: What is scaled dot-product attention and why is the dot product scaled?

Top results:
- Page 4, score 0.6001
- Page 4, score 0.5938
- Page 4, score 0.5269

Assessment: All three retrieved chunks were relevant to scaled dot-product attention, the scaling factor, and multi-head attention.

**Status:** Implemented and functionally validated with two semantic retrieval tests.

### 11. Answer Generation Module

**File created:** `src/generation/answer_generator.py`

**Technology:** OpenAI Python SDK

**Configured provider:** OpenAI

**Configured model:** gpt-4.1-mini

**Implemented functions:**

1. `build_context()`
   - Combines retrieved document chunks.
   - Includes source filenames and page numbers.
   - Prepares context for LLM input.

2. `generate_answer()`
   - Accepts a user question and retrieved chunks.
   - Constructs a grounded-answer prompt.
   - Calls the configured OpenAI model when credentials are available.
   - Returns the answer, source references, and model name.
   - Handles missing API credentials.
   - Handles empty retrieval results without calling an LLM.

**Validation results:**

| Test | Result |
|---|---|
| Module import | Passed |
| Context construction | Passed |
| Source and page metadata | Passed |
| Missing API-key handling | Passed |
| Empty-context handling | Passed |
| Actual LLM response | Not yet tested |

**Security consideration:**
- API keys are loaded through environment variables.
- API keys must not be hardcoded or committed to GitHub.
- No paid API requests were made during these tests.

**Status:** Implemented and locally validated. Actual LLM integration test pending API configuration.

## 12. Complete RAG Pipeline Integration

### File Created
- src/rag_pipeline.py

### Main Function
- ask_question(question, top_k=4)

### Workflow
1. Validate the user question.
2. Generate query embeddings.
3. Retrieve relevant chunks from FAISS.
4. Generate a grounded answer using retrieved context.
5. Return the answer, source references, model name, and retrieval count.

### Validation Results
- Pipeline import: Passed
- Empty-question validation: Passed
- Query embedding: Passed
- FAISS retrieval: Passed
- Missing OpenAI API key handling: Passed
- Paid API request: Not made

### Current Status
The retrieval and answer-generation components are integrated.
Actual LLM response generation remains pending API configuration.

## 13. FastAPI Backend Development

### Files Created
- src/api/main.py
- src/api/schemas.py
- tests/test_api.py

### API Endpoints
- GET / : API information
- GET /health : Health status
- POST /ask : RAG question-answering endpoint
- GET /docs : Swagger UI
- GET /redoc : ReDoc documentation

### Request Validation
- Question length: 1–2000 characters
- top_k range: 1–10
- Default top_k: 4

### Error Handling
- HTTP 422: Invalid request
- HTTP 503: Missing LLM configuration
- HTTP 400: Invalid question
- HTTP 500: Unexpected server error

### Automated Testing
Command:
python -m pytest tests/test_api.py -v

Result:
- 6 tests passed
- Root endpoint: Passed
- Health endpoint: Passed
- Empty question validation: Passed
- Invalid top_k validation: Passed
- Excessive top_k validation: Passed
- Maximum question length validation: Passed

### Current Status
FastAPI backend implemented and basic API tests passed.
Actual LLM answer generation remains pending API configuration.

## 14. Streamlit Frontend Development

### File Created
- frontend/app.py

### Technologies
- Streamlit
- Requests
- FastAPI REST API

### Implemented Features
- Chat-based question interface
- Adjustable top_k retrieval setting
- Backend health-check button
- FastAPI integration
- Answer display
- Source citation display
- Chat history using session state
- API error handling

### Validation Results
- Frontend syntax validation: Passed
- Streamlit dependency: Verified
- Requests dependency: Verified
- Dependency check: Passed
- Streamlit application launch: Passed
- FastAPI backend connection: Passed
- Backend health check: Passed
- Question submission: Passed
- Missing API key handling: Passed

### Runtime
FastAPI:
http://127.0.0.1:8000

Streamlit:
http://localhost:8501

### Current Status
The Streamlit frontend is connected to the FastAPI backend.
Actual LLM-generated answers and source citation display remain pending API configuration.
PDF upload and ingestion through the UI are planned next.


## 15. PDF Upload and Incremental Document Ingestion

### Backend Implementation

- Added POST `/ingest` endpoint in `src/api/main.py`.
- Added PDF upload support using FastAPI UploadFile.
- Added 10 MB upload size limit.
- Added PDF extension and file-signature validation.
- Added duplicate filename protection.
- Added text extraction using PyPDF.
- Added document chunking using RecursiveCharacterTextSplitter.
- Added incremental FAISS indexing.
- Preserved existing document embeddings and metadata.
- Added structured ingestion response using Pydantic.

### Frontend Implementation

- Added PDF file uploader to Streamlit sidebar.
- Added Upload and Index PDF button.
- Added upload progress indicator.
- Added successful ingestion details.
- Added API error handling.

### Validation Results

- Non-PDF file rejection: Passed (HTTP 400).
- Invalid PDF content rejection: Passed (HTTP 400).
- Successful PDF ingestion: Passed (HTTP 200).
- Multiple document indexing: Passed.
- Original vectors preserved: Passed.
- Metadata and FAISS count consistency: Passed.
- Streamlit upload workflow: Passed.
- Retrieval from uploaded NaviPathHR circular: Passed.
- Retrieval from Junior Data Scientist JD: Passed.
- Targeted JD retrieval ranked first: Passed.

### Indexed Document Counts

| Document | Chunks |
|---|---:|
| attention_is_all_you_need.pdf | 66 |
| NAVIPATH HR INSTITUTIONAL RECRUITMENT CIRCULAR | 12 |
| Junior Data Scientist - JD | 2 |
| Total | 80 |

### Current Limitations

- Scanned PDFs requiring OCR are not supported.
- Duplicate filenames are rejected.
- Uploaded files and FAISS index are stored locally.
- Actual LLM answer generation still requires OpenAI API configuration.

## 16. Automated PDF Ingestion API Tests

#### Test Coverage

Created `tests/test_ingestion_api.py` to validate the PDF ingestion endpoint.

The automated tests cover:

1. Successful PDF upload and indexing.
2. Rejection of unsupported file extensions.
3. Rejection of invalid PDF file content.
4. Prevention of duplicate filename overwrites.
5. Rejection of PDFs exceeding the 10 MB upload limit.
6. Rejection of PDFs without extractable text.
7. Cleanup of uploaded files when ingestion fails.

### Testing Approach

- Framework: pytest
- API testing: FastAPI TestClient
- Dependency isolation: pytest monkeypatch
- Temporary file storage: pytest tmp_path
- Vector indexing: mocked during endpoint tests

### Validation Results

- PDF ingestion tests: 6 passed.
- Existing API tests: 6 passed.
- Complete automated test suite: 12 passed.
- Syntax validation: Passed.
- Upload cleanup validation: Passed.

### Outcome

The PDF ingestion endpoint has automated tests for its primary success and validation scenarios. These tests do not modify the actual FAISS vector store.

## 17. Retrieval Evaluation and Metrics

### Evaluation Dataset

Created `evaluation/retrieval_dataset.json`.

- 6 evaluation questions.
- 3 indexed PDF documents.
- Expected source labels for each question.

### Evaluation Implementation

Created `evaluation/evaluate_retrieval.py`.

Implemented metrics:

- Hit Rate@K
- Precision@K
- Mean Reciprocal Rank (MRR)

Configuration:

- Embedding model: all-MiniLM-L6-v2
- Vector database: FAISS
- Retrieval parameter: TOP_K = 4

### Evaluation Results

| Metric | Result |
|---|---:|
| Questions evaluated | 6 |
| Hit Rate@4 | 100% |
| Precision@4 | 83.33% |
| MRR | 1.00 |

### Evaluation Report

Automatically generated:

`evaluation/retrieval_evaluation_results.json`

The JSON report contains:

- Evaluation timestamp.
- Overall retrieval metrics.
- Individual question results.
- Expected source filenames.
- Retrieved source filenames.

### Current Limitations

- Evaluation dataset is small.
- Relevance is measured at document level.
- Semantic answer correctness is not evaluated yet.
- Results need validation on a larger and more diverse dataset.

## 18. MLflow Experiment Tracking

### Implementation

Integrated MLflow 3.18.0 into the retrieval evaluation pipeline.

- Configured local SQLite tracking backend.
- Created experiment: `Production RAG Retrieval Evaluation`.
- Logged evaluation parameters:
  - top_k
  - embedding_model
  - evaluation_dataset
- Logged retrieval performance metrics:
  - Hit Rate@K
  - Precision@K
  - Mean Reciprocal Rank (MRR)
- Saved evaluation dataset and results JSON as MLflow artifacts.

### Experiment Results

| Metric | Result |
|---|---:|
| Hit Rate@4 | 100% |
| Precision@4 | 83.33% |
| MRR | 1.00 |

### Validation

- SQLite database initialization: Passed.
- Experiment creation: Passed.
- Experiment run completed: FINISHED.
- Metric logging: Passed.
- Artifact logging: Passed.
- MLflow dashboard access: Passed.
- Experiment and run details visible in UI: Passed.

### Tracking Configuration

- MLflow version: 3.18.0
- Backend: SQLite
- Database: `mlflow.db`
- Dashboard: `http://127.0.0.1:5000`

### Git Configuration

Local MLflow database files and generated artifacts are excluded from Git tracking.

### Current Limitations

- Experiment tracking is currently local.
- No remote MLflow tracking server is configured.
- Evaluation dataset contains only six questions.

## 19. Automated Retrieval Evaluation Tests

### Test Implementation

Created `tests/test_retrieval_evaluation.py`.

Implemented reusable metric calculation in `evaluation/evaluate_retrieval.py`.

### Test Coverage

1. Correct Hit Rate@K calculation.
2. Correct Precision@K calculation.
3. Correct Mean Reciprocal Rank calculation.
4. Empty evaluation results validation.

### Testing Framework

- pytest
- pytest.approx for floating-point comparisons
- pytest.raises for exception validation

### Validation Results

| Test Category | Tests Passed |
|---|---:|
| API tests | 6 |
| PDF ingestion tests | 6 |
| Retrieval evaluation tests | 2 |
| **Total** | **14/14** |

### Overall Result

- Complete automated test suite: 14 passed.
- Retrieval metric calculations: Passed.
- Empty evaluation validation: Passed.
- Existing API and ingestion functionality: Passed.

### Known Warning

One SQLAlchemy deprecation warning originates from the installed MLflow dependency. It does not affect test execution.

## 20. GitHub Actions – Continuous Integration

Implemented automated Continuous Integration (CI) using GitHub Actions.

**Workflow file:** `.github/workflows/ci.yml`

**Trigger events:**
- Push to the `main` branch
- Pull requests targeting the `main` branch
- Manual execution using `workflow_dispatch`

**CI execution steps:**
1. Check out the repository.
2. Set up Python 3.11.
3. Upgrade pip.
4. Install project dependencies from `requirements.txt`.
5. Execute the complete automated test suite using pytest.

**Validation results:**
- Execution environment: GitHub-hosted Ubuntu runner
- Python version: 3.11
- Tests passed: 14
- Test failures: 0
- Warnings: 1
- Execution time: 10.74 seconds
- Workflow status: Successful

**Outcome:** Automated testing is now integrated into the GitHub repository. Code changes pushed to the main branch trigger the workflow, helping identify regressions before further development.

**Note:** This implementation provides Continuous Integration (CI). Automated deployment (CD) has not yet been configured.

## 21. Docker Containerization and Deployment

### Implementation

Containerized the Production RAG Platform using Docker and Docker Compose.

**Files created:**
- `Dockerfile.backend`
- `Dockerfile.frontend`
- `compose.yaml`
- `.dockerignore`
- `requirements-backend.txt`
- `requirements-frontend.txt`

### Backend Container

**Technology:**
- Python 3.11 Slim
- FastAPI
- Uvicorn
- Sentence Transformers
- CPU-only PyTorch
- FAISS

**Configuration:**
- Container name: `rag-backend`
- Internal application port: 8000
- Host port: 8000
- Single Uvicorn worker
- Hugging Face model cache stored in a persistent Docker volume.

### Frontend Container

**Technology:**
- Python 3.11 Slim
- Streamlit
- Requests

**Configuration:**
- Container name: `rag-frontend`
- Application port: 8501
- Host port: 8501
- Backend URL: `http://backend:8000`

### Docker Compose Configuration

Implemented two services:

1. `backend` – FastAPI application.
2. `frontend` – Streamlit application.

Additional configuration:
- Docker internal network for frontend-backend communication.
- Host data directory mounted at `/app/data`.
- Persistent Hugging Face cache volume.
- Environment variables passed through Docker Compose.
- Automatic container restart policy: `unless-stopped`.

### Build and Deployment Commands

Build backend image:

```cmd
docker compose -f compose.yaml build backend
```

Build frontend image:

```cmd
docker compose -f compose.yaml build frontend
```

Start backend:

```cmd
docker compose -f compose.yaml up -d backend
```

Start frontend:

```cmd
docker compose -f compose.yaml up -d frontend
```

Check container status:

```cmd
docker compose -f compose.yaml ps
```

View backend logs:

```cmd
docker compose -f compose.yaml logs --tail=80 backend
```

Check container resource usage:

```cmd
docker stats --no-stream
```

Restart services:

```cmd
docker compose -f compose.yaml restart
```

### Validation Results

| Test | Result |
|---|---|
| Backend Docker image build | Passed |
| Frontend Docker image build | Passed |
| Backend container startup | Passed |
| Frontend container startup | Passed |
| FastAPI health endpoint | Passed |
| Streamlit application launch | Passed |
| Frontend-backend communication | Passed |
| Existing FAISS index loading | Passed |
| Embedding model loading | Passed |
| Query embedding generation | Passed |
| Retrieval of top 4 chunks | Passed |
| Missing API-key error handling | Passed |
| Container restart | Passed |
| Post-restart health check | Passed |

### Docker Retrieval Test

Test question:

`What is the Transformer architecture?`

Observed results:
- Existing FAISS index loaded successfully.
- Total indexed vectors: 80.
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`.
- Embedding dimensions: 384.
- Query embedding generated successfully.
- Four relevant chunks retrieved.

The API returned HTTP 503 during answer generation because the OpenAI API key was not configured.

The frontend displayed the configuration error correctly.

### Container Resource Usage

Observed using `docker stats --no-stream`:

| Metric | Backend | Frontend |
|---|---:|---:|
| Memory usage | 654.7 MiB | 69.41 MiB |
| CPU usage | 0.23% | 0.76% |
| Process count | 25 | 6 |

Docker reported an available memory limit of approximately 1.816 GiB.

### Application Access

- FastAPI: `http://localhost:8000`
- FastAPI health: `http://localhost:8000/health`
- Streamlit: `http://localhost:8501`

### Current Limitations

- Actual LLM-generated responses have not been tested because an OpenAI API key is not configured.
- Docker deployment is currently local.
- Cloud deployment and automated deployment (CD) have not been implemented.
- The Hugging Face model is downloaded into the persistent Docker cache on first use.

### Overall Status

Both frontend and backend Docker containers were successfully built and started.

The application was verified through health checks, frontend-backend communication, embedding model loading, FAISS retrieval, error handling, resource monitoring, and container restart testing.

**Status: Docker containerization and local deployment successfully implemented and validated.**

## 22. Docker Health Checks and Service Readiness

### 22.1 Objective

Docker health checks were implemented to monitor the operational status of the backend and frontend containers.

Previously, Docker Compose used a basic `depends_on` configuration, which controlled startup order but did not wait for the backend application to become healthy.

The configuration was improved to support health-based service dependencies.

### 22.2 Backend Health Check

A health check was added to the backend service in `compose.yaml`.

Configuration:
- Endpoint: `http://localhost:8000/health`
- Interval: 30 seconds
- Timeout: 10 seconds
- Retries: 3
- Start period: 60 seconds

Docker executes a Python HTTP request to verify that the FastAPI health endpoint responds successfully.

### 22.3 Frontend Health Check

A health check was added to the Streamlit frontend.

Configuration:
- Endpoint: `http://localhost:8501/_stcore/health`
- Interval: 30 seconds
- Timeout: 10 seconds
- Retries: 3
- Start period: 20 seconds

The frontend container is considered healthy when the Streamlit health endpoint responds successfully.

### 22.4 Service Dependency Management

The frontend service dependency was updated using:

```yaml
depends_on:
  backend:
    condition: service_healthy
```

This ensures that Docker Compose waits for the backend health check to pass before starting the frontend service.

### 22.5 Validation and Testing

The updated Docker Compose configuration was validated successfully using:

```cmd
docker compose -f compose.yaml config
```

The services were recreated using:

```cmd
docker compose -f compose.yaml up -d
```

Container health status was verified using:

```cmd
docker compose -f compose.yaml ps
```

Observed results:

| Component | Result |
|---|---|
| Backend container | Up (healthy) |
| Frontend container | Up (healthy) |
| Backend health endpoint | Successful |
| Frontend health endpoint | Successful |
| Backend readiness dependency | Validated |

Backend endpoint test:

```cmd
curl http://localhost:8000/health
```
## 23. End-to-End PDF Ingestion, Retrieval, and Cleanup Validation

### 23.1 PDF Upload Validation

Tested PDF upload through the Streamlit frontend using a temporary copy of the existing Transformer research paper.

Validation results:
- PDF uploaded successfully through the frontend.
- Backend extracted text from all 15 pages.
- Text splitter generated 66 chunks.
- Embeddings were generated with 384 dimensions.
- FAISS index was updated from 80 to 146 vectors.
- Ingestion API returned HTTP 200.

### 23.2 Duplicate Upload Protection

Uploaded the same test PDF again.

**Result:** HTTP 409 Conflict, confirming duplicate-file protection.

### 23.3 Retrieval Validation

Submitted the question: "What is the Transformer architecture?"

Backend logs confirmed:
- FAISS index loaded successfully.
- Query embedding generated with shape (1, 384).
- Four relevant chunks retrieved.
- RAG retrieval pipeline completed successfully.

**LLM limitation:** Answer generation returned HTTP 503 because the OpenAI API key was not configured. Retrieval was validated, but LLM-generated answer quality was not tested.

### 23.4 Temporary Data Cleanup

Removed the temporary test PDF and rebuilt the FAISS index using the three original documents.

Final index validation:

| Document | Chunks |
|---|---:|
| attention_is_all_you_need.pdf | 66 |
| NAVIPATH HR INSTITUTIONAL RECRUITMENT CIRCULAR | 12 |
| Junior Data Scientist JD | 2 |
| **Total** | **80** |

Verified that the temporary PDF was removed from the document directory and project root.

### 23.5 Docker Persistence Validation

Executed the following command inside the running backend container:

```cmd
docker compose -f compose.yaml exec backend python -c "import json, faiss; index=faiss.read_index('/app/data/vector_store/faiss.index'); metadata=json.load(open('/app/data/vector_store/metadata.json',encoding='utf-8')); print('Docker FAISS vectors:',index.ntotal); print('Docker metadata records:',len(metadata))"
```

Observed output:

```text
Docker FAISS vectors: 80
Docker metadata records: 80
```

This confirmed that the rebuilt FAISS index and metadata were accessible inside the Docker backend through the persistent data mount.

### 23.6 Final Validation Outcome

- PDF ingestion through Streamlit: Successful
- PDF text extraction and chunking: Successful
- Embedding generation: Successful
- FAISS indexing: Successful
- Duplicate upload protection: Successful
- Semantic retrieval: Successful
- Temporary file cleanup: Successful
- Docker index and metadata persistence: Verified
- Git working tree: Clean

**Overall outcome:** End-to-end PDF ingestion, semantic retrieval, cleanup, and Docker data persistence were validated. LLM answer generation remains dependent on configuring an OpenAI API key.


## Configuration Validation and Automated Testing

### Configuration hardening

The application configuration module (`src/utils/config.py`) includes startup validation for environment variables.

Validated settings:

- `APP_ENV`: supports development, testing, and production.
- `LOG_LEVEL`: validates against Python's supported logging levels.
- `LLM_PROVIDER`: currently supports OpenAI.
- `CHUNK_SIZE`: must be a positive integer.
- `CHUNK_OVERLAP`: must be a non-negative integer smaller than `CHUNK_SIZE`.
- `TOP_K`: must be a positive integer.

Invalid configuration values raise descriptive `ValueError` exceptions during application startup.

The OpenAI API key remains optional during startup. Answer generation reports a configuration error when an API key is required but unavailable.

### Automated configuration tests

Added `tests/test_config.py` with seven parameterized validation cases.

The tests use isolated Python subprocesses to prevent environment-variable overrides from affecting other tests.

Validation results:

- Configuration tests: 7 passed.
- Existing project tests: 14 passed.
- Complete test suite: 21 passed.
- Failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.


### API integration tests

Expanded `tests/test_api.py` with four additional API integration tests for the `/ask` endpoint.

The tests use FastAPI's TestClient and mock the RAG pipeline to validate API behavior without requiring an active LLM provider or external API key.

New test coverage:

- Successful question answering (HTTP 200).
- Invalid question processing (HTTP 400).
- Missing LLM configuration (HTTP 503).
- Unexpected server errors (HTTP 500).

Validation results:

- API tests: 10 passed.
- Complete test suite: 25 passed.
- Failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.


### RAG pipeline integration tests

Added `tests/test_rag_pipeline.py` with six tests covering the complete RAG orchestration workflow.

The tests mock retrieval and answer-generation dependencies to validate pipeline behavior independently of FAISS and external LLM services.

Test coverage:

- Empty question validation.
- Whitespace-only question validation.
- Successful retrieval and answer generation.
- `top_k` parameter forwarding.
- Retrieval error propagation.
- Answer-generation error propagation.

Validation results:

- RAG pipeline tests: 6 passed.
- API tests: 10 passed.
- Complete test suite: 31 passed.
- Failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.


### Answer generator unit tests

Added `tests/test_answer_generator.py` with six unit tests covering answer generation and context preparation.

The tests use a mocked OpenAI client to validate answer-generation behavior without making external API calls or requiring an active API key.

Test coverage:

- Context construction with source and page metadata.
- Empty retrieval fallback response.
- Missing OpenAI API key handling.
- Unsupported LLM provider validation.
- Empty question validation.
- Successful mocked answer generation and source-reference deduplication.

Validation results:

- Answer generator tests: 6 passed.
- RAG pipeline tests: 6 passed.
- API tests: 10 passed.
- Complete test suite: 37 passed.
- Failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.


### Retrieval module unit tests

Added two test modules to validate embedding generation and FAISS vector-store operations.

**Embedding tests — `tests/test_embeddings.py`**

Three tests cover:

- Embedding model initialization and caching.
- Empty text list validation.
- NumPy embedding generation with normalized vectors.

**Vector store tests — `tests/test_vector_store.py`**

Fourteen tests cover:

- Empty chunk validation.
- FAISS index creation and persistence.
- Metadata storage and loading.
- Missing index and metadata handling.
- Index and metadata count mismatch validation.
- Similarity search query validation.
- Invalid `top_k` handling.
- Ranked similarity search results.
- Limiting results to available vectors.
- Adding new documents to an existing index.
- Embedding dimension mismatch validation.
- Preserving existing document metadata.

**Latest validation results:**

- Embedding tests: 3 passed.
- Vector store tests: 14 passed.
- Complete test suite: 54 passed.
- Failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.


### Document ingestion unit tests

Added two test modules to validate PDF extraction and document text splitting.

**PDF loader tests — `tests/test_pdf_loader.py`**

Six tests cover:

- Missing PDF file validation.
- Unsupported file extension validation.
- Page-by-page PDF text extraction.
- Source filename and page metadata preservation.
- Skipping blank pages and pages without extractable text.
- Uppercase PDF extension support.

The PDF reader is mocked to provide predictable test inputs without requiring external PDF documents.

**Text splitter tests — `tests/test_text_splitter.py`**

Seven tests cover:

- Empty document input handling.
- Text chunk creation.
- Source and page metadata preservation.
- Configured chunk size and overlap settings.
- Metadata preservation across multiple pages.
- Independent chunk numbering for each page.
- Missing text field validation.

**Latest validation results:**

- PDF loader tests: 6 passed.
- Text splitter tests: 7 passed.
- Complete test suite: 67 passed.
- Failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.


### End-to-end RAG workflow integration test

Added `tests/test_rag_workflow_integration.py` to validate the complete document ingestion and retrieval workflow.

**Workflow coverage:**

1. PDF text extraction using the PDF loader.
2. Document splitting using RecursiveCharacterTextSplitter.
3. Embedding generation using deterministic mock embeddings.
4. FAISS index creation and persistence.
5. FAISS index loading and metadata validation.
6. Similarity-based retrieval using the real FAISS implementation.
7. RAG pipeline execution with mocked answer generation.
8. Source filename and page metadata verification.

**Testing approach:**

- Framework: pytest
- PDF parsing: Mocked PDF reader
- Text splitting: Real implementation
- Embeddings: Mocked deterministic NumPy vectors
- Vector database: Real FAISS index
- Similarity retrieval: Real implementation
- LLM answer generation: Mocked
- File isolation: pytest tmp_path
- Dependency replacement: pytest monkeypatch

The test uses a temporary vector-store directory to avoid modifying the project's actual FAISS index.

**Validation results:**

- End-to-end integration test: 1 passed.
- Complete automated test suite: 68 passed.
- Test failures: 0.
- Warnings: 1 existing MLflow SQLAlchemy deprecation warning.
- Execution time: 128.32 seconds.

**Outcome:**

The complete PDF ingestion, text splitting, vector indexing, similarity retrieval, and RAG orchestration workflow is covered by an automated integration test. External embedding-model execution and LLM answer generation are mocked, so this test does not validate live LLM responses.


