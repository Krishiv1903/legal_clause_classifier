# Legal Clause Classifier

<div align="center">

**A hybrid, retrieval-augmented legal clause classification system**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-00A4EF)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-Dataset%20Dependent-lightgrey)](#license-and-data-notices)

Classify legal and contractual clauses into one of 18 standardized categories using a calibrated local SVM first, with dataset retrieval and legal GraphRAG context supporting a Groq/Gemini LLM fallback.

</div>

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Classification Flow](#classification-flow)
- [Supported Categories](#supported-categories)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [Run the CLI Pipeline](#run-the-cli-pipeline)
- [Run the FastAPI Service](#run-the-fastapi-service)
- [API Reference](#api-reference)
- [Training and Benchmarking](#training-and-benchmarking)
- [Model Performance](#model-performance)
- [Input and Output Examples](#input-and-output-examples)
- [Docker](#docker)
- [Logging](#logging)
- [Troubleshooting](#troubleshooting)
- [License and Data Notices](#license-and-data-notices)

---

## Overview

The project accepts individual clauses or a document containing a list of clauses and produces a category, confidence score, explanation, and classification method for every clause.

The hybrid design prioritizes cost and latency:

1. **Try the calibrated local SVM.**
2. **Accept the prediction** only when confidence and margin thresholds are met.
3. **Use an LLM fallback** for uncertain clauses.
4. **Supply the LLM with semantic dataset examples and legal graph context.**
5. **Route Groq first, then Gemini**, with cooldown handling for temporary provider failures.

> This system is a machine-learning and retrieval demonstration. It does not provide legal advice and should not replace a qualified legal professional.

## Key Features

- **Hybrid ML/LLM classification** — local prediction followed by targeted LLM fallback
- **Calibrated Linear SVM** — TF-IDF + One-vs-Rest with tuned confidence and margin thresholds
- **Two-stage retrieval** — FAISS semantic search over both policy examples and Indian legal text
- **Legal GraphRAG** — NetworkX graph linking documents, PDF chunks, next-chunk relationships, and categories
- **Provider fallback** — Groq priority, Gemini fallback, and provider cooldown management
- **Strict structured output** — category, confidence, reason, classification method, and provider
- **Policy-level validation** — training, validation, and test policies are kept separate
- **FastAPI endpoint** — analyze clause batches through `/api/classification/analyze`
- **JSON logging** — structured events written to standard output
- **Model benchmarking** — five baseline models plus the production calibrated SVM

## Architecture

```mermaid
flowchart LR
    A[Clause Input] --> B[Sentence Embedding\nBAAI/bge-base-en-v1.5]
    B --> C[Dataset FAISS Search]
    B --> D[Legal FAISS Search]
    D --> E[Legal Graph Retriever]
    A --> F[Calibrated Linear SVM]
    F -->|Accepted| G[Local Classification]
    F -->|Uncertain| H{LLM Router}
    C --> H
    E --> H
    H -->|Primary| I[Groq]
    H -->|Fallback| J[Gemini]
    G --> K[Structured JSON Result]
    I --> K
    J --> K
```

### Knowledge Sources

| Source | Purpose | Storage |
|---|---|---|
| OPP-115 | Labeled policy clauses and local SVM training | Dataset loader + FAISS |
| LexGLUE | Additional normalized clause examples | FAISS context retrieval |
| Indian legal corpus | Legal context for retrieval and GraphRAG | PDF chunks + FAISS + NetworkX |
| Classification ontology | Defines the 18 valid category names | `data/ontology/categories.json` |

The project also includes FSDK and MAPP corpus directories. The current loader maps OPP-115 and LexGLUE and explicitly skips unmapped FSDK/MAPP data.

## Classification Flow

1. A clause batch is loaded from the JSON file or FastAPI request.
2. Every clause is encoded using `BAAI/bge-base-en-v1.5`.
3. FAISS retrieves similar annotated dataset examples.
4. FAISS retrieves similar legal-corpus chunks.
5. The graph retriever expands legal matches with nearby and category-related nodes.
6. The calibrated local SVM predicts the top category.
7. The prediction is accepted only if:
   - top-category confidence meets `ML_CONFIDENCE_THRESHOLD`
   - top-versus-second-category margin meets `ML_MARGIN_THRESHOLD`
8. Uncertain clauses are sent to Groq or Gemini with the ontology and retrieved context.
9. Provider responses are validated against the ontology and returned as JSON.

## Supported Categories

| Category | Category | Category |
|---|---|---|
| Acceptance | Account | User Obligations |
| Payments | Refunds | Data Collection |
| Data Processing | Data Sharing | Data Retention |
| Data Security | Privacy Rights | Cookies and Tracking |
| Intellectual Property | User Content | Termination |
| Limitation of Liability | Dispute Resolution | Changes to Terms |

The complete descriptions are maintained in `data/ontology/categories.json`.

## Project Structure

```text
legal_clause_classifier/
├── api.py                         # FastAPI application
├── main.py                        # CLI entry point
├── pipeline.py                    # Shared classification orchestration
├── config.py                      # Paths and environment configuration
├── logger.py                      # Structured JSON logger
├── compare_classifiers.py         # Six-model benchmark and plots
├── Dockerfile                     # CLI container image
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment template
├── data/
│   ├── input/clauses.json         # CLI input document
│   ├── output/                    # Classification and benchmark outputs
│   ├── ontology/categories.json   # Valid categories and descriptions
│   ├── legal_corpus/              # Source legal PDFs
│   ├── datasets/                  # OPP-115, LexGLUE, FSDK, MAPP
│   ├── ml_model/                  # Trained SVM and training report
│   ├── vector_store/              # Legal FAISS index
│   └── dataset_vector_store/      # Dataset FAISS index
├── datasets/loader.py             # OPP-115 and LexGLUE loaders
├── embeddings/                    # Sentence embedding and FAISS store
├── graph/                         # Legal graph construction/retrieval
├── llm/                           # Groq/Gemini providers and router
└── ml/                            # Training, thresholds, and SVM inference
```

## Requirements

- Windows, Linux, or macOS
- Python 3.11 or newer
- Internet access for Hugging Face model download and hosted LLM APIs
- A Groq or Gemini API key for uncertain-clause fallback
- Sufficient disk space for the embedding model and FAISS indexes

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Krishiv1903/legal_clause_classifier.git
cd legal_clause_classifier
```

### 2. Create a virtual environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

FastAPI dependencies are not listed in the current `requirements.txt`. Install them before starting the API:

```bash
python -m pip install fastapi uvicorn
```

### 4. Configure environment variables

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Add at least one LLM key:

```dotenv
GROQ_API_KEY=your_groq_key
# or
GEMINI_API_KEY=your_gemini_key
```

## Configuration

| Variable | Default | Description |
|---|---:|---|
| `GROQ_API_KEY` | — | Groq API key |
| `GEMINI_API_KEY` | — | Gemini API key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model name |
| `GEMINI_MODEL` | `gemini-3.8-flash` | Gemini model name |
| `TOP_K_LEGAL` | `5` | Legal chunks retrieved for GraphRAG |
| `TOP_K_CATEGORIES` | `5` | Similar dataset examples retrieved |
| `CHUNK_SIZE` | `1200` | Legal PDF chunk size |
| `CHUNK_OVERLAP` | `200` | Characters shared between adjacent chunks |
| `ML_CONFIDENCE_THRESHOLD` | `0.0` | Minimum local-SVM confidence |
| `ML_MARGIN_THRESHOLD` | `0.0` | Minimum top-versus-second-label margin |
| `MAX_CONCURRENT_LLM_CALLS` | `4` | Maximum simultaneous fallback requests |

If a trained SVM is missing, the pipeline trains it automatically using mapped OPP-115 examples. The generated model is saved to `data/ml_model/clause_classifier.joblib`.

## Run the CLI Pipeline

Place clauses in `data/input/clauses.json`, using the structure shown below, then run:

```bash
python main.py
```

The pipeline writes:

```text
data/output/classified_clauses.json
```

Startup behavior:

- Builds `data/legal_graph.json` if it is missing.
- Builds missing or empty FAISS indexes.
- Trains the local SVM if `data/ml_model/clause_classifier.joblib` is missing.
- Loads the Hugging Face embedding model from `BAAI/bge-base-en-v1.5`.

## Run the FastAPI Service

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

Open:

- API documentation: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/health>

The pipeline initializes once during FastAPI lifespan startup and is reused for subsequent requests.

## API Reference

### Health

```http
GET /health
```

Response:

```json
{
  "status": "ok"
}
```

### Analyze Clauses

```http
POST /api/classification/analyze
Content-Type: application/json
```

Request body:

```json
{
  "document_id": "DOC-001",
  "title": "Example Terms",
  "clauses": [
    {
      "id": "C1",
      "text": "You may request deletion of your personal information."
    },
    {
      "id": "C2",
      "text": "We may terminate accounts that violate these Terms."
    }
  ]
}
```

Example response:

```json
{
  "document_id": "DOC-001",
  "title": "Example Terms",
  "clauses": [
    {
      "id": "C1",
      "clause": "You may request deletion of your personal information.",
      "category": "Privacy Rights",
      "confidence": 0.91,
      "reason": "Classified by the local calibrated SVM model.",
      "classification_method": "local_ml",
      "provider": "local"
    }
  ]
}
```

If no clauses are supplied, the API returns HTTP `400`. Initialization failures return `503`, and other classification failures return `500`.

## Training and Benchmarking

Train or retrain the calibrated SVM:

```bash
python -m ml.trainer
```

The trainer:

- Loads mapped OPP-115 examples.
- Splits examples by policy source: 70% training, 15% validation, 15% testing.
- Builds TF-IDF unigrams/bigrams.
- Trains a calibrated One-vs-Rest Linear SVM.
- Tunes confidence and margin thresholds on validation data.
- Evaluates the untouched test split.
- Saves `data/ml_model/clause_classifier.joblib`.
- Writes `data/ml_model/training_report.json`.

Run the model comparison:

```bash
python compare_classifiers.py
```

It compares the production calibrated SVM against:

- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM
- Random Forest
- SGD with hinge loss

Outputs are written to `data/output/model_comparison/` as CSV/JSON files and PNG plots.

## Model Performance

The saved test report records:

| Metric | Result |
|---|---:|
| Macro F1 | `0.67877` |
| Micro F1 | `0.77903` |
| Exact-match subset accuracy | `54.94%` |
| Accepted-precision coverage | `91.02%` |
| Local coverage | `98.56%` |
| LLM fallback rate | `1.44%` |
| Test examples | `486` |

The tuned validation threshold was approximately `0.36` confidence with a `0.0` margin. On the test set, 479 of 486 clauses were accepted locally.

These metrics describe the production model and benchmark artifacts shipped in the repository. Re-training may produce different thresholds or scores because the dataset and split can change.

## Input and Output Examples

CLI input:

```json
{
  "document_id": "DOC-001",
  "title": "Example Terms",
  "clauses": [
    {
      "id": "C1",
      "text": "We may update these Terms and notify you by email."
    }
  ]
}
```

CLI output:

```json
[
  {
    "id": "C1",
    "clause": "We may update these Terms and notify you by email.",
    "category": "Changes to Terms",
    "confidence": 0.82,
    "reason": "Classified by the local calibrated SVM model.",
    "classification_method": "local_ml",
    "provider": "local"
  }
]
```

The repository includes a synthetic 48-clause OTT document in `data/input/clauses.json`.

## Docker

Build and run the CLI container:

```bash
docker build -t legal-clause-classifier .
docker run --rm --env-file .env legal-clause-classifier
```

The Docker image's default command runs `python main.py`. It does not start the FastAPI server.

To serve the API from Docker, run an overridden command:

```bash
docker run --rm --env-file .env -p 8000:8000 legal-clause-classifier \
  uvicorn api:app --host 0.0.0.0 --port 8000
```

## Logging

The application emits JSON-formatted logs to standard output. A typical event includes:

- UTC timestamp
- Log level
- Human-readable message
- Structured event name
- Optional event-specific data

Examples include `pipeline_start`, `local_ml_prediction`, `provider_cooldown`, `llm_provider_success`, and `pipeline_complete`.

## Troubleshooting

### `No LLM provider is configured`

Set `GROQ_API_KEY`, `GEMINI_API_KEY`, or both in `.env`.

### Hugging Face model download fails

Check network access and proxy settings. The embedding model is downloaded to Hugging Face cache on first use.

### Missing SVM model

Run:

```bash
python -m ml.trainer
```

The OPP-115 annotations and sanitized policy directories must be present and contain enough examples.

### Missing or empty FAISS index

The pipeline rebuilds the legal and dataset indexes automatically when required. Delete only the affected generated index/document pair if a rebuild is needed.

### `ModuleNotFoundError: fastapi` or `uvicorn`

Install the API dependencies:

```bash
python -m pip install fastapi uvicorn
```

### LLM calls are skipped

Providers may be in cooldown after rate limits or server errors. Review JSON logs for `provider_cooldown` events.

## License and Data Notices

The source repository does not include a top-level project license. Verify dataset and source-document licenses before redistribution or commercial use.

The repository includes dataset-specific materials, including a FSDK license and corpus documentation. External legal PDFs and dataset files may have separate terms. The included OTT clause JSON is synthetic test data.
