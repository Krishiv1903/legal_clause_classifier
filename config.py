import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Input/output paths
INPUT_FILE = BASE_DIR / "data" / "input" / "clauses.json"
OUTPUT_FILE = BASE_DIR / "data" / "output" / "classified_clauses.json"

# Legal documents used for GraphRAG
LEGAL_CORPUS_DIR = BASE_DIR / "data" / "legal_corpus"
GRAPH_FILE = BASE_DIR / "data" / "legal_graph.json"

# Annotated datasets used for semantic classification
DATASETS_DIR = BASE_DIR / "data" / "datasets"
FSDK_DIR = DATASETS_DIR / "FSDK"
MAPP_DIR = DATASETS_DIR / "MAPP_Corpus"
OPP115_DIR = DATASETS_DIR / "OPP-115"
UNFAIR_TOS_DIR = DATASETS_DIR / "UnfairToS"
LEXGLUE_DIR = DATASETS_DIR / "LexGLUE"
DATASET_VECTOR_DIR = BASE_DIR / "data" / "dataset_vector_store"

# Classification ontology
ONTOLOGY_FILE = BASE_DIR / "data" / "ontology" / "categories.json"

# Generated vector database
VECTOR_DIR = BASE_DIR / "data" / "vector_store"

# Models
EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Retrieval
TOP_K_LEGAL = int(os.getenv("TOP_K_LEGAL", "5"))
TOP_K_CATEGORIES = int(os.getenv("TOP_K_CATEGORIES", "5"))

# PDF chunking
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# ML Model
ML_MODEL_DIR = BASE_DIR / "data" / "ml_model"
ML_MODEL_FILE = ML_MODEL_DIR / "clause_classifier.joblib"

ML_CONFIDENCE_THRESHOLD = float(os.getenv("ML_CONFIDENCE_THRESHOLD", "0.0"))
ML_MARGIN_THRESHOLD = float(os.getenv("ML_MARGIN_THRESHOLD", "0.0"))
MAX_CONCURRENT_LLM_CALLS = int(os.getenv("MAX_CONCURRENT_LLM_CALLS", "4"))