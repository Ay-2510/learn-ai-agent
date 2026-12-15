
from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Document folder
DOCUMENTS_DIR = BASE_DIR / "documents"

# Chroma database
CHROMA_DIR = BASE_DIR / "chroma_db"

# Evaluation folder
EVALUATION_DIR = BASE_DIR / "evaluation"

# Ollama configuration
OLLAMA_BASE_URL = "http://localhost:11434"

# LLM used to generate answers
LLM_MODEL = "llama3.1:8b"

# Embedding model
EMBEDDING_MODEL = "nomic-embed-text"

# Chunking configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Retrieval configuration
VECTOR_TOP_K = 8
BM25_TOP_K = 8
FINAL_TOP_K = 4

# Re-ranking model
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Chroma collection
COLLECTION_NAME = "mms_knowledge"
