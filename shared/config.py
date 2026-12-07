import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K: int = int(os.getenv("TOP_K", "5"))
MIN_SIMILARITY: float = float(os.getenv("MIN_SIMILARITY", "0.35"))

MAX_FILE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB
MAX_CORPUS_FILES: int = 20

CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "policyiq_chunks")
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
AUDIT_DB: str = os.getenv("AUDIT_DB", "policyiq.db")