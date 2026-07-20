"""
Central configuration for the Multi-Agent AI Customer Support Assistant.
Loads settings from environment variables (via .env) with sensible defaults
so the project runs out of the box even without any API keys configured.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load variables from a .env file if present
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# --- Server ---
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))

# --- LLM ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
USE_REAL_LLM = bool(OPENAI_API_KEY)

# --- Knowledge base / RAG ---
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
TOP_K_CHUNKS = 3          # number of chunks retrieved per query
CHUNK_SIZE = 400          # characters per chunk
CHUNK_OVERLAP = 60        # overlap between consecutive chunks

# --- Conversation memory ---
MAX_HISTORY_TURNS = 20     # how many turns to keep per session in memory
