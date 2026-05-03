"""
Central configuration module.

Loads all settings from environment variables (.env file).
Import this module anywhere in the project to access config values.

Usage:
    import config
    print(config.GROQ_MODEL)
"""

import os
from dotenv import load_dotenv

# Load variables from .env into the process environment
load_dotenv()

# --- Groq ---
# Your Groq API key — set this in .env, never hardcode it
# Get a free key from: https://console.groq.com
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

# Groq model used for routing, entity extraction, and final answer generation
# llama-3.3-70b-versatile is the best free model on Groq — fast and highly capable
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# --- ChromaDB ---
# Directory where ChromaDB will persist its data between program runs
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

# Name of the ChromaDB collection that stores document chunks + embeddings
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "hybrid_rag")

# --- Embeddings ---
# Sentence-transformers model name — this runs locally, no API key needed
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# --- Chunking ---
# Number of characters in each chunk when splitting a document
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))

# Characters that overlap between consecutive chunks to preserve context at boundaries
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

# --- Retrieval ---
# How many top-matching chunks to retrieve from ChromaDB per query
TOP_K: int = int(os.getenv("TOP_K", "5"))
