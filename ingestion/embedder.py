"""
Embedder Module

Converts text chunks into dense vector embeddings using a local
sentence-transformers model. No API key is required — the model
downloads automatically on first use (~90MB) and runs on CPU.

The default model 'all-MiniLM-L6-v2' produces 384-dimensional vectors
and is a solid balance between speed and semantic quality.
"""

from typing import List
import numpy as np

# Lazy-loaded model singleton — avoids re-loading on every call
_model = None


def _get_model(model_name: str):
    """
    Load and cache the sentence-transformers model (singleton pattern).

    The model is downloaded and loaded only once per process. Subsequent
    calls return the already-loaded instance, avoiding repeated disk I/O.

    Args:
        model_name: HuggingFace model identifier (e.g. 'all-MiniLM-L6-v2').

    Returns:
        A loaded SentenceTransformer model instance ready for inference.
    """
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        print(f"[Embedder] Loading model '{model_name}'...")
        print("[Embedder] (First run: model will download automatically — ~90MB)")
        _model = SentenceTransformer(model_name)
        print("[Embedder] Model loaded successfully.")
    return _model


def embed_texts(texts: List[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """
    Convert a list of text strings into a 2D array of embedding vectors.

    Each row in the returned array corresponds to one input text.
    The array shape is (len(texts), embedding_dim) — 384 columns for
    the default all-MiniLM-L6-v2 model.

    Args:
        texts: List of text strings to embed (typically document chunks).
        model_name: Sentence-transformers model identifier to use.

    Returns:
        A numpy ndarray of shape (len(texts), embedding_dim) with float32 values.
    """
    model = _get_model(model_name)
    # show_progress_bar is useful when embedding many chunks during ingestion
    embeddings = model.encode(texts, show_progress_bar=len(texts) > 10)
    return np.array(embeddings)


def embed_query(query: str, model_name: str = "all-MiniLM-L6-v2") -> List[float]:
    """
    Embed a single query string and return it as a plain Python list of floats.

    ChromaDB's query API expects embeddings as a list of floats (not a numpy
    array), so this function returns that format directly.

    Args:
        query: The user's natural language search query.
        model_name: Sentence-transformers model identifier to use.

    Returns:
        A list of floats representing the query's embedding vector.
    """
    model = _get_model(model_name)
    embedding = model.encode([query])[0]
    return embedding.tolist()
