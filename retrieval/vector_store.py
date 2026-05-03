"""
Vector Store Module (ChromaDB)

Wraps ChromaDB to provide a clean interface for storing and querying
embedded document chunks.

ChromaDB persists data to disk, so documents only need to be ingested once.
On subsequent runs, the stored vectors are loaded automatically.

Key concepts:
    - Collection: A named container in ChromaDB (like a table in SQL)
    - Embedding: The vector representation of a text chunk
    - Cosine similarity: The similarity metric used — measures the angle
      between two vectors (1.0 = identical direction, 0.0 = unrelated)
"""

from typing import List, Dict

import chromadb

import config


def get_chroma_client() -> chromadb.PersistentClient:
    """
    Create and return a ChromaDB client that persists data to disk.

    Data is saved to the path defined by CHROMA_PERSIST_DIR in your .env.
    This means ingested documents survive between program restarts — you
    don't need to re-ingest on every run.

    Returns:
        A ChromaDB PersistentClient instance.
    """
    return chromadb.PersistentClient(path=config.CHROMA_PERSIST_DIR)


def get_or_create_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    """
    Retrieve the existing ChromaDB collection or create it if it doesn't exist yet.

    The metadata sets cosine distance as the similarity metric so that
    semantically similar texts score highest in queries.

    Args:
        client: An active ChromaDB PersistentClient.

    Returns:
        A ChromaDB Collection object ready for storing or querying.
    """
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_chunks(chunks: List[Dict], embeddings: List[List[float]]) -> None:
    """
    Store document chunks and their pre-computed embeddings in ChromaDB.

    Each chunk gets a unique string ID built from its source file and
    chunk index so that re-ingesting the same document won't create
    duplicate entries (ChromaDB will upsert by ID).

    Args:
        chunks: List of chunk dicts with "text", "source", and "chunk_index" keys.
        embeddings: List of embedding vectors, one float list per chunk.
                    Must be the same length as chunks.
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    ids = [
        f"{chunk['source']}::chunk_{chunk['chunk_index']}"
        for chunk in chunks
    ]
    documents = [chunk["text"] for chunk in chunks]
    metadatas = [
        {"source": chunk["source"], "chunk_index": chunk["chunk_index"]}
        for chunk in chunks
    ]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    print(f"[VectorStore] Stored {len(chunks)} chunks in collection '{config.COLLECTION_NAME}'.")


def document_exists(source: str) -> bool:
    """
    Check whether any chunks from a given source file are already stored.

    Used by the pipeline to skip re-ingestion on subsequent runs.

    Args:
        source: The file path string used as the "source" metadata field when
                chunks were originally stored (matches the chunk["source"] value).

    Returns:
        True if at least one chunk from this source exists in the collection.
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client)
    results = collection.get(where={"source": source}, limit=1)
    return len(results["ids"]) > 0


def query_vector_store(query_embedding: List[float], top_k: int = 5) -> List[Dict]:
    """
    Retrieve the top_k document chunks most semantically similar to the query.

    ChromaDB computes cosine distance between the query embedding and every
    stored chunk embedding, then returns the closest matches.

    Args:
        query_embedding: The embedded query vector as a list of floats.
                         Produced by embedder.embed_query().
        top_k: Number of most-similar chunks to return.

    Returns:
        A list of dicts (up to top_k entries), each containing:
            - "text":     The chunk text content.
            - "source":   Original document file path.
            - "distance": Cosine distance score (lower = more similar, range 0–2).
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "distance": dist,
        })

    return retrieved
