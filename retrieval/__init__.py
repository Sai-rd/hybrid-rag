"""
Retrieval package.

Contains modules for the two retrieval paths and the query router.

Modules:
    vector_store  — ChromaDB wrapper: store and query embedded chunks
    graph_store   — NetworkX wrapper: query knowledge graph by entity proximity
    router        — Claude-powered classifier that picks the retrieval path for a query
"""
