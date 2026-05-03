"""
Ingestion package.

Contains modules for loading documents, splitting them into chunks,
generating embeddings, and building a knowledge graph.

Modules:
    chunker       — Load files and split into overlapping text chunks
    embedder      — Convert text chunks into vector embeddings (local, no API key)
    graph_builder — Extract entities and relationships via Claude, build NetworkX graph
"""
