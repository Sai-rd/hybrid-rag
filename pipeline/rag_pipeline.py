"""
RAG Pipeline Module

The main orchestration layer. Ties all components together into two
simple public methods:

    pipeline.ingest(file_path)  — Load, chunk, embed, and graph-build a document.
    pipeline.query(question)    — Route, retrieve, and generate an answer.

Typical usage:
    from pipeline.rag_pipeline import HybridRAGPipeline

    pipeline = HybridRAGPipeline()
    pipeline.ingest("data/sample_leave_policy.txt")

    answer = pipeline.query("How does maternity leave interact with annual leave?")
    print(answer)
"""

import os
import pickle
from typing import List

import networkx as nx
from groq import Groq

import config
from ingestion.chunker import chunk_document
from ingestion.embedder import embed_texts, embed_query
from ingestion.graph_builder import build_graph_from_chunks
from retrieval.vector_store import add_chunks, query_vector_store, document_exists
from retrieval.graph_store import get_subgraph_context
from retrieval.router import route_query
from retrieval.topic_guard import check_topic, REJECTION_MESSAGE


ANSWER_PROMPT = """You are a helpful HR assistant. Answer the employee's question using the HR policy context provided below.

Rules:
- Answer based on what the policy documents say
- If the question is phrased personally (e.g. "how many leaves do I have?", "can I take leave?"), interpret it as asking about the general policy entitlement — not a personal account balance
- If asked to add, sum, or total leave days across multiple leave types (e.g. "add sick leave and annual leave"), look for the specific number of days for each leave type in the context. If exact day counts are found for all requested types, provide the arithmetic total with a clear breakdown (e.g. "Annual Leave: 21 days + Sick Leave: 14 days = 35 days total"). If a specific leave type has no number of days defined in the context, state: "No number of days has been defined for [leave type] in the policy."
- If the context genuinely does not cover the topic at all, say: "I don't have enough information in the provided documents to answer that."
- Be concise and direct

Context:
{context}

Employee question: {question}

Answer:"""


class HybridRAGPipeline:
    """
    End-to-end Hybrid RAG pipeline that combines vector search and knowledge graph retrieval.

    The pipeline maintains an in-memory NetworkX graph for the current session.
    The ChromaDB vector store persists to disk automatically between sessions.

    Attributes:
        graph (nx.Graph): In-memory knowledge graph built during ingestion.
        client (Groq): Reusable Groq client for answer generation.
    """

    def __init__(self):
        """
        Initialize the pipeline with an empty graph and a shared Groq client.

        The graph is empty until documents are ingested via self.ingest().
        The ChromaDB collection is loaded from disk automatically when queried.
        """
        self.graph: nx.Graph = nx.Graph()
        self.client = Groq(api_key=config.GROQ_API_KEY)

    def _graph_cache_path(self, file_path: str) -> str:
        """Return the disk path where this document's graph pickle is stored."""
        safe_name = os.path.basename(file_path).replace(".", "_")
        return os.path.join(config.CHROMA_PERSIST_DIR, f"graph_{safe_name}.pkl")

    def ingest(self, file_path: str) -> None:
        """
        Ingest a document into both the vector store and the knowledge graph.

        On the first run, performs full ingestion (chunk → embed → store → graph build)
        and saves the resulting graph to disk as a pickle alongside the ChromaDB data.

        On subsequent runs, detects that the document is already in ChromaDB and loads
        the cached graph from disk instead — skipping all LLM calls and embedding work.

        Args:
            file_path: Path to the document file (.txt, .md, or .pdf).
        """
        graph_cache = self._graph_cache_path(file_path)

        # Skip full ingestion if both the vector store and graph cache already exist
        if document_exists(file_path) and os.path.exists(graph_cache):
            print(f"[Pipeline] '{file_path}' already ingested — loading from cache.")
            with open(graph_cache, "rb") as f:
                cached_graph = pickle.load(f)
            self.graph = nx.compose(self.graph, cached_graph)
            print(
                f"[Pipeline] Graph loaded: {self.graph.number_of_nodes()} nodes, "
                f"{self.graph.number_of_edges()} edges.\n"
            )
            return

        print(f"\n[Pipeline] Starting ingestion: {file_path}")

        # Step 1: Chunk
        chunks = chunk_document(file_path, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        print(f"[Pipeline] Split into {len(chunks)} chunks.")

        # Step 2: Embed
        texts = [c["text"] for c in chunks]
        embeddings_array = embed_texts(texts, config.EMBEDDING_MODEL)
        embeddings_list = embeddings_array.tolist()
        print(f"[Pipeline] Embedded {len(embeddings_list)} chunks.")

        # Step 3: Store in ChromaDB
        add_chunks(chunks, embeddings_list)

        # Step 4: Build knowledge graph
        new_graph = build_graph_from_chunks(chunks)

        # Step 5: Save graph to disk so future runs can skip this step
        os.makedirs(config.CHROMA_PERSIST_DIR, exist_ok=True)
        with open(graph_cache, "wb") as f:
            pickle.dump(new_graph, f)
        print(f"[Pipeline] Graph cached to disk: {graph_cache}")

        # Step 6: Merge — supports ingesting multiple documents per session
        self.graph = nx.compose(self.graph, new_graph)
        print(
            f"[Pipeline] Graph updated: {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges total."
        )
        print(f"[Pipeline] Ingestion complete: {file_path}\n")

    def query(self, question: str) -> str:
        """
        Answer a natural language question using the hybrid retrieval strategy.

        Processing steps:
          1. Guard  — Reject the query immediately if it is off-topic.
          2. Route  — LLM classifies the query as "vector", "graph", or "hybrid".
          3. Retrieve — Fetch relevant content from the selected source(s).
          4. Generate — Build a context-rich prompt and call Groq for the answer.

        Args:
            question: The user's natural language question.

        Returns:
            A string containing the model's answer grounded in the retrieved context.
            Returns a polite "no information" message if no context is found.
        """
        print(f"\n[Pipeline] Processing query: '{question}'")

        # Step 1: Topic guard — reject off-topic queries before any retrieval
        guard = check_topic(question)
        if not guard["allowed"]:
            print(f"[Pipeline] Blocked by topic guard: {guard['reason']}")
            return REJECTION_MESSAGE

        # Step 2: Route the query
        routing = route_query(question)
        route = routing["route"]
        print(f"[Pipeline] Route → {route.upper()} | Reason: {routing['reasoning']}")

        context_sections: List[str] = []

        # Step 3a: Vector retrieval — for "vector" or "hybrid" routes
        if route in ("vector", "hybrid"):
            query_emb = embed_query(question, config.EMBEDDING_MODEL)
            vector_results = query_vector_store(query_emb, config.TOP_K)
            if vector_results:
                context_sections.append("=== Relevant Document Chunks ===")
                for r in vector_results:
                    context_sections.append(r["text"])

        # Step 3b: Graph retrieval — for "graph" or "hybrid" routes
        if route in ("graph", "hybrid"):
            graph_results = get_subgraph_context(self.graph, question)
            if graph_results:
                context_sections.append("=== Knowledge Graph Relationships ===")
                for r in graph_results:
                    context_sections.append(r["context"])

        if not context_sections:
            return (
                "I could not find any relevant information in the ingested documents "
                "to answer your question."
            )

        # Step 4: Generate the answer
        context_text = "\n".join(context_sections)
        prompt = ANSWER_PROMPT.format(context=context_text, question=question)

        response = self.client.chat.completions.create(
            model=config.GROQ_MODEL,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )

        return response.choices[0].message.content.strip()
