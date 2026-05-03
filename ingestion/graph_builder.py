"""
Knowledge Graph Builder Module

Uses the Claude API to extract named entities and the relationships between
them from each text chunk. Entities become nodes and relationships become
edges in a NetworkX graph.

Why a knowledge graph?
    Vector search finds chunks that are semantically similar to a query.
    A knowledge graph finds HOW concepts connect to each other — essential
    for queries like "How does maternity leave interact with annual leave?"
    which require traversing entity relationships, not just similarity.
"""

import json
import re
from typing import Dict, List, Tuple

import networkx as nx
from groq import Groq

import config


# Prompt that instructs Claude to extract structured entities and relationships.
# Double braces {{ }} are used to escape literal braces in Python's .format().
EXTRACTION_PROMPT = """You are an expert at extracting structured information from text.

Given the following text passage, extract:
1. Entities: Important concepts, policies, rules, leave types, roles, or objects mentioned.
2. Relationships: How these entities are connected or interact with each other.

Return ONLY a valid JSON object in this exact format (no extra text, no markdown):
{{
  "entities": [
    {{"name": "entity name", "type": "entity type (e.g. LeaveType, Policy, Role, Duration)"}}
  ],
  "relationships": [
    {{"source": "entity name", "target": "entity name", "relation": "short relationship description"}}
  ]
}}

Text passage:
{text}"""


def extract_entities_and_relations(
    text: str, client: Groq
) -> Tuple[List[Dict], List[Dict]]:
    """
    Call the Groq LLM to extract entities and relationships from a single text chunk.

    Sends the chunk with a structured extraction prompt and parses the JSON response.
    If the model wraps the JSON in markdown code fences (```json ... ```) those are
    stripped before parsing.

    Args:
        text: A text chunk from the document (typically 500 characters).
        client: An initialized Groq client instance.

    Returns:
        A tuple of two lists:
            - entities:      List of {"name": str, "type": str} dicts.
            - relationships: List of {"source": str, "target": str, "relation": str} dicts.
        Returns ([], []) if the response cannot be parsed.
    """
    prompt = EXTRACTION_PROMPT.format(text=text)

    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = response.choices[0].message.content.strip()

    # Strip markdown code fences that Claude occasionally adds
    response_text = re.sub(r"^```(?:json)?\n?", "", response_text)
    response_text = re.sub(r"\n?```$", "", response_text)

    try:
        data = json.loads(response_text)
        return data.get("entities", []), data.get("relationships", [])
    except json.JSONDecodeError:
        print(f"[GraphBuilder] Warning: Could not parse Claude's JSON response for a chunk. Skipping.")
        return [], []


def build_graph_from_chunks(chunks: List[Dict]) -> nx.Graph:
    """
    Build a NetworkX knowledge graph by processing all document chunks with Claude.

    For each chunk:
      1. Claude extracts entities → added as graph nodes.
      2. Claude extracts relationships → added as graph edges.
    If the same entity name appears in multiple chunks, its node accumulates
    source references from all of them (multi-document support).

    Args:
        chunks: List of chunk dicts from chunker.chunk_document().
                Each dict must have a "text" key and a "chunk_index" key.

    Returns:
        A NetworkX Graph where:
            - Nodes carry: "type" (entity type), "sources" (list of chunk indices)
            - Edges carry: "relation" (relationship description string)
    """
    client = Groq(api_key=config.GROQ_API_KEY)
    graph = nx.Graph()

    print(f"[GraphBuilder] Extracting entities and relationships from {len(chunks)} chunks...")

    for i, chunk in enumerate(chunks):
        print(f"[GraphBuilder] Processing chunk {i + 1}/{len(chunks)}...")
        entities, relationships = extract_entities_and_relations(chunk["text"], client)

        # Add or update entity nodes
        for entity in entities:
            name = entity.get("name", "").strip()
            if not name:
                continue
            if graph.has_node(name):
                # Node already exists from an earlier chunk — just track the new source
                graph.nodes[name]["sources"].append(chunk["chunk_index"])
            else:
                graph.add_node(
                    name,
                    type=entity.get("type", "Unknown"),
                    sources=[chunk["chunk_index"]],
                )

        # Add relationship edges
        for rel in relationships:
            source = rel.get("source", "").strip()
            target = rel.get("target", "").strip()
            relation = rel.get("relation", "related_to")
            if source and target and graph.has_node(source) and graph.has_node(target):
                graph.add_edge(source, target, relation=relation)

    print(
        f"[GraphBuilder] Done. Graph has {graph.number_of_nodes()} nodes "
        f"and {graph.number_of_edges()} edges."
    )
    return graph
