"""
Graph Store Module (NetworkX)

Provides entity-based retrieval from the knowledge graph.

Given a user query, this module:
  1. Extracts the key entities mentioned in the query using Claude.
  2. Fuzzy-matches those entities to nodes in the graph.
  3. Expands outwards by N hops to collect neighbouring nodes.
  4. Returns all edges in that subgraph as structured relationship context.

This is effective for relational queries such as:
    "How does maternity leave interact with annual leave?"
    "What is the connection between sick leave and hospitalization leave?"
"""

import json
import re
from typing import List, Dict, Set

import networkx as nx
from groq import Groq

import config


ENTITY_EXTRACTION_PROMPT = """You are a precise entity extractor.

Given a user query, extract the main entities or concepts being asked about.
Return ONLY a JSON array of entity name strings. No extra text, no markdown.

Example:
Query: "How does maternity leave affect the annual leave balance?"
Response: ["maternity leave", "annual leave"]

Query: {query}
Response:"""


def extract_query_entities(query: str, client: Groq) -> List[str]:
    """
    Use the Groq LLM to identify the key entities/concepts in a user query.

    We need to know which graph nodes to start from. The model reads the query
    and returns the main subject entities so we can look them up in the graph.

    Args:
        query: The user's natural language question.
        client: An initialized Groq client instance.

    Returns:
        A list of entity name strings extracted from the query.
        Returns [] if extraction fails or the response cannot be parsed.
    """
    prompt = ENTITY_EXTRACTION_PROMPT.format(query=query)

    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = response.choices[0].message.content.strip()
    response_text = re.sub(r"^```(?:json)?\n?", "", response_text)
    response_text = re.sub(r"\n?```$", "", response_text)

    try:
        entities = json.loads(response_text)
        return [e.strip() for e in entities if isinstance(e, str)]
    except json.JSONDecodeError:
        print("[GraphStore] Warning: Could not parse entity list from Claude. Returning empty.")
        return []


def find_node_fuzzy(graph: nx.Graph, entity: str) -> List[str]:
    """
    Find graph nodes whose names loosely match an entity string.

    Entity names from the query often don't exactly match node names in the
    graph (e.g. "maternity leave" vs "Maternity Leave Entitlement").
    This function checks for case-insensitive substring inclusion in either
    direction to find plausible matches.

    Args:
        graph: The knowledge graph to search.
        entity: Entity name string to look up.

    Returns:
        List of graph node names that match (may be empty).
    """
    entity_lower = entity.lower()
    matches = []
    for node in graph.nodes():
        node_lower = node.lower()
        if entity_lower in node_lower or node_lower in entity_lower:
            matches.append(node)
    return matches


def get_subgraph_context(graph: nx.Graph, query: str, hops: int = 2) -> List[Dict]:
    """
    Retrieve relationship context from the graph for the entities in a query.

    Steps:
      1. Extract entities from the query using Claude.
      2. Find matching nodes in the graph via fuzzy matching.
      3. Use nx.ego_graph to expand 'hops' edges outward from each match.
      4. Collect all edges in the combined subgraph as context dicts.

    Args:
        graph: The knowledge graph built during ingestion.
        query: The user's natural language question.
        hops: How many edges to expand outward from each matched entity node.
              hops=1 → immediate neighbours only.
              hops=2 → neighbours and their neighbours (default).

    Returns:
        A list of dicts, each representing one relationship edge:
            - "source":   Source entity node name.
            - "target":   Target entity node name.
            - "relation": Relationship description string.
            - "context":  Human-readable sentence combining the three fields.
        Returns [] if no matching entities are found in the graph.
    """
    if graph.number_of_nodes() == 0:
        return []

    client = Groq(api_key=config.GROQ_API_KEY)
    query_entities = extract_query_entities(query, client)

    if not query_entities:
        return []

    # Collect all nodes reachable within 'hops' from any matched entity
    relevant_nodes: Set[str] = set()
    for entity in query_entities:
        matched_nodes = find_node_fuzzy(graph, entity)
        for node in matched_nodes:
            ego = nx.ego_graph(graph, node, radius=hops)
            relevant_nodes.update(ego.nodes())

    if not relevant_nodes:
        return []

    # Build and return the edge list for the relevant subgraph
    subgraph = graph.subgraph(relevant_nodes)
    results = []
    for source, target, data in subgraph.edges(data=True):
        relation = data.get("relation", "related to")
        results.append({
            "source": source,
            "target": target,
            "relation": relation,
            "context": f"{source} {relation} {target}.",
        })

    return results
