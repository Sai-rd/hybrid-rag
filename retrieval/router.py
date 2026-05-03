"""
Query Router Module

Decides which retrieval path to use for a given user query by asking the
Groq LLM to classify it. This keeps routing logic flexible and natural-language-aware
rather than relying on brittle keyword matching.

Three possible routes:
    "vector"  — Simple, single-topic factual questions.
                Best answered by finding the most similar document chunks.
                Example: "How many days of annual leave do I get?"

    "graph"   — Relational questions about connections between multiple concepts.
                Best answered by traversing entity relationships in the graph.
                Example: "How does maternity leave interact with annual leave?"

    "hybrid"  — Complex questions that need both factual detail and relational context.
                Example: "Explain all leave types and how they are connected."
"""

import json
import re
from typing import Dict

from groq import Groq

import config


ROUTER_PROMPT = """You are a query router for a Hybrid RAG (Retrieval-Augmented Generation) system.

The system has two retrieval methods:

1. VECTOR SEARCH — Best for simple, single-topic, factual questions.
   Examples:
     - "How many days of annual leave do I get?"
     - "What is the sick leave entitlement?"
     - "Define maternity leave."

2. GRAPH SEARCH — Best for questions about relationships, interactions, or
   connections between multiple concepts (but NOT arithmetic/totals).
   Examples:
     - "How does maternity leave interact with annual leave?"
     - "What is the relationship between sick leave and hospitalization leave?"
     - "Can paternity leave be combined with annual leave?"

3. HYBRID — Best for broad or complex questions that need both factual detail
   AND relational context. Also use for arithmetic queries that involve
   adding, summing, or totalling multiple leave types.
   Examples:
     - "Explain all leave types and how they are connected."
     - "What happens to all my leave entitlements when I resign?"
     - "Add sick leave and annual leave" or "What is the total of sick and annual leave?"
     - "How many days in total do I get for sick leave and annual leave combined?"

Given the user query below, decide which retrieval method to use.
Return ONLY a JSON object with no extra text:
{{"route": "vector" | "graph" | "hybrid", "reasoning": "one sentence explanation"}}

User query: {query}"""


def route_query(query: str) -> Dict[str, str]:
    """
    Classify a user query and return the retrieval route to use.

    Sends the query to the Groq LLM with a prompt that describes all three
    retrieval paths. The model returns a JSON object with the chosen route
    and a brief reasoning sentence.

    Args:
        query: The user's natural language question.

    Returns:
        A dict with two keys:
            - "route":     One of "vector", "graph", or "hybrid".
            - "reasoning": The model's one-sentence explanation for the choice.
        Falls back to {"route": "vector", ...} if the API call or JSON
        parsing fails.
    """
    client = Groq(api_key=config.GROQ_API_KEY)
    prompt = ROUTER_PROMPT.format(query=query)

    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        max_tokens=256,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = response.choices[0].message.content.strip()

    # Strip markdown code fences if Claude added them
    response_text = re.sub(r"^```(?:json)?\n?", "", response_text)
    response_text = re.sub(r"\n?```$", "", response_text)

    try:
        result = json.loads(response_text)
        route = result.get("route", "vector")
        # Validate the route value — default to vector if unexpected
        if route not in ("vector", "graph", "hybrid"):
            route = "vector"
        return {
            "route": route,
            "reasoning": result.get("reasoning", ""),
        }
    except json.JSONDecodeError:
        return {
            "route": "vector",
            "reasoning": "Fallback to vector search — could not parse routing response.",
        }
