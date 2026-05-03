"""
Topic Guard Module

The first checkpoint in the query pipeline. Before any retrieval happens,
this module asks the LLM whether the user's query is related to the domain
this system is built for (HR policies and employee leave).

If the query is off-topic (e.g. coding questions, general knowledge, math),
it is rejected here with a polite message and never reaches the router or
retrieval steps. This prevents the LLM from answering from its own training
knowledge instead of the ingested documents.

Flow:
    User Query → [Topic Guard] → allowed? → Router → Retrieval → Answer
                                          → blocked? → Rejection message
"""

import json
import re
from typing import Dict

from groq import Groq

import config


GUARD_PROMPT = """You are a domain gatekeeper for an HR Leave Policy assistant.

Your job is to decide whether a user's query is relevant to this system's domain.

ALLOWED topics:
- Employee leave types (annual leave, sick leave, maternity, paternity, hospitalization, unpaid leave)
- Leave entitlements, balances, accrual, carry forward, encashment
- Leave approval processes, HR policies, notice periods
- How different leave types interact or relate to each other
- Employee rights and benefits related to leave

NOT ALLOWED topics:
- Programming, coding, software, technology
- General knowledge, science, history, math
- Cooking, sports, entertainment, or any non-HR topic
- Anything unrelated to HR policies or employee leave

Given the user query below, respond with ONLY a JSON object (no extra text):
{{"allowed": true | false, "reason": "one sentence explanation"}}

User query: {query}"""


def check_topic(query: str) -> Dict[str, object]:
    """
    Check whether a user query is within the allowed HR/leave policy domain.

    Calls the Groq LLM with a strict domain-classification prompt. The model
    returns a JSON object indicating whether the query is allowed and why.

    Args:
        query: The user's natural language question.

    Returns:
        A dict with:
            - "allowed":  bool — True if the query is on-topic, False if not.
            - "reason":   str  — One-sentence explanation of the decision.
        Falls back to allowed=True if the LLM response cannot be parsed,
        so a guard parsing failure never silently blocks legitimate queries.
    """
    client = Groq(api_key=config.GROQ_API_KEY)
    prompt = GUARD_PROMPT.format(query=query)

    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        max_tokens=128,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = response.choices[0].message.content.strip()

    # Strip markdown code fences if the model added them
    response_text = re.sub(r"^```(?:json)?\n?", "", response_text)
    response_text = re.sub(r"\n?```$", "", response_text)

    try:
        result = json.loads(response_text)
        return {
            "allowed": bool(result.get("allowed", True)),
            "reason": result.get("reason", ""),
        }
    except json.JSONDecodeError:
        # If we can't parse the guard response, allow the query through
        # so a guard failure never silently blocks a legitimate question
        return {"allowed": True, "reason": "Guard parse failed — query allowed through."}


# Message shown to the user when their query is off-topic
REJECTION_MESSAGE = (
    "I can only answer questions about employee leave policies and HR entitlements. "
    "Please ask something related to annual leave, sick leave, maternity/paternity leave, "
    "or other workplace leave topics."
)
