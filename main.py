"""
Main Entry Point — Hybrid RAG Interactive CLI

Starts an interactive command-line session where you can ask questions
about the ingested documents.

How to run:
    1. Copy .env.example to .env and add your GROQ_API_KEY.
    2. Install dependencies:  pip install -r requirements.txt
    3. Run:                   python main.py

On startup the system automatically ingests the sample leave policy from
the data/ folder. Type any question and press Enter to get an answer.
Type 'quit' or 'exit' to stop.
"""

import os
import sys


def main():
    """
    Initialize the pipeline, ingest the sample document, and start the Q&A loop.

    The function validates that the API key is set before doing anything else,
    then ingests the sample leave policy document and enters an interactive loop.
    """
    import config

    # Early exit if the API key is missing — nothing will work without it
    if not config.GROQ_API_KEY:
        print("\n[Error] GROQ_API_KEY is not set.")
        print("Steps to fix:")
        print("  1. Copy .env.example  →  .env")
        print("  2. Open .env and replace 'your_groq_api_key_here' with your real key.")
        print("  3. Get a free key from: https://console.groq.com\n")
        sys.exit(1)

    from pipeline.rag_pipeline import HybridRAGPipeline

    print("\n" + "=" * 60)
    print("  Hybrid RAG System — Leave Policy Q&A")
    print("=" * 60)

    pipeline = HybridRAGPipeline()

    # Ingest the sample document that ships with the project
    sample_doc = os.path.join("data", "sample_leave_policy.txt")
    if os.path.exists(sample_doc):
        pipeline.ingest(sample_doc)
    else:
        print(f"\n[Warning] Sample document not found at '{sample_doc}'.")
        print("Add documents to the data/ folder and call pipeline.ingest() for each one.\n")

    print("\nSystem ready. Ask questions about the leave policy.")
    print("Examples:")
    print("  - How many days of annual leave do I get?")
    print("  - How does maternity leave interact with annual leave?")
    print("  - Can I combine paternity leave with annual leave?")
    print("\nType 'quit' or 'exit' to stop.\n")
    print("-" * 60)

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\nGoodbye!")
            break

        if not question:
            continue

        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        answer = pipeline.query(question)
        print(f"\nAssistant: {answer}")
        print("-" * 60)


if __name__ == "__main__":
    main()
