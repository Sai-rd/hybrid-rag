# Hybrid RAG — Leave Policy Q&A

A Retrieval-Augmented Generation (RAG) system that combines **vector search** and a **knowledge graph** to answer questions about HR leave policies. A query router automatically decides which retrieval path to use based on the nature of the question.

---

## How It Works

```
User Query
    │
    ▼
┌─────────────┐
│ Topic Guard │  Rejects off-topic questions (e.g. coding, general knowledge)
└──────┬──────┘
       │
    ┌──▼──────────┐
    │ Query Router│  Classifies query → vector / graph / hybrid
    └──┬──────────┘
       │
  ┌────┴────┐
  ▼         ▼
Vector    Knowledge
Search    Graph
(ChromaDB)(NetworkX)
  │         │
  └────┬────┘
       ▼
   Groq LLM → Final Answer
```

### Two Retrieval Paths

| Path | When used | Example query |
|---|---|---|
| **Vector Search** | Simple, single-topic factual questions | "How many days of sick leave do I get?" |
| **Knowledge Graph** | Relational questions about connections between concepts | "How does maternity leave interact with annual leave?" |
| **Hybrid** | Complex questions needing both | "What happens to all my leave when I resign?" |

---

## Tech Stack

| Component | Tool |
|---|---|
| LLM (routing, extraction, answering) | [Groq](https://console.groq.com) — `llama-3.3-70b-versatile` |
| Vector store | [ChromaDB](https://www.trychroma.com/) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` — runs locally, no API key |
| Knowledge graph | [NetworkX](https://networkx.org/) |
| Environment | Python 3.10+ |

---

## Project Structure

```
hybrid-rag/
├── data/
│   └── sample_leave_policy.txt   # Sample HR leave policy document
├── ingestion/
│   ├── chunker.py                # Loads and splits documents into chunks
│   ├── embedder.py               # Embeds chunks locally via sentence-transformers
│   └── graph_builder.py          # Extracts entities + relationships → NetworkX graph
├── retrieval/
│   ├── vector_store.py           # ChromaDB: store and query embedded chunks
│   ├── graph_store.py            # NetworkX: query knowledge graph by entity
│   ├── router.py                 # Classifies query → vector / graph / hybrid
│   └── topic_guard.py            # Rejects off-topic queries before retrieval
├── pipeline/
│   └── rag_pipeline.py           # Orchestrates ingestion and querying end-to-end
├── config.py                     # Loads all settings from .env
├── main.py                       # Interactive CLI entry point
├── .env.example                  # Environment variable template
└── requirements.txt
```

---

## Setup

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd hybrid-rag
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
```bash
cp .env.example .env
```

Open `.env` and add your Groq API key:
```
GROQ_API_KEY=your_key_here
```

Get a free key at [console.groq.com](https://console.groq.com).

### 5. Run
```bash
python main.py
```

On first run the system will:
1. Download the embedding model (~90MB, one time only)
2. Ingest the sample leave policy document
3. Build the knowledge graph
4. Start the interactive Q&A loop

---

## Example Queries

```
# Simple factual — uses vector search
How many days of annual leave do I get?
What is the sick leave entitlement?
How many days of paternity leave am I entitled to?

# Relational — uses knowledge graph
How does maternity leave interact with annual leave?
What is the relationship between sick leave and hospitalization leave?
Can I combine paternity leave with annual leave?

# Complex — uses both
What happens to all my leave entitlements when I resign?
Explain all leave types and how they connect to each other.

# Blocked by topic guard
Give me Python code to add two numbers   ← rejected
What is the capital of France?           ← rejected
```

---

## Using Your Own Documents

Place your document in the `data/` folder and update the path in `main.py`:

```python
sample_doc = os.path.join("data", "your_document.txt")
```

Supported formats: `.txt`, `.md`, `.pdf` (PDF requires `PyPDF2`)

To ingest multiple documents:
```python
pipeline.ingest("data/leave_policy.txt")
pipeline.ingest("data/benefits_policy.txt")
pipeline.ingest("data/payroll_policy.txt")
```

---

## Configuration

All settings are controlled via the `.env` file:

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | Your Groq API key (required) |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model for LLM calls |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local embedding model |
| `CHUNK_SIZE` | `500` | Characters per document chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between consecutive chunks |
| `TOP_K` | `5` | Number of chunks retrieved per query |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Where ChromaDB saves data |

---

