"""
Document Chunker Module

Responsible for loading raw documents from disk and splitting them into
smaller, overlapping text chunks. These chunks are the unit of data that
gets embedded and stored in the vector database.

Supported file types: .txt, .md, .pdf (PDF requires PyPDF2)
"""

import os
from typing import List, Dict


def load_document(file_path: str) -> str:
    """
    Read a document from disk and return its full text content.

    Supports plain text (.txt), Markdown (.md), and PDF (.pdf) files.
    PDF support requires PyPDF2 to be installed.

    Args:
        file_path: Absolute or relative path to the document file.

    Returns:
        The full text content of the document as a single string.

    Raises:
        FileNotFoundError: If no file exists at the given path.
        ValueError: If the file extension is not supported.
        ImportError: If a PDF is given but PyPDF2 is not installed.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Document not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()

    if ext in (".txt", ".md"):
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    if ext == ".pdf":
        try:
            import PyPDF2
            text_parts = []
            with open(file_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(page_text)
            return "\n".join(text_parts)
        except ImportError:
            raise ImportError(
                "PyPDF2 is required to read PDF files. Install it with: pip install PyPDF2"
            )

    raise ValueError(
        f"Unsupported file type: '{ext}'. Supported formats: .txt, .md, .pdf"
    )


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split a long text string into overlapping fixed-size character chunks.

    Overlap ensures that sentences or ideas spanning a chunk boundary appear
    in both adjacent chunks, so no context is completely lost at the seam.

    Example (chunk_size=10, overlap=3):
        "abcdefghijklmno" → ["abcdefghij", "hijklmnop", "nop..."]

    Args:
        text: The full document text to split.
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of characters from the end of one chunk that are
                 repeated at the start of the next chunk.

    Returns:
        A list of text chunk strings.
    """
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(text[start:end])
        # Step forward by (chunk_size - overlap) so the next chunk
        # begins 'overlap' characters before the current chunk ended
        start += chunk_size - overlap

    return chunks


def chunk_document(file_path: str, chunk_size: int = 500, overlap: int = 50) -> List[Dict]:
    """
    Load a document and return its chunks with associated metadata.

    This is the primary entry point for the ingestion pipeline.
    Each chunk dict contains the text and enough metadata to trace it
    back to its source file and position within that file.

    Args:
        file_path: Path to the document file (.txt, .md, or .pdf).
        chunk_size: Characters per chunk (default 500).
        overlap: Overlap characters between consecutive chunks (default 50).

    Returns:
        A list of dicts, each containing:
            - "text":        The chunk text content.
            - "source":      The original file path (for provenance tracking).
            - "chunk_index": Zero-based position of this chunk in the document.
    """
    raw_text = load_document(file_path)
    raw_chunks = chunk_text(raw_text, chunk_size, overlap)

    return [
        {
            "text": chunk,
            "source": file_path,
            "chunk_index": idx,
        }
        for idx, chunk in enumerate(raw_chunks)
    ]
