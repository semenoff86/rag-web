from __future__ import annotations

import io
from typing import List, Tuple

from pypdf import PdfReader


def read_upload_file(filename: str, raw_bytes: bytes) -> Tuple[str, str]:
    """
    Returns: (text, normalized_source_name)
    """
    name = filename or "document"
    lower = name.lower()
    if lower.endswith(".txt") or lower.endswith(".md"):
        try:
            return raw_bytes.decode("utf-8"), name
        except UnicodeDecodeError:
            return raw_bytes.decode("cp1251", errors="ignore"), name

    if lower.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        parts: List[str] = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts), name

    raise ValueError("Unsupported file type. Use PDF, TXT, or MD.")


def chunk_text(text: str, *, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Чанкинг по символам. Это сохраняет стабильность вашей существующей логики
    (деление по размеру и overlap).
    """
    text = text or ""
    size = max(1, int(chunk_size))
    overlap = max(0, int(chunk_overlap))
    overlap = min(overlap, size - 1) if size > 1 else 0

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = end - overlap
    return chunks

