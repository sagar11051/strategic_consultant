"""Keyword search over the invented demo documents."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from strategic_analyst.demo.content import DOCUMENTS


def documents() -> list[dict[str, Any]]:
    now = datetime.now(UTC)
    return [{**d, "updated_at": now - timedelta(days=d["days"])} for d in DOCUMENTS]


def find(query: str, limit: int) -> list[dict[str, Any]]:
    words = {w.strip("?.,'").lower() for w in query.split()}
    scored = [(len(words & set(d["keywords"].split())), d) for d in documents()]
    return [d for score, d in sorted(scored, key=lambda x: -x[0]) if score][:limit]


def search_documents(query: str, limit: int) -> str:
    if hits := find(query, limit):
        return "\n\n---\n\n".join(f"{d['title']} (p.{d['page']})\n{d['content']}" for d in hits)
    return "No relevant documents found in the knowledge base."
