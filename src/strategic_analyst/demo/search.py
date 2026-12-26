"""Keyword search over the invented demo documents."""

from __future__ import annotations

from strategic_analyst.demo.content import DOCUMENTS


def search_documents(query: str, limit: int) -> str:
    words = {w.strip("?.,'").lower() for w in query.split()}
    scored = [(len(words & set(d["keywords"].split())), d) for d in DOCUMENTS]
    hits = [d for score, d in sorted(scored, key=lambda x: -x[0]) if score][:limit]
    if not hits:
        return "No relevant documents found in the knowledge base."
    return "\n\n---\n\n".join(f"{d['title']} (p.{d['page']})\n{d['content']}" for d in hits)
