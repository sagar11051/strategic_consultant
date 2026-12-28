"""
Search over the company's documents and past approved reports (Supabase + pgvector).

  hybrid_search        vector + full-text, fused with RRF. The default.
  semantic_search      vector similarity only, for broad conceptual queries.
  past_reports_search  reports this user has already approved.

Query embeddings use BGE-M3 (1024 dims) on OVH, the same model the stored chunks were built with.
"""

from __future__ import annotations

import asyncio
from functools import lru_cache

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from supabase import Client, create_client

from strategic_analyst.configuration import resolve_user_id
from strategic_analyst.settings import get_settings

NOT_CONNECTED = "Company documents are not connected in this workspace."


async def embed(text: str) -> list[float]:
    """1024-dim BGE-M3 vector for a piece of text."""
    settings = get_settings()
    if not settings.ovh_key:
        raise RuntimeError("OVH_KEY is not set, so text cannot be embedded.")
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.post(
            settings.ovh_embedding_url,
            headers={"Authorization": f"Bearer {settings.ovh_key}"},
            json={"inputs": text},
        )
        response.raise_for_status()
        result = response.json()
    # The endpoint returns a bare vector for one string, or a batch of one.
    return result[0] if result and isinstance(result[0], list) else result


@lru_cache(maxsize=1)
def get_supabase() -> Client:
    settings = get_settings()
    return create_client(settings.supabase_url, settings.supabase_service_key)


async def _call_rpc(name: str, params: dict) -> list[dict]:
    response = await asyncio.to_thread(lambda: get_supabase().rpc(name, params).execute())
    return response.data or []


def _format_results(rows: list[dict], score_label: str) -> str:
    if not rows:
        return "No relevant documents found in the knowledge base."
    parts = []
    for i, row in enumerate(rows, 1):
        heading = f" — {row['heading']}" if row.get("heading") else ""
        page = f" (p.{row['page_number']})" if row.get("page_number") else ""
        parts.append(
            f"[{i}] {row['document_title']}{heading}{page} | {score_label}: {row.get('score', 0.0):.4f}\n"
            f"{row['content']}"
        )
    return "\n\n---\n\n".join(parts)


class SearchInput(BaseModel):
    query_text: str = Field(description="Natural language question or search terms")
    limit: int = Field(default=10, description="Number of results to return (1-20)")


@tool(args_schema=SearchInput)
async def semantic_search(query_text: str, limit: int = 10) -> str:
    """
    Search company documents by meaning (vector similarity).

    Best for broad conceptual questions and paraphrased queries where the exact words may not
    appear in the source. Prefer hybrid_search for names, figures, and specific terms.
    """
    if get_settings().demo:
        from strategic_analyst.demo.search import search_documents

        return search_documents(query_text, limit)
    if not get_settings().has_documents:
        return NOT_CONNECTED
    rows = await _call_rpc(
        "semantic_search",
        {"query_embedding": await embed(query_text), "match_count": max(1, min(limit, 20))},
    )
    return _format_results(rows, "Similarity")


@tool(args_schema=SearchInput)
async def hybrid_search(query_text: str, limit: int = 10) -> str:
    """
    Search company documents by meaning and by keyword, fused into one ranking.

    DEFAULT SEARCH. Use it for company and product names, figures, dates, metrics, and industry
    terms. Call it several times with different phrasings, or split a complex question into
    focused sub-queries. Cite document titles and page numbers.
    """
    if get_settings().demo:
        from strategic_analyst.demo.search import search_documents

        return search_documents(query_text, limit)
    if not get_settings().has_documents:
        return NOT_CONNECTED
    return _format_results(await hybrid_rows(query_text, limit), "RRF score")


async def hybrid_rows(query_text: str, limit: int) -> list[dict]:
    """Matching passages: content, heading, page_number, document_title, source_path, score."""
    return await _call_rpc(
        "hybrid_search",
        {
            "query_embedding": await embed(query_text),
            "query_text": query_text,
            "match_count": max(1, min(limit, 20)),
        },
    )


@tool
async def past_reports_search(query_text: str, config: RunnableConfig) -> str:
    """
    Search reports this user has already approved.

    Use it before researching from scratch: earlier work may already answer part of the question.
    """
    if get_settings().demo:
        return "No earlier approved report covers this question."
    if not get_settings().has_documents:
        return NOT_CONNECTED
    rows = await _call_rpc(
        "match_report_chunks",
        {
            "query_embedding": await embed(query_text),
            "target_user_id": resolve_user_id({}, config),
            "match_count": 5,
        },
    )
    if not rows:
        return "No earlier approved report covers this question."
    return "\n\n---\n\n".join(
        f"[{i}] Past report {row['report_id']} | Similarity: {row['similarity']:.4f}\n{row['content']}"
        for i, row in enumerate(rows, 1)
    )
