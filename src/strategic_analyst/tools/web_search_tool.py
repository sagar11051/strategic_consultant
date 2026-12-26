"""Public web tools, through Tavily. Pages are fetched by Tavily, never from this server."""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field
from tavily import AsyncTavilyClient

from strategic_analyst.settings import get_settings

NOT_CONNECTED = "Web search is not connected in this workspace."
_PAGE_CHARS = 12_000


class WebSearchInput(BaseModel):
    query: str = Field(description="The web search query")
    max_results: int = Field(default=5, description="Number of results to return (1-10)")
    search_depth: Literal["basic", "advanced"] = Field(default="advanced")


@tool(args_schema=WebSearchInput)
async def web_search_tool(
    query: str, max_results: int = 5, search_depth: Literal["basic", "advanced"] = "advanced"
) -> str:
    """
    Search the public web for market data, competitors, regulation, and news.

    Queries leave the company, so never put confidential client detail in one. Returns numbered
    results with title, URL, and an excerpt. Follow up with web_read_tool on the pages that matter,
    and cite URLs.
    """
    settings = get_settings()
    if settings.demo or not settings.tavily_api_key:
        return NOT_CONNECTED
    response = await AsyncTavilyClient(api_key=settings.tavily_api_key).search(
        query=query, max_results=max(1, min(max_results, 10)), search_depth=search_depth, include_answer=True
    )
    parts = [f"**Quick answer:** {response['answer']}\n"] if response.get("answer") else []
    parts += [
        f"[{i}] **{r.get('title', 'Untitled')}**\nURL: {r.get('url', '')}\n{r.get('content', '')}\n"
        for i, r in enumerate(response.get("results", []), 1)
    ]
    return "\n---\n".join(parts) if parts else "No web results found."


class WebReadInput(BaseModel):
    urls: list[str] = Field(description="1-3 page URLs to read in full", min_length=1, max_length=3)


@tool(args_schema=WebReadInput)
async def web_read_tool(urls: list[str]) -> str:
    """Read up to three public web pages in full. Use it on search results worth more than an excerpt."""
    settings = get_settings()
    if settings.demo or not settings.tavily_api_key:
        return NOT_CONNECTED
    response = await AsyncTavilyClient(api_key=settings.tavily_api_key).extract(urls=urls)
    parts = [
        f"URL: {r.get('url', '')}\n{(r.get('raw_content') or '')[:_PAGE_CHARS]}"
        for r in response.get("results", [])
    ]
    parts += [f"URL: {r.get('url', '')}\nCould not be read." for r in response.get("failed_results", [])]
    return "\n\n---\n\n".join(parts) if parts else "None of these pages could be read."
