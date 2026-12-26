"""
One place that decides which model does which job.

OVH retires hosted models: `Mistral-Nemo-Instruct-2407`, which this project was first built on,
now returns 404. Run `strategic-consultant doctor` to compare the names below with what the
endpoint serves today.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_openai import ChatOpenAI

from strategic_analyst.settings import get_settings

Role = Literal["primary", "utility", "writer"]

MODELS: dict[Role, str] = {
    "primary": "gpt-oss-120b",  # planning, research, review, synthesis
    "utility": "Mistral-Small-3.2-24B-Instruct-2506",  # memory edits, extraction, metadata, email
    "writer": "gpt-oss-20b",  # report sections
}

EMBEDDING_MODEL = "bge-m3"


class ModelNotConnected(RuntimeError):
    """No model key is set. The message is fit to show to the person using the dashboard."""


def get_llm(role: Role = "primary", temperature: float = 0.1) -> Any:
    """Chat model for a role. Demo mode returns the offline scripted model instead."""
    settings = get_settings()
    if settings.demo:
        from strategic_analyst.demo.model import DemoChatModel

        return DemoChatModel(role=role)

    if not settings.ovh_key:
        raise ModelNotConnected("OVH_KEY is not set. Add it to .env, or start the demo workspace instead.")

    return ChatOpenAI(
        model=MODELS[role],
        api_key=settings.ovh_key,
        base_url=settings.ovh_base_url,
        temperature=temperature,
        timeout=120,
        max_retries=3,
    )
