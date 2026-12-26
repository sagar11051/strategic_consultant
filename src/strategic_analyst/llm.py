"""
One place that decides which model does which job.

OVH retires hosted models: `Mistral-Nemo-Instruct-2407`, which this project was first built on,
now returns 404. Run `strategic-consultant doctor` to compare the names below with what the
endpoint serves today.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.runnables import Runnable, RunnableLambda
from langchain_openai import ChatOpenAI
from openai import LengthFinishReasonError
from pydantic import ValidationError

from strategic_analyst.prompts import ONE_LINE_JSON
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


# A structured reply that broke off or was not valid JSON.
BAD_REPLY = (LengthFinishReasonError, ValidationError)


class OVHChat(ChatOpenAI):
    """
    ChatOpenAI, made dependable for structured answers.

    The utility model indents its JSON and sometimes never stops adding spaces, until the request times
    out. Asking it for one line prevents that. Now and then either model breaks off or adds stray tokens,
    so a bad reply is asked for again.
    """

    def with_structured_output(self, schema: Any = None, **kwargs: Any) -> Runnable:
        structured = super().with_structured_output(schema, **kwargs)
        if self.model_name == MODELS["utility"]:
            structured = RunnableLambda(_on_one_line) | structured
        return structured.with_retry(retry_if_exception_type=BAD_REPLY, stop_after_attempt=3)


def _on_one_line(messages: list[dict]) -> list[dict]:
    system, *rest = messages
    return [{**system, "content": system["content"] + ONE_LINE_JSON}, *rest]


def get_llm(role: Role = "primary", temperature: float = 0.1) -> Any:
    """Chat model for a role. Demo mode returns the offline scripted model instead."""
    settings = get_settings()
    if settings.demo:
        from strategic_analyst.demo.model import DemoChatModel

        return DemoChatModel(role=role)

    if not settings.ovh_key:
        raise ModelNotConnected("OVH_KEY is not set. Add it to .env, or start the demo workspace instead.")

    return OVHChat(
        model=MODELS[role],
        api_key=settings.ovh_key,
        base_url=settings.ovh_base_url,
        temperature=temperature,
        max_tokens=6000,
        timeout=90,
        max_retries=2,
    )
