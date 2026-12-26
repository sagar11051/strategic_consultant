"""
One place that decides which model does which job.

OVH retires hosted models: `Mistral-Nemo-Instruct-2407`, which this project was first built on,
now returns 404. Run `strategic-consultant doctor` to compare the names below with what the
endpoint serves today.
"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from openai import LengthFinishReasonError
from pydantic import BaseModel, ValidationError

from strategic_analyst.settings import get_settings

Role = Literal["primary", "utility", "writer"]

MODELS: dict[Role, str] = {
    "primary": "gpt-oss-120b",  # planning, research, review, synthesis
    "utility": "gpt-oss-120b",  # memory edits, extraction, metadata, email
    "writer": "gpt-oss-120b",  # report sections
}

EMBEDDING_MODEL = "bge-m3"


class ModelNotConnected(RuntimeError):
    """No model key is set. The message is fit to show to the person using the dashboard."""


# A structured reply that broke off or was not valid JSON.
BAD_REPLY = (LengthFinishReasonError, ValidationError)


_PLAIN = str.maketrans({"\u00a0": " ", "\u202f": " ", "\u2009": " ", "\u2011": "-"})


def plain_text(value: Any) -> Any:
    """gpt-oss is fond of non-breaking spaces and hyphens. Plain ones can be matched, searched, and printed."""
    if isinstance(value, str):
        return value.translate(_PLAIN)
    if isinstance(value, list):
        return [plain_text(v) for v in value]
    if isinstance(value, dict):
        return {k: plain_text(v) for k, v in value.items()}
    if isinstance(value, BaseModel):
        return value.model_copy(
            update={name: plain_text(getattr(value, name)) for name in type(value).model_fields}
        )
    return value


class OVHChat(ChatOpenAI):
    """ChatOpenAI that asks again when a structured answer breaks off, and returns plain characters."""

    def with_structured_output(self, schema: Any = None, **kwargs: Any) -> Runnable:
        structured = super().with_structured_output(schema, **kwargs)
        # A reply that ran on without end does so again with the same settings, so the last try differs.
        other = self.model_copy(update={"temperature": 0.7, "frequency_penalty": 0.4})
        last_try = ChatOpenAI.with_structured_output(other, schema, **kwargs)
        return (
            structured.with_retry(retry_if_exception_type=BAD_REPLY, stop_after_attempt=2).with_fallbacks(
                [last_try], exceptions_to_handle=BAD_REPLY
            )
            | plain_text
        )

    def _create_chat_result(self, *args: Any, **kwargs: Any) -> ChatResult:
        result = super()._create_chat_result(*args, **kwargs)
        for generation in result.generations:
            message = generation.message
            message.content = plain_text(message.content)
            message.tool_calls = plain_text(message.tool_calls)
        return result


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
