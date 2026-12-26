"""
Long-term memory: four text profiles per user, held in a LangGraph `BaseStore`.

  user_profile      name, role, communication style, current projects
  company_profile   company, industry, vocabulary
  user_preferences  report format, depth, frameworks, citation style
  episodic_memory   dated notes from past sessions

Everything here is async: `AsyncPostgresStore` refuses synchronous calls from the event loop.
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from langgraph.store.base import BaseStore

from strategic_analyst.llm import get_llm
from strategic_analyst.prompts import (
    DEFAULT_COMPANY_PROFILE,
    DEFAULT_EPISODIC_MEMORY,
    DEFAULT_USER_PREFERENCES,
    DEFAULT_USER_PROFILE,
    MEMORY_UPDATE_SYSTEM_PROMPT,
)
from strategic_analyst.schemas import MemoryUpdate

logger = logging.getLogger(__name__)

Namespace = tuple[str, str, str]


def user_profile_ns(user_id: str) -> Namespace:
    return ("strategic_analyst", user_id, "user_profile")


def company_profile_ns(user_id: str) -> Namespace:
    return ("strategic_analyst", user_id, "company_profile")


def user_preferences_ns(user_id: str) -> Namespace:
    return ("strategic_analyst", user_id, "user_preferences")


def episodic_memory_ns(user_id: str) -> Namespace:
    return ("strategic_analyst", user_id, "episodic_memory")


_NAMESPACES: dict[str, tuple[Callable[[str], Namespace], str, str]] = {
    "user_profile": (user_profile_ns, "profile", DEFAULT_USER_PROFILE),
    "company_profile": (company_profile_ns, "profile", DEFAULT_COMPANY_PROFILE),
    "user_preferences": (user_preferences_ns, "preferences", DEFAULT_USER_PREFERENCES),
    "episodic_memory": (episodic_memory_ns, "episodes", DEFAULT_EPISODIC_MEMORY),
}

NAMESPACE_TYPES = tuple(_NAMESPACES)

# An update reads, asks a model, then writes. Serialise per namespace so two finishing at once
# cannot drop each other's changes.
_locks: defaultdict[Namespace, asyncio.Lock] = defaultdict(asyncio.Lock)


def locate(user_id: str, namespace_type: str) -> tuple[Namespace, str, str]:
    """(namespace, key, default text) for one of the four namespace types."""
    if namespace_type not in _NAMESPACES:
        raise ValueError(f"Unknown namespace_type '{namespace_type}'. Choose from: {list(_NAMESPACES)}")
    ns_fn, key, default = _NAMESPACES[namespace_type]
    return ns_fn(user_id), key, default


def _text(value: Any) -> str:
    # Values were bare strings before LangGraph required dicts.
    return str(value.get("content", "")) if isinstance(value, dict) else str(value)


async def get_memory(store: BaseStore, user_id: str, namespace_type: str) -> str:
    """Read one namespace, writing its default text on first access."""
    namespace, key, default = locate(user_id, namespace_type)
    item = await store.aget(namespace, key)
    if item is not None:
        return _text(item.value)
    await store.aput(namespace, key, {"content": default.strip()})
    return default.strip()


async def load_all_memory(store: BaseStore, user_id: str) -> dict[str, str]:
    texts = await asyncio.gather(*(get_memory(store, user_id, ns) for ns in _NAMESPACES))
    return dict(zip(_NAMESPACES, texts, strict=True))


async def write_memory(store: BaseStore, user_id: str, namespace_type: str, content: str) -> None:
    """Replace a namespace outright. For edits a person made; agents use `update_memory`."""
    namespace, key, _ = locate(user_id, namespace_type)
    await store.aput(namespace, key, {"content": content})


async def update_memory(
    store: BaseStore,
    user_id: str,
    namespace_type: str,
    new_information: str,
    update_reason: str,
) -> str:
    """Have the utility model fold new information into a namespace, keeping what is already there."""
    namespace, _, _ = locate(user_id, namespace_type)
    async with _locks[namespace]:
        current = await get_memory(store, user_id, namespace_type)
        llm = get_llm("utility", temperature=0.0).with_structured_output(MemoryUpdate)
        result: MemoryUpdate = await llm.ainvoke(
            [
                {
                    "role": "system",
                    "content": MEMORY_UPDATE_SYSTEM_PROMPT.format(
                        current_profile=current, namespace=namespace_type, update_reason=update_reason
                    ),
                },
                {"role": "user", "content": new_information},
            ]
        )
        updated = result.updated_content.strip()
        if not updated:  # an empty reply must never wipe a profile
            return current
        await write_memory(store, user_id, namespace_type, updated)
        return updated


async def remember(
    store: BaseStore, user_id: str, namespace_type: str, new_information: str, update_reason: str
) -> None:
    """`update_memory` for use inside a run: a failed memory write is logged, never fatal."""
    try:
        await update_memory(store, user_id, namespace_type, new_information, update_reason)
    except Exception:
        logger.exception("Memory update failed for namespace %s", namespace_type)
