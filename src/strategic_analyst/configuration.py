from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig

DEFAULT_USER_ID = "default_user"


@dataclass(kw_only=True)
class AgentConfiguration:
    """Runtime configuration injected through `RunnableConfig["configurable"]`."""

    user_id: str = ""
    session_id: str = ""
    workspace_id: str = ""
    rag_top_k: int = 10
    max_supervisor_retries: int = 2
    max_section_rewrites: int = 1

    @classmethod
    def from_runnable_config(cls, config: RunnableConfig | None = None) -> AgentConfiguration:
        configurable = (config or {}).get("configurable", {})
        return cls(
            **{k: v for k, v in configurable.items() if k in cls.__dataclass_fields__ and v is not None}
        )


def resolve_user_id(state: Mapping, config: RunnableConfig | None) -> str:
    """
    Whose memory a node reads and writes.

    Every node must use this, so that a caller who only passes `user_id` in the graph input does
    not have their memory loaded from one namespace and saved to another.
    """
    return AgentConfiguration.from_runnable_config(config).user_id or state.get("user_id") or DEFAULT_USER_ID
