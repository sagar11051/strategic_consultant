"""Environment settings, read once. Secrets only: model, table and function names live in source."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from dotenv import load_dotenv

OVH_BASE_URL = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1"
OVH_EMBEDDING_URL = "https://bge-m3.endpoints.kepler.ai.cloud.ovh.net/api/text2vec"


def _flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True, kw_only=True)
class Settings:
    demo: bool = False
    public_url: str = ""

    ovh_key: str = ""
    ovh_base_url: str = OVH_BASE_URL
    ovh_embedding_url: str = OVH_EMBEDDING_URL

    supabase_url: str = ""
    supabase_service_key: str = ""
    supabase_db_url: str = ""
    workspace_db_url: str = ""

    tavily_api_key: str = ""

    hubspot_token: str = ""
    order_webhook_url: str = ""
    order_webhook_secret: str = ""

    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""

    mcp_config: str = "mcp_servers.json"

    @classmethod
    def from_env(cls) -> Settings:
        env = os.getenv
        return cls(
            demo=_flag("DEMO_MODE"),
            public_url=env("PUBLIC_URL", "").rstrip("/"),
            ovh_key=env("OVH_KEY") or env("OVH_AI_ENDPOINTS_ACCESS_TOKEN") or "",
            ovh_base_url=env("OVH_API_BASE_URL") or OVH_BASE_URL,
            ovh_embedding_url=env("OVH_EMBEDDING_ENDPOINT_URL") or OVH_EMBEDDING_URL,
            supabase_url=env("SUPABASE_URL", ""),
            supabase_service_key=env("SUPABASE_SERVICE_KEY", ""),
            supabase_db_url=env("SUPABASE_DB_URL", ""),
            workspace_db_url=env("WORKSPACE_DB_URL", ""),
            tavily_api_key=env("TAVILY_API_KEY", ""),
            hubspot_token=env("HUBSPOT_ACCESS_TOKEN", ""),
            order_webhook_url=env("ORDER_WEBHOOK_URL", ""),
            order_webhook_secret=env("ORDER_WEBHOOK_SECRET", ""),
            smtp_host=env("SMTP_HOST", ""),
            smtp_port=int(env("SMTP_PORT") or 587),
            smtp_user=env("SMTP_USER", ""),
            smtp_password=env("SMTP_PASSWORD", ""),
            smtp_from=env("SMTP_FROM", ""),
            mcp_config=env("MCP_SERVERS_CONFIG") or "mcp_servers.json",
        )

    @property
    def has_documents(self) -> bool:
        return bool(self.supabase_url and self.supabase_service_key)

    @property
    def has_smtp(self) -> bool:
        return bool(self.smtp_host and self.smtp_from)

    @property
    def database_url(self) -> str:
        """SQLAlchemy URL for workspace data: explicit, then Supabase Postgres, then a local file."""
        url = self.workspace_db_url or self.supabase_db_url
        if not url:
            return "sqlite+aiosqlite:///.data/workspace.db"
        for prefix in ("postgresql://", "postgres://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix) :]
        return url


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    load_dotenv()
    return Settings.from_env()
