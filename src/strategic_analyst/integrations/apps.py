"""
Connected apps, over the Model Context Protocol.

`mcp_servers.json` lists servers and, for each, the exact tools research agents may call:

    {"drive": {"transport": "streamable_http", "url": "https://…/mcp", "allow": ["search_files"]}}

A tool that is not in `allow` is never loaded. Allow only tools that read: agents call them without asking.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


async def load_app_tools(config_path: str) -> dict[str, list[BaseTool]]:
    """Tools per server name. A server that cannot be reached is logged and skipped."""
    path = Path(config_path)
    if not path.is_file():
        return {}
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError:
        logger.warning("%s exists but MCP support is not installed. Run `uv sync --extra mcp`.", path)
        return {}

    servers = json.loads(path.read_text())
    allowed = {name: set(cfg.pop("allow", [])) for name, cfg in servers.items()}
    client = MultiServerMCPClient(servers, tool_name_prefix=True)
    loaded: dict[str, list[BaseTool]] = {}
    for name in servers:
        try:
            tools = await client.get_tools(server_name=name)
        except Exception:
            logger.exception("Could not load tools from MCP server '%s'", name)
            continue
        loaded[name] = [t for t in tools if t.name.removeprefix(f"{name}_") in allowed[name]]
        missing = allowed[name] - {t.name.removeprefix(f"{name}_") for t in loaded[name]}
        if missing:
            logger.warning("MCP server '%s' has no tool named: %s", name, ", ".join(sorted(missing)))
    return loaded
