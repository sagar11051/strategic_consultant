"""Read-only access to the workspace's client records for research agents."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from strategic_analyst.configuration import AgentConfiguration


@tool
async def client_lookup(query: str, config: RunnableConfig) -> str:
    """
    Look up clients by name, domain, or industry.

    Returns each match's stage, contacts, open commitments, and recent notes, as synced from the
    CRM and recorded by the team.
    """
    workspace_id = AgentConfiguration.from_runnable_config(config).workspace_id
    if not workspace_id:
        return "Client records are not connected in this session."

    # Imported here so the graph can run without the workspace database (Studio, tests).
    from strategic_analyst.workspace.briefs import find_client_briefs

    briefs = await find_client_briefs(workspace_id, query)
    return (
        "\n\n---\n\n".join(briefs)
        if briefs
        else "Nothing found. This tool only holds clients, by name, domain, or industry."
    )
