"""Command line: `strategic-consultant demo | serve | studio | create-user | doctor`."""

from __future__ import annotations

import argparse
import asyncio
import getpass
import logging
import os
import sys
import tempfile
from pathlib import Path


def _log() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _serve(host: str, port: int) -> None:
    import uvicorn

    _log()
    # One worker: runs are tasks inside the server process.
    uvicorn.run(
        "strategic_analyst.server.app:create_app", factory=True, host=host, port=port, log_level="info"
    )


def _demo(host: str, port: int) -> None:
    with tempfile.TemporaryDirectory(prefix="strategic-consultant-") as folder:
        os.environ["DEMO_MODE"] = "1"
        os.environ["WORKSPACE_DB_URL"] = f"sqlite+aiosqlite:///{folder}/demo.db"
        print(f"\n  Demo workspace: http://{host}:{port}\n  Invented data, scripted model, no keys needed.\n")
        _serve(host, port)


def _studio(port: int, demo: bool) -> None:
    import uvicorn

    from strategic_analyst.studio.app import create_app

    _log()
    with tempfile.TemporaryDirectory(prefix="strategic-studio-") as temporary:
        folder = Path(".data/studio")
        if demo:
            os.environ["DEMO_MODE"] = "1"
            folder = Path(temporary)
        print(f"\n  Studio: http://127.0.0.1:{port}")
        print("  Invented data, scripted model, no keys needed.\n" if demo else f"  Saved in {folder}\n")
        # The page asks for news every second, so requests are not worth logging.
        uvicorn.run(create_app(folder), host="127.0.0.1", port=port, log_level="info", access_log=False)


async def _create_user(email: str, name: str, role: str, company: str, password: str) -> None:
    from sqlalchemy import select

    from strategic_analyst.server.auth import hash_password
    from strategic_analyst.settings import get_settings
    from strategic_analyst.workspace import db
    from strategic_analyst.workspace.models import User, Workspace

    engine = await db.connect(get_settings().database_url)
    try:
        async with db.session() as s:
            if await s.scalar(select(User).where(User.email == email)):
                sys.exit(f"{email} already has an account.")
            workspace = await s.scalar(select(Workspace).where(Workspace.name == company))
            if workspace is None:
                workspace = Workspace(name=company)
                s.add(workspace)
                await s.flush()
            s.add(
                User(
                    workspace_id=workspace.id,
                    email=email,
                    name=name,
                    role_title=role,
                    password_hash=hash_password(password),
                )
            )
    finally:
        await engine.dispose()
    print(f"Created {email} in {company}.")


async def _doctor() -> int:
    """Check that the configured services answer, and that OVH still serves the models we use."""
    import httpx

    from strategic_analyst.llm import EMBEDDING_MODEL, MODELS
    from strategic_analyst.settings import get_settings

    settings, problems = get_settings(), 0
    async with httpx.AsyncClient(timeout=20) as client:
        try:
            response = await client.get(f"{settings.ovh_base_url}/models")
            response.raise_for_status()
            served = {m["id"] for m in response.json()["data"]}
            for role, model in {**MODELS, "embedding": EMBEDDING_MODEL}.items():
                problems += model not in served
                print(f"{'ok     ' if model in served else 'RETIRED'}  {role:<9} {model}")
        except httpx.HTTPError as exc:
            problems += 1
            print(f"FAILED   model list: {exc}")
    for label, present, needed in (
        ("OVH_KEY", settings.ovh_key, True),
        ("Supabase documents", settings.has_documents, False),
        ("Supabase Postgres", settings.supabase_db_url, False),
        ("Tavily", settings.tavily_api_key, False),
        ("HubSpot", settings.hubspot_token, False),
        ("Order webhook", settings.order_webhook_url, False),
        ("SMTP", settings.has_smtp, False),
    ):
        problems += needed and not present
        print(f"{'set    ' if present else 'MISSING' if needed else 'not set'}  {label}")
    return 1 if problems else 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="strategic-consultant")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (("demo", "try it with invented data and no keys"), ("serve", "run the dashboard")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--host", default="127.0.0.1")
        command.add_argument("--port", type=int, default=8000)
    studio = commands.add_parser("studio", help="watch the research agents work, on this computer only")
    studio.add_argument("--port", type=int, default=8100)
    studio.add_argument("--demo", action="store_true", help="use invented data and no keys")
    user = commands.add_parser("create-user", help="add someone to a workspace")
    for field in ("email", "name", "company"):
        user.add_argument(f"--{field}", required=True)
    user.add_argument("--role", default="")
    commands.add_parser("doctor", help="check models and connections")
    args = parser.parse_args()

    if args.command == "demo":
        _demo(args.host, args.port)
    elif args.command == "serve":
        _serve(args.host, args.port)
    elif args.command == "studio":
        _studio(args.port, args.demo)
    elif args.command == "create-user":
        password = getpass.getpass("Password (12 characters or more): ")
        if len(password) < 12:
            sys.exit("Use at least 12 characters.")
        asyncio.run(_create_user(args.email.strip().lower(), args.name, args.role, args.company, password))
    else:
        sys.exit(asyncio.run(_doctor()))
