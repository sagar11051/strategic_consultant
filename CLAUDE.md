# CLAUDE.md — Strategic Consultant

## Project Identity

**Name:** `strategic-consultant` (package `strategic_analyst`)
**Purpose:** A client workspace for traditional B2B teams, logistics first. It reads booking emails into checked orders, keeps clients, projects and commitments, drafts emails, and runs multi-agent research with human review that ends in a PDF report. It remembers how each user works.

**One rule above the others:** nothing is sent, delivered, or written to another system until a person clicks. In the interface, yellow means "waiting for a person" and is used for nothing else.

**Reference Architecture:** `LANGGRAPH_AMBIENT_AGENT_REFERENCE.md` — treat this as the canonical LangGraph patterns guide. All graph construction, state, HITL, memory, and tool patterns come from there.

---

## Stack Decisions (Non-Negotiable)

| Concern | Choice |
|---|---|
| Agent framework | LangGraph (`langgraph>=1.3`) |
| LLM | OVH AI Endpoints, by role in `llm.py` (primary, utility, writer). All three are `gpt-oss-120b`. `strategic-consultant doctor` checks OVH still serves them. |
| LLM SDK | `langchain-openai` (`ChatOpenAI` with OVH `base_url`) |
| Embeddings | BGE-M3 via OVH AI Endpoint (`https://bge-m3.endpoints.kepler.ai.cloud.ovh.net/api/text2vec`, 1024 dims) — same token as LLM (`OVH_KEY`) |
| Vector DB / Company DB | Supabase (pgvector) |
| Web search | Tavily (`tavily-python`, async client) |
| Memory persistence | LangGraph `BaseStore` (`InMemoryStore` for dev, `AsyncPostgresStore` for prod), with versions kept in the workspace database |
| Graph state persistence | LangGraph `MemorySaver` (dev) / `AsyncPostgresSaver` (prod) / `AsyncSqliteSaver` (studio) |
| Workspace data | SQLAlchemy 2 async: SQLite file locally, Postgres schema `workspace` in prod |
| API | FastAPI, one process, one worker (runs are tasks inside it) |
| Dashboard | React, TypeScript, Vite, TanStack Query, in `web/`. Plain CSS, no component library; icons from `lucide-react` |
| PDF | Typst, in-process, bundled fonts |
| Outside apps | HubSpot (`integrations/crm.py`), signed order webhook, SMTP, MCP servers with an allow-list |
| Package manager | `uv` |
| Python version | `>=3.12` |
| Config / secrets | `python-dotenv`, `.env` file |

---

## File & Folder Conventions

```
src/strategic_analyst/
  main_graph.py            ← build_graph(); `graph`, compiled without persistence, is for LangGraph Studio
  schemas.py               ← ALL state, input, output, and structured-output models
  prompts.py               ← ALL prompts and default memory strings
  llm.py                   ← model names by role, get_llm(role)
  memory.py                ← get / write / update_memory (async, locked per namespace)
  settings.py              ← environment, read once
  cli.py                   ← demo | studio | serve | create-user | doctor
  nodes/                   ← context_loader, planner, hitl_gates, report_saver, memory_writer
  subgraphs/research/      ← supervisor, task_agent, research_graph
  subgraphs/report/        ← supervisor, writer_agent, report_graph; figures.py does the sums, and assembly is plain code
  tools/                   ← tools, base.py registry, loop.py (the shared tool loop)
  intake/                  ← booking email → fields (extract.py), then fixed checks (rules.py)
  integrations/            ← crm.py, order_webhook.py, mail.py, apps.py (MCP)
  reports/                 ← blocks.py (Markdown → plain data), pdf.py, template.typ, fonts/
  workspace/               ← models.py, db.py, briefs.py (client summary given to agents)
                             priorities.py (home screen: next steps, risks, calendar; rules, no model)
                             ask.py (questions about the workspace's records), links.py (source name → page)
  server/                  ← app.py, auth.py, routes.py, gates.py (reviews), runs.py (drives the graph for the dashboard)
  studio/                  ← a second, local server that shows every step of the graph live
                             board.py (the steps), watch.py (graph events), service.py (runs), records.py, app.py
  demo/                    ← scripted model, invented data, demo search and CRM
web/src/                   ← dashboard: api.ts, ui.tsx, styles.css, pages/; studio/ is the studio's page
tests/
docs/media/                ← README screenshots, recording, sample report
```

---

## Architecture Rules

### 1. Graph Compilation
- Only the **outermost** `main_graph.py` graph is compiled with `checkpointer` and `store`.
- Research and report subgraphs are compiled **without** checkpointer/store — they inherit at runtime.

### 2. State
- A single `AgentState(MessagesState)` extends LangGraph's `MessagesState`.
- All subgraphs share the same `AgentState` — no separate state classes per subgraph unless strictly needed.
- Never mutate state objects — use `.model_copy(update={...})`.

**Identity fields in `AgentState`** (populated by `context_loader` from memory on session start):

| Field | Type | Source | Purpose |
|---|---|---|---|
| `user_id` | `str` | caller / `AgentInput` | Memory namespace key, Supabase filter |
| `session_id` | `str` | caller or auto-generated | Thread ID for checkpointer |
| `user_name` | `str` | `user_profile` memory | Personalised greetings and report headings |
| `user_role` | `str` | `user_profile` memory | Context for planner and prompts |
| `company_name` | `str` | `company_profile` memory | Report metadata, Supabase record |

`user_name`, `user_role`, `company_name` default to `""` until `context_loader` populates them.
`AgentInput` accepts optional hints for all three so the caller can seed them on first session.

### 3. Memory Namespaces

| Namespace | Key | Purpose |
|---|---|---|
| `("strategic_analyst", user_id, "user_profile")` | `"profile"` | Name, role, company, communication style |
| `("strategic_analyst", user_id, "company_profile")` | `"profile"` | Company context, industry, domain |
| `("strategic_analyst", user_id, "user_preferences")` | `"preferences"` | Research style, report format, verbosity |
| `("strategic_analyst", user_id, "episodic_memory")` | `"episodes"` | Important dates, temporal notes per session |

- These four are long-term memory. Short-term memory is the thread: its messages and working state in the checkpointer, plus `session_notes`, which carries each finished answer into follow-up questions.
- What belongs in each namespace is defined once, in `MEMORY_SCOPES` (`prompts.py`). `memory_writer` updates them when a session ends.
- Report writers get the reader's role and company, never the whole user profile. Given all of it, they named the user's other client in a report.
- All memory reads inject content into system prompts at runtime.
- Agents write memory only through `update_memory` (utility model, targeted-update prompt) — **never overwrite the whole profile**. `write_memory` is for edits a person made. Values are `{"content": str}`: LangGraph rejects bare strings.

### 4. HITL Gates
Three mandatory interrupt points:
1. **Plan Gate** — after planner produces a research plan
2. **Discovery Gate** — after research supervisor summarises findings (can loop back)
3. **Final Report Gate** — before saving; user can re-research, re-plan, or approve

Each interrupt uses the Agent Inbox schema: `{action_request, config, description}`.

### 5. Tools Per Agent

The agent LLM decides which search tool to call (and can issue multiple queries per turn).
Default to `hybrid_search`; use `semantic_search` only for broad conceptual queries.

| Agent | Tools |
|---|---|
| Research task agents | Only the tools behind the sources the approved plan gave that task (`SOURCE_TOOLS` in `tools/base.py`), plus `Done` |
| Report writer agent | `semantic_search`, `hybrid_search`, `memory_search_tool`, `Done` |
| Planner, supervisors | None: structured output over context already loaded |

Sources: `company_db` (documents and past reports), `crm` (`client_lookup`), `web` (search and read), `apps` (allowed MCP tools). A task approved for company documents must have no way to reach the web.

### 6. Routing
- Use `Command(goto=, update=)` for nodes that both update state and choose destination.
- Use `add_conditional_edges` for `should_continue` style routing after LLM calls.

### 7. Parallelism
- Initial context load: fire RAG + memory reads in parallel using `asyncio.gather` inside the node (not separate graph nodes).
- Research task agents: supervisor dispatches multiple agents that can run in parallel via LangGraph's `Send()` API.

### 8. Report Storage
- On approval, the report is stored in the workspace database, and in Supabase `reports` when connected, with `user_id`, `session_id`, `date`, `topic`, `format`.
- The report is also chunked and embedded back into the company database for future RAG retrieval.

---

## Database Schema

> **Status (2026-02-23): all tables and RPC functions are live in Supabase.**
> The SQL blocks below are the canonical reference — do not re-run them unless rebuilding from scratch.
> The LangGraph checkpointer tables are created automatically — see section 4.

---

### 1. Tables (all live in Supabase — do not recreate)

#### `documents`
Holds the parent document record for each ingested file.

| Column | Type | Notes |
|---|---|---|
| `id` | uuid PK | auto-generated |
| `title` | text | document title |
| `source_type` | text | e.g. `"pdf"`, `"url"`, `"notion"` |
| `source_path` | text | file path or URL |
| `file_type` | text | MIME or extension |
| `total_pages` | int4 | page count |
| `total_chunks` | int4 | chunk count produced |
| `metadata` | jsonb | arbitrary extra metadata |
| `created_at` | timestamptz | auto |
| `updated_at` | timestamptz | auto |

#### `chunks`
Holds individual text chunks with embeddings for vector search.

| Column | Type | Notes |
|---|---|---|
| `id` | uuid PK | auto-generated |
| `document_id` | uuid FK → documents.id | parent document |
| `content` | text | chunk text |
| `embedding` | vector(1024) | BGE-M3 embedding (`BAAI/bge-m3`) |
| `page_number` | int4 | source page (nullable) |
| `heading` | text | section heading (nullable) |
| `subheading` | text | subsection heading (nullable) |
| `section_path` | text[] | breadcrumb path of headings |
| `chunk_type` | text | e.g. `"text"`, `"table"`, `"code"`, `"list"` |
| `tsv` | tsvector | weighted FTS index (heading A, content C) — used by `hybrid_search` |
| `created_at` | timestamptz | auto |

> **Not populated in this implementation:** `keywords`, `questions`, `summary` columns may exist in the table definition but are not written during ingestion and must not be referenced in queries or prompts.

#### `reports`
Stores completed, user-approved strategic reports. **Created 2026-02-23.**

```sql
CREATE TABLE IF NOT EXISTS reports (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         text NOT NULL,
    session_id      text NOT NULL,
    title           text NOT NULL,
    topic_tags      text[] NOT NULL DEFAULT '{}',
    project_name    text NOT NULL DEFAULT '',
    executive_summary text NOT NULL DEFAULT '',
    frameworks_used text[] NOT NULL DEFAULT '{}',
    content         text NOT NULL,               -- full report markdown
    format          text NOT NULL DEFAULT 'markdown', -- markdown | json | pdf
    metadata        jsonb NOT NULL DEFAULT '{}', -- arbitrary extra tags
    created_at      timestamptz NOT NULL DEFAULT now()
);

-- Index for fast per-user lookups
CREATE INDEX IF NOT EXISTS reports_user_id_idx ON reports (user_id);
CREATE INDEX IF NOT EXISTS reports_session_id_idx ON reports (session_id);
CREATE INDEX IF NOT EXISTS reports_created_at_idx ON reports (created_at DESC);

-- GIN index for topic tag filtering
CREATE INDEX IF NOT EXISTS reports_topic_tags_idx ON reports USING GIN (topic_tags);
```

#### `report_chunks`
Chunks of approved reports re-embedded for future RAG retrieval. **Created 2026-02-23.**
Uses the **same embedding model and dimension** as `chunks` (BGE-M3, 1024 dims).

```sql
CREATE TABLE IF NOT EXISTS report_chunks (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    report_id       uuid NOT NULL REFERENCES reports (id) ON DELETE CASCADE,
    user_id         text NOT NULL,               -- denormalised for fast filter
    content         text NOT NULL,
    embedding       vector(1024),                -- BGE-M3, must match chunks table
    chunk_index     int4 NOT NULL,
    heading         text,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS report_chunks_report_id_idx ON report_chunks (report_id);
CREATE INDEX IF NOT EXISTS report_chunks_user_id_idx ON report_chunks (user_id);

-- HNSW vector index — same params as chunks table
CREATE INDEX IF NOT EXISTS report_chunks_embedding_idx
    ON report_chunks USING hnsw (embedding vector_cosine_ops);
```

---

### 2. RPC Functions (live in Supabase — created 2026-02-23)

#### `semantic_search` — pure vector similarity
Called by `rag_tool.py::semantic_search`. Best for broad conceptual queries.

```sql
CREATE OR REPLACE FUNCTION semantic_search(
    query_embedding vector(1024),
    match_count     int DEFAULT 10
)
RETURNS TABLE (
    content        text,
    heading        text,
    page_number    int4,
    document_title text,
    source_path    text,
    score          float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        c.content,
        c.heading,
        c.page_number,
        d.title        AS document_title,
        d.source_path,
        1 - (c.embedding <=> query_embedding) AS score
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
```

#### `hybrid_search` — RRF fusion of vector + BM25 full-text search
Called by `rag_tool.py::hybrid_search`. **Default search** for most queries — especially
specific terms, names, metrics, and financial figures.

```sql
CREATE OR REPLACE FUNCTION hybrid_search(
    query_embedding vector(1024),
    query_text      text,
    match_count     int DEFAULT 10,
    rrf_k           int DEFAULT 60
)
RETURNS TABLE (
    content        text,
    heading        text,
    page_number    int4,
    document_title text,
    source_path    text,
    score          float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    WITH vector_ranked AS (
        SELECT
            c.id,
            ROW_NUMBER() OVER (ORDER BY c.embedding <=> query_embedding) AS rank
        FROM chunks c
        LIMIT match_count * 2
    ),
    fts_ranked AS (
        SELECT
            c.id,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('english', query_text)) DESC
            ) AS rank
        FROM chunks c
        WHERE c.tsv @@ websearch_to_tsquery('english', query_text)
        LIMIT match_count * 2
    ),
    combined AS (
        SELECT
            COALESCE(v.id, f.id) AS chunk_id,
            COALESCE(1.0::float8 / (rrf_k + v.rank), 0.0::float8) +
            COALESCE(1.0::float8 / (rrf_k + f.rank), 0.0::float8) AS rrf_score
        FROM vector_ranked v
        FULL OUTER JOIN fts_ranked f ON v.id = f.id
    )
    SELECT
        c.content,
        c.heading,
        c.page_number,
        d.title        AS document_title,
        d.source_path,
        combined.rrf_score::float AS score
    FROM combined
    JOIN chunks c    ON c.id = combined.chunk_id
    JOIN documents d ON d.id = c.document_id
    ORDER BY combined.rrf_score DESC
    LIMIT match_count;
END;
$$;
```

#### `match_report_chunks` — past reports search
Called when agent retrieves from previously approved reports.

```sql
CREATE OR REPLACE FUNCTION match_report_chunks(
    query_embedding vector(1024),
    target_user_id  text,
    match_count     int DEFAULT 5
)
RETURNS TABLE (
    id          uuid,
    report_id   uuid,
    content     text,
    heading     text,
    chunk_index int4,
    similarity  float
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        rc.id,
        rc.report_id,
        rc.content,
        rc.heading,
        rc.chunk_index,
        1 - (rc.embedding <=> query_embedding) AS similarity
    FROM report_chunks rc
    WHERE rc.user_id = target_user_id
    ORDER BY rc.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;
```

---

### 3. LangGraph Prod Checkpointer Tables (DO NOT create manually)

These are created automatically when you call `PostgresSaver.setup()` or
`AsyncPostgresSaver.setup()` using the `SUPABASE_DB_URL` connection string.
**Reference only — never create these by hand.**

```
checkpoints          → stores serialised graph state per (thread_id, checkpoint_ns, checkpoint_id)
checkpoint_blobs     → large blob data per channel/version
checkpoint_writes    → pending buffered writes per task
checkpoint_migrations → schema version tracking
```

In production `main_graph.py` init:
```python
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
async with AsyncPostgresSaver.from_conn_string(os.getenv("SUPABASE_DB_URL")) as checkpointer:
    await checkpointer.setup()   # creates all four tables if they don't exist
    graph = builder.compile(checkpointer=checkpointer, store=store)
```

---

## Coding Standards

- All node functions must have explicit type hints: `def node(state: AgentState, store: BaseStore) -> Command[...]`
- Use `async` for all Supabase and external API calls.
- Prompts live in `prompts.py` only — no inline prompt strings in node files.
- Tool definitions use `@tool` decorator or Pydantic class pattern (see reference doc Section 8).
- Structured outputs use `get_llm(role).with_structured_output(PydanticModel)`. `OVHChat` in `llm.py` handles the ways these models break JSON, so do not build `ChatOpenAI` directly.
- Give the utility model one job per call and a fixed set of fields. With an open list of fields, or two jobs at once, it returned empty lists or never stopped.
- Text from outside the company can steer a model. Never rely on a prompt to prevent it: detect it in a separate call and make a person look (`intake/extract.py`).
- Answers on the Ask page name the records behind each point as whole numbers, and `ask.py` drops points that name none. Asked for labels as text, the model wrote descriptions instead.
- Report arithmetic goes through `subgraphs/report/figures.py`. Writers use its results and never calculate.
- Research agents run at the same time and cannot see each other's answers. Each gets the other tasks' questions, so "the revenue from T1" can be worked out again.
- Prompts that compare options include `COMPARING_OPTIONS`. An assumption the planner writes into a question is trusted by every later step.
- After a prompt change, run a few live cases and read the reports. Tests use a scripted model and cannot see a bad recommendation.
- Import LangGraph primitives at top: `from langgraph.graph import StateGraph, START, END`, `from langgraph.types import interrupt, Command`.

---

## Environment Variables

All secrets live in `.env`. Table names, function names, and model names are **hardcoded in source** — no env vars needed for them.

`.env.example` lists every variable with a comment. Only `OVH_KEY` is required; each of the others turns on one connection.

Hardcoded in source (do not add env vars for these):
- Models: `MODELS` in `llm.py`
- Tables: `documents`, `chunks`, `reports`, `report_chunks`
- RPC functions: `semantic_search`, `hybrid_search`, `match_report_chunks`

---

## Running Locally

```bash
uv sync
npm --prefix web ci && npm --prefix web run build

uv run strategic-consultant demo      # invented data, scripted model, no keys
uv run strategic-consultant studio    # watch and steer the agents; --demo needs no keys
uv run strategic-consultant doctor    # check models and connections
uv run strategic-consultant serve     # real use, needs .env

uv sync --group studio && uv run langgraph dev   # LangGraph Studio
```

---

## Testing

- `uv run pytest -n 4` and `uv run ruff check src tests`; `npm --prefix web run check` for the dashboard.
- Tests use `MemorySaver` + `InMemoryStore`, SQLite, and the demo model. Set `TEST_POSTGRES_URL` to run them all on Postgres, which also enables `test_postgres.py`.
- Test each subgraph in isolation before testing the full graph.
- Use `thread_config = {"configurable": {"thread_id": str(uuid.uuid4()), "user_id": "test_user"}}`.
- Resume interrupted graphs with `Command(resume=[...])`.

---

## DO NOT

- Do not put prompts inline in node functions.
- Do not compile subgraphs with checkpointer or store.
- Do not mutate state objects in place.
- Do not use `langchain-anthropic` or any Anthropic SDK — all LLM calls use `ChatOpenAI` pointed at OVH.
- Do not use `tool_choice="any"` where `tool_choice="required"` is appropriate.
- Do not skip memory writes after HITL interactions — every feedback loop is a learning opportunity.
- Do not reference `keywords`, `questions`, or `summary` chunk columns — they are not populated.
- Do not use `semantic_search` as the default — always prefer `hybrid_search` unless the query is purely conceptual.
