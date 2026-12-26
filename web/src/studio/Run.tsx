import { useQuery } from "@tanstack/react-query";
import { useEffect, useState, type FormEvent } from "react";
import { Link, useParams } from "react-router";
import { api, formatDate, formatTime, useAct } from "../api";
import { GatePanel } from "../pages/Research";
import { Button, Empty, Field, Loaded, Problem, ReportBody, Tag } from "../ui";
import { useRun, type BoardNode, type Report, type StartEvent, type Status, type StudioEvent, type StudioInfo, type StudioRun } from "./api";
import { BoardView } from "./Board";
import { RunMemory } from "./Memory";
import { StateView } from "./State";
import { duration, pictureOf, unitsOf, usage, workingTime, type Picture, type Visit } from "./timeline";

export const STATUS: Record<Status, [tone: "wait" | "good" | "bad" | "neutral" | "live", label: string]> = {
  running: ["live", "Working"],
  awaiting_review: ["wait", "Waiting for you"],
  stopped: ["neutral", "Stopped"],
  failed: ["bad", "Failed"],
  completed: ["good", "Report ready"],
  cancelled: ["neutral", "Ended"],
};

export function RunPage({ info }: { info: StudioInfo }) {
  const { id } = useParams();
  const query = useRun(id!);
  return <Loaded query={query}>{(run) => <RunView key={run.id} run={run} info={info} />}</Loaded>;
}

const TABS = ["Work", "State", "Memory"] as const;

function RunView({ run, info }: { run: StudioRun; info: StudioInfo }) {
  const [tab, setTab] = useState<(typeof TABS)[number]>("Work");
  const [selected, setSelected] = useState<string | null>(null);
  const [cursor, setCursor] = useState<number | null>(null); // how many events a replay has shown
  const stop = useAct(() => api(`/runs/${run.id}/stop`, "POST"));
  const resume = useAct(() => api(`/runs/${run.id}/resume`, "POST"));
  const now = useClock(run.status === "running" && cursor === null);
  // The board is where the news is once work starts, and a person may have scrolled down to answer.
  useEffect(() => {
    if (run.status === "running") window.scrollTo({ top: 0, behavior: "smooth" });
  }, [run.status]);

  const events = cursor === null ? run.events : run.events.slice(0, cursor);
  const picture = pictureOf(events);
  // In a replay the clock stands at the last event shown.
  const clock = cursor === null ? now : new Date(events.at(-1)?.at ?? run.created_at).getTime();
  const used = usage(events);
  const nodes = info.board.lanes.flatMap((lane) => lane.nodes);
  const node = nodes.find((n) => n.name === selected);

  return (
    <>
      <header className="run-head">
        <div>
          <h1>{run.query}</h1>
          <p className="stats" aria-live="off">
            {cursor === null ? <Tag tone={STATUS[run.status][0]}>{STATUS[run.status][1]}</Tag> : <Tag>Replay</Tag>}
            <span>{duration(workingTime(events, clock))} of work</span>
            {used.calls > 0 && (
              <span>
                {used.calls} model calls, {(used.read + used.wrote).toLocaleString("en-GB")} tokens
              </span>
            )}
          </p>
        </div>
        <div className="actions">
          {run.status === "running" && (
            <Button busy={stop.isPending} onClick={() => stop.mutate()}>
              Stop
            </Button>
          )}
          {(run.status === "stopped" || run.status === "failed") && (
            <Button variant="main" busy={resume.isPending} onClick={() => resume.mutate()}>
              Continue the run
            </Button>
          )}
        </div>
      </header>
      <Problem error={stop.error ?? resume.error} />
      <BoardView board={info.board} picture={picture} now={clock} selected={selected} onSelect={(n) => (setSelected(n === selected ? null : n), setTab("Work"))} />
      {run.status !== "running" && <Replay events={run.events} cursor={cursor} setCursor={setCursor} />}

      <div className="tabs" role="tablist" aria-label="What to look at">
        {TABS.map((t) => (
          <button key={t} type="button" role="tab" aria-selected={tab === t} onClick={() => setTab(t)}>
            {t}
          </button>
        ))}
      </div>
      {tab === "State" && <StateView run={run} nodes={nodes} />}
      {tab === "Memory" && <RunMemory run={run} />}
      {tab === "Work" && (
        <div className="columns wide-left">
          <section>
            {cursor !== null ? <Working nodes={nodes} picture={picture} now={clock} /> : <Now run={run} info={info} nodes={nodes} picture={picture} now={clock} />}
          </section>
          <section>{node ? <NodeDetail key={node.name} node={node} visits={picture.visits.filter((v) => v.node === node.name)} now={clock} close={() => setSelected(null)} /> : <Feed events={events} />}</section>
        </div>
      )}
    </>
  );
}

function useClock(ticking: boolean): number {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (!ticking) return;
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, [ticking]);
  return now;
}

// ── Replay ───────────────────────────────────────────────────────────────────

/** Plays the run again from its saved events, eight times faster and without the long waits. */
function Replay({ events, cursor, setCursor }: { events: StudioEvent[]; cursor: number | null; setCursor: (n: number | null) => void }) {
  const [playing, setPlaying] = useState(false);
  const at = cursor ?? events.length;
  const moment = (i: number) => new Date(events[i]?.at ?? 0).getTime();
  useEffect(() => {
    if (!playing) return;
    if (at >= events.length) {
      setPlaying(false);
      return;
    }
    const gap = Math.min(900, Math.max(60, (moment(at) - moment(at - 1)) / 8));
    const timer = setTimeout(() => setCursor(at + 1), gap);
    return () => clearTimeout(timer);
  });
  return (
    <div className="replay">
      <Button
        variant="quiet"
        onClick={() => {
          if (!playing && at >= events.length) {
            setCursor(1);
            window.scrollTo({ top: 0, behavior: "smooth" });
          }
          setPlaying(!playing);
        }}
      >
        {playing ? "Pause" : cursor === null || at >= events.length ? "Replay this run" : "Play"}
      </Button>
      <input type="range" aria-label="Moment in the run" min={1} max={events.length} value={at} onChange={(e) => (setPlaying(false), setCursor(Number(e.target.value)))} />
      {cursor !== null && (
        <Button variant="quiet" onClick={() => (setPlaying(false), setCursor(null))}>
          Leave replay
        </Button>
      )}
    </div>
  );
}

// ── What is going on, or what is needed ──────────────────────────────────────

function Now({ run, info, nodes, picture, now }: { run: StudioRun; info: StudioInfo; nodes: BoardNode[]; picture: Picture; now: number }) {
  if (run.gate) return <GatePanel key={run.updated_at} run={run} gate={run.gate} />;
  if (run.status === "running") return <Working nodes={nodes} picture={picture} now={now} />;
  return (
    <>
      {run.status === "failed" && <Problem error={new Error(run.error)} />}
      {(run.status === "failed" || run.status === "stopped") && <Empty>Everything up to the last finished step is saved. Continue the run to pick up there. Agents that had finished do not start again.</Empty>}
      {run.reports.map((r, i) => (
        <Result key={r.id} id={r.id} open={i === 0 && run.status === "completed"} title={r.title} />
      ))}
      {(run.status === "completed" || run.status === "cancelled") && <FollowUp run={run} demo={!!info.demo} />}
    </>
  );
}

const STAGE: Record<string, string> = { task_agent: "Answers", writer_agent: "Sections" };

/** Whatever is running now, and what the current team has produced so far. */
function Working({ nodes, picture, now }: { nodes: BoardNode[]; picture: Picture; now: number }) {
  const active = nodes.filter((n) => picture.visits.some((v) => v.node === n.name && (v.state === "running" || v.state === "waiting")));
  const team = picture.visits.findLast((v) => v.node in STAGE)?.node;
  return (
    <div className="panel">
      {active.length === 0 && !team && <p className="meta">Starting</p>}
      {active.map((n) => (
        <div key={n.name}>
          <h2>{n.label}</h2>
          <p>{n.does}</p>
        </div>
      ))}
      {team && (
        <>
          <h3>{STAGE[team]}</h3>
          <ol className="units">
            {unitsOf(picture.visits.filter((v) => v.node === team)).map(({ label, tries }) => {
              const last = tries.at(-1)!;
              return (
                <li key={label}>
                  <p className="unit-head">
                    <strong>{label}</strong> <Tag tone={last.state === "running" ? "live" : last.state === "done" ? "good" : "bad"}>{last.state === "running" ? duration(now - last.from) : last.state}</Tag>
                  </p>
                  <p className="meta clip">{last.state === "running" ? doing(last) : produced(last)}</p>
                </li>
              );
            })}
          </ol>
        </>
      )}
    </div>
  );
}

const TOOLS: Record<string, string> = {
  hybrid_search: "Searched documents",
  semantic_search: "Searched documents by meaning",
  past_reports_search: "Searched past reports",
  client_lookup: "Looked up the client",
  web_search_tool: "Searched the web",
  web_read_tool: "Read a web page",
};
const toolLine = (name: string, args: Record<string, unknown>) => `${TOOLS[name] ?? name}: ${Object.values(args)[0] ?? ""}`;

function doing(v: Visit): string {
  const tool = v.calls.findLast((c) => c.kind === "tool");
  if (tool?.kind === "tool") return toolLine(tool.name, tool.args);
  return v.start?.input?.supervisor_critique ? `Sent back: ${String(v.start.input.supervisor_critique)}` : "Reading what it was given";
}

function produced(v: Visit): string {
  const made = v.end?.output;
  const first = made && Object.values((made.research_findings ?? made.report_sections ?? {}) as Record<string, { answer?: string; content?: string }>)[0];
  // A preview in plain text: no Markdown marks or table rules.
  return (first?.answer ?? first?.content ?? "").replace(/\|?(\s*:?-{2,}:?\s*\|)+/g, " ").replace(/[*#|`]+/g, " ").replace(/\s+/g, " ").trim();
}

function FollowUp({ run, demo }: { run: StudioRun; demo: boolean }) {
  const [text, setText] = useState("");
  const ask = useAct(() => api(`/runs/${run.id}/ask`, "POST", { query: text }));
  if (demo) return null;
  return (
    <form
      className="panel"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        ask.mutate();
      }}
    >
      <Field label="Ask a follow-up in this session" hint="It still has this conversation and what was found.">
        {(id) => <textarea id={id} rows={2} required minLength={8} maxLength={2000} value={text} onChange={(e) => setText(e.target.value)} />}
      </Field>
      <Button type="submit" busy={ask.isPending}>
        Plan the follow-up
      </Button>
      <Problem error={ask.error} />
    </form>
  );
}

function Result({ id, title, open }: { id: string; title: string; open: boolean }) {
  const [shown, setShown] = useState(open);
  const report = useQuery({ queryKey: ["report", id], queryFn: () => api<Report>(`/reports/${id}`), enabled: shown, staleTime: Infinity });
  return (
    <div className="panel result">
      <h2>{title}</h2>
      <div className="actions">
        <a className="button main" href={`/api/reports/${id}/pdf`}>
          Download PDF
        </a>
        <a className="button plain" href={`/api/reports/${id}/markdown`}>
          Markdown
        </a>
        {!shown && <Button onClick={() => setShown(true)}>Read it here</Button>}
      </div>
      {shown && <Loaded query={report}>{(r) => <ReportBody blocks={r.blocks} />}</Loaded>}
    </div>
  );
}

// ── What happened ────────────────────────────────────────────────────────────

const PROFILE_NAME = { user_profile: "who you are", company_profile: "your company", user_preferences: "how you like things", episodic_memory: "past sessions" };
type Line = { title: string; detail?: string; look: "person" | "error" | "memory" | "" };

function lineFor(e: StudioEvent): Line | null {
  switch (e.kind) {
    case "question":
      return { title: `You asked: ${e.title}`, look: "person" };
    case "person":
    case "resumed":
    case "stopped":
      return { title: e.title, look: "person" };
    case "end":
      if (e.error) return { title: `${e.node} failed`, detail: e.error, look: "error" };
      return e.title ? { title: e.title, detail: e.detail, look: "" } : null;
    case "memory":
      return { title: `Memory changed: ${PROFILE_NAME[e.namespace]}`, look: "memory" };
    case "failed":
      return { title: e.title, detail: e.detail, look: "error" };
    case "saved":
    case "ended":
      return { title: e.title, look: "" };
    default:
      return null;
  }
}

function Feed({ events }: { events: StudioEvent[] }) {
  return (
    <>
      <h2>What happened</h2>
      <ol className="log">
        {events.toReversed().map((e) => {
          const line = lineFor(e);
          return (
            line && (
              <li key={e.id} className={line.look}>
                <time dateTime={e.at}>{formatTime(e.at)}</time>
                <p>{line.title}</p>
                {line.detail && <p className="meta lines">{line.detail}</p>}
              </li>
            )
          );
        })}
      </ol>
    </>
  );
}

// ── One node ─────────────────────────────────────────────────────────────────

function NodeDetail({ node, visits, now, close }: { node: BoardNode; visits: Visit[]; now: number; close: () => void }) {
  return (
    <>
      <div className="detail-head">
        <h2>{node.label}</h2>
        <Button variant="quiet" onClick={close}>
          Close
        </Button>
      </div>
      <p className="meta">
        <code>{node.name}</code>. {node.does}
      </p>
      {visits.length === 0 && <Empty>It has not run yet.</Empty>}
      {visits.toReversed().map((v, i) => (
        <details key={v.task} className="visit" open={i === 0}>
          <summary>
            {v.start?.label ?? formatTime(new Date(v.from).toISOString())}{" "}
            <span className="meta">
              {v.state === "waiting" ? "waiting for you" : `${v.state}, ${duration((v.to ?? now) - v.from)}`}
            </span>
          </summary>
          {v.calls.length > 0 && (
            <ul className="calls">
              {v.calls.map((c) => (
                <li key={c.id}>
                  {c.kind === "model" ? (
                    <p>
                      {c.model} <span className="meta">{c.error ? `failed: ${c.error}` : `${c.seconds}s, read ${c.read}, wrote ${c.wrote} tokens`}</span>
                    </p>
                  ) : (
                    <details>
                      <summary>{toolLine(c.name, c.args)}</summary>
                      <pre>{c.error ?? c.result}</pre>
                    </details>
                  )}
                </li>
              ))}
            </ul>
          )}
          {v.end?.error && <Problem error={new Error(v.end.error)} />}
          <Values title="Was given" values={(v.start as StartEvent | undefined)?.input} />
          <Values title="Returned" values={v.end?.output} />
        </details>
      ))}
    </>
  );
}

function Values({ title, values }: { title: string; values?: Record<string, unknown> }) {
  if (!values || Object.keys(values).length === 0) return null;
  return (
    <details className="values">
      <summary>{title}</summary>
      <dl>
        {Object.entries(values).map(([key, value]) => (
          <div key={key}>
            <dt>
              <code>{key}</code>
            </dt>
            <dd>
              <pre>{typeof value === "string" ? value : JSON.stringify(value, null, 2)}</pre>
            </dd>
          </div>
        ))}
      </dl>
    </details>
  );
}

export function RunLink({ id, query, created_at }: { id: string; query: string; created_at: string }) {
  return (
    <>
      <Link className="strong" to={`/runs/${id}`}>
        {query}
      </Link>
      <span className="meta">
        {formatDate(created_at)}, {formatTime(created_at)}
      </span>
    </>
  );
}
