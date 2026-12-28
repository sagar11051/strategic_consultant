import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";
import {
  agoLabel,
  api,
  formatDate,
  formatTime,
  useAct,
  type Client,
  type Gate,
  type Run,
  type RunRow,
  type RunStatus,
  type Source,
  type SourceLink,
  type Task,
} from "../api";
import { Button, Empty, Field, Loaded, PageHead, Problem, ReportBody, Tag } from "../ui";

type RunsData = { runs: RunRow[]; sources: Source[]; demo_question: string | null };

const STATUS: Record<RunStatus, [tone: "wait" | "good" | "bad" | "neutral" | "live", label: string]> = {
  running: ["live", "Working"],
  awaiting_review: ["wait", "Waiting for you"],
  completed: ["good", "Report saved"],
  cancelled: ["neutral", "Ended"],
  failed: ["bad", "Stopped"],
};
export const SOURCE_LABEL: Record<Source, string> = {
  company_db: "Company documents",
  crm: "Client records",
  web: "Web",
  apps: "Connected apps",
};

export function Research() {
  const query = useQuery({ queryKey: ["runs"], queryFn: () => api<RunsData>("/runs"), refetchInterval: 5000 });
  return (
    <>
      <PageHead title="Research" lede="For questions your records cannot answer alone. Agents look into it, and you check the plan, the findings, and the report before anything is saved." />
      <Loaded query={query}>
        {(d) => (
          <>
            <NewRun demoQuestion={d.demo_question} />
            <section aria-labelledby="runs-title">
              <h2 id="runs-title">Earlier questions</h2>
              {d.runs.length === 0 && <Empty>Your questions and their reports will be listed here.</Empty>}
              <ul className="lines">
                {d.runs.map((r) => (
                  <li key={r.id}>
                    <Link to={`/research/${r.id}`}>{r.query}</Link>
                    <span className="aside">
                      {r.client_name && `${r.client_name} · `}
                      {formatDate(r.created_at)} <Tag tone={STATUS[r.status][0]}>{STATUS[r.status][1]}</Tag>
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          </>
        )}
      </Loaded>
    </>
  );
}

function NewRun({ demoQuestion }: { demoQuestion: string | null }) {
  const navigate = useNavigate();
  const [params] = useSearchParams();
  const clients = useQuery({ queryKey: ["clients"], queryFn: () => api<Client[]>("/clients") });
  const [question, setQuestion] = useState(demoQuestion ?? params.get("q") ?? "");
  const [client, setClient] = useState(params.get("client") ?? "");
  const start = useAct(
    () => api<{ id: string }>("/runs", "POST", { query: question, client_id: client || null }),
    (run) => navigate(`/research/${run.id}`),
  );
  return (
    <form
      className="ask"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        start.mutate();
      }}
    >
      <Field
        label="Your question"
        hint={demoQuestion ? "The demo answers this one question. Connect a model to ask your own." : "Name the decision you need to make. That gives a sharper report than a topic does."}
      >
        {(id) => <textarea id={id} rows={3} required minLength={8} maxLength={2000} readOnly={!!demoQuestion} value={question} onChange={(e) => setQuestion(e.target.value)} />}
      </Field>
      <div className="ask-foot">
        {!demoQuestion && (
          <Field label="About a client">
            {(id) => (
              <select id={id} value={client} onChange={(e) => setClient(e.target.value)}>
                <option value="">None</option>
                {clients.data?.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            )}
          </Field>
        )}
        <Button variant="main" type="submit" busy={start.isPending}>
          Plan the research
        </Button>
      </div>
      <Problem error={start.error} />
    </form>
  );
}

// ── One run ──────────────────────────────────────────────────────────────────

const STEPS = ["Plan", "Findings", "Report", "Saved"];
const stepOf = (run: Run) => {
  if (run.status === "completed") return 4;
  if (run.gate) return { plan: 0, discoveries: 1, report: 2 }[run.gate.kind];
  return run.phase === "reporting" || run.phase === "final" ? 2 : run.phase === "research" || run.phase === "discoveries" ? 1 : 0;
};

export function RunPage() {
  const { id } = useParams();
  const query = useQuery({
    queryKey: ["run", id],
    queryFn: () => api<Run>(`/runs/${id}`),
    refetchInterval: (q) => (q.state.data?.status === "running" ? 1200 : false),
  });
  const retry = useAct(() => api(`/runs/${id}/retry`, "POST"));
  // Keep the counts in the menu in step with this run.
  const queries = useQueryClient();
  const status = query.data?.status;
  useEffect(() => {
    if (status) void queries.invalidateQueries({ queryKey: ["today"] });
  }, [status, queries]);
  return (
    <Loaded query={query}>
      {(run) => (
        <>
          <PageHead
            title={run.query}
            lede={
              <>
                <Tag tone={STATUS[run.status][0]}>{STATUS[run.status][1]}</Tag>{" "}
                {run.client_id && <Link to={`/clients/${run.client_id}`}>{run.client_name}</Link>}
              </>
            }
          />
          <ol className="steps" aria-label="Progress">
            {STEPS.map((step, i) => {
              const at = stepOf(run);
              const state = i < at ? "done" : i === at && run.status === "awaiting_review" ? "wait" : i === at && run.status === "running" ? "now" : "";
              return (
                <li key={step} className={state} aria-current={i === at ? "step" : undefined}>
                  {step}
                </li>
              );
            })}
          </ol>
          <div className="columns wide-left">
            <section>
              {run.gate && <GatePanel key={`${run.id}-${run.updated_at}`} run={run} gate={run.gate} />}
              {run.status === "running" && <Empty>Working on it. You can leave this page. It will wait for you at the next check.</Empty>}
              {run.status === "completed" && run.report_id && (
                <div className="panel">
                  <h2>The report is saved</h2>
                  <p>It is in your reports, and in the client's history.</p>
                  <div className="actions">
                    <Link className="button main" to={`/reports/${run.report_id}`}>
                      Open report
                    </Link>
                    <a className="button plain" href={`/api/reports/${run.report_id}/pdf`}>
                      Download PDF
                    </a>
                  </div>
                </div>
              )}
              {run.status === "cancelled" && <Empty>This run was ended. Nothing was saved.</Empty>}
              {run.status === "failed" && (
                <div className="panel">
                  <h2>This run stopped</h2>
                  <Problem error={new Error(run.error)} />
                  <Button variant="main" busy={retry.isPending} onClick={() => retry.mutate()}>
                    Continue the run
                  </Button>
                  <Problem error={retry.error} />
                </div>
              )}
            </section>
            <section aria-labelledby="log-title">
              <h2 id="log-title">What happened</h2>
              <ol className="log">
                {run.status === "running" && (
                  <li className="live">
                    <p>Working</p>
                  </li>
                )}
                {run.events.toReversed().map((e) => (
                  <li key={e.id} className={e.kind}>
                    <time dateTime={e.created_at}>{formatTime(e.created_at)}</time>
                    <p>{e.title}</p>
                    {e.detail && <p className="meta lines">{e.detail}</p>}
                  </li>
                ))}
              </ol>
            </section>
          </div>
        </>
      )}
    </Loaded>
  );
}

export type Answer = { type: "accept" | "respond" | "edit" | "ignore"; text?: string; tasks?: Task[]; sections?: Record<string, { content: string }> };

export function GatePanel({ run, gate }: { run: { id: string; sources?: SourceLink[] }; gate: Gate }) {
  const answer = useAct((body: Answer) => api(`/runs/${run.id}/answer`, "POST", body));
  const [text, setText] = useState("");
  const send = (body: Answer) => answer.mutate(body);
  const ask = {
    plan: { label: "Or ask for a different plan", button: "Plan again" },
    discoveries: { label: "Or ask for more research", button: "Research this" },
    report: { label: "Or ask for more research", button: "Research this" },
  }[gate.kind];

  return (
    <div className="panel gate">
      {gate.kind === "plan" && <PlanGate gate={gate} send={send} busy={answer.isPending} />}
      {gate.kind === "discoveries" && <FindingsGate gate={gate} sources={run.sources ?? []} send={send} busy={answer.isPending} suggest={setText} />}
      {gate.kind === "report" && <ReportGate gate={gate} send={send} busy={answer.isPending} />}
      <form
        className="respond"
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          send({ type: "respond", text });
        }}
      >
        <Field label={ask.label}>{(id) => <textarea id={id} rows={2} required maxLength={20000} value={text} onChange={(e) => setText(e.target.value)} />}</Field>
        <div className="actions">
          <Button type="submit" busy={answer.isPending}>
            {ask.button}
          </Button>
          <Button variant="quiet" busy={answer.isPending} onClick={() => send({ type: "ignore" })}>
            End without saving
          </Button>
        </div>
      </form>
      <Problem error={answer.error} />
    </div>
  );
}

type Send = (body: Answer) => void;

function PlanGate({ gate, send, busy }: { gate: Extract<Gate, { kind: "plan" }>; send: Send; busy: boolean }) {
  const runs = useQuery({ queryKey: ["runs"], queryFn: () => api<RunsData>("/runs") });
  const [tasks, setTasks] = useState(gate.research_tasks);
  const update = (i: number, change: Partial<Task>) => setTasks(tasks.map((t, j) => (i === j ? { ...t, ...change } : t)));
  const edited = JSON.stringify(tasks) !== JSON.stringify(gate.research_tasks);
  const valid = tasks.length > 0 && tasks.every((t) => t.question.trim());
  return (
    <>
      <h2>{gate.outline.title}</h2>
      <p>{gate.outline.objective}</p>
      <p className="meta">{gate.outline.background}</p>
      <h3>Questions to answer</h3>
      <ol className="tasks">
        {tasks.map((t, i) => (
          <li key={i}>
            <textarea aria-label={`Question ${i + 1}`} rows={2} maxLength={300} value={t.question} onChange={(e) => update(i, { question: e.target.value })} />
            <fieldset>
              <legend>{runs.data?.sources.length === 0 ? "Answered from your notes and memory" : "May look in"}</legend>
              {runs.data?.sources.map((s) => (
                <label key={s}>
                  <input
                    type="checkbox"
                    checked={t.data_sources.includes(s)}
                    onChange={(e) => update(i, { data_sources: e.target.checked ? [...t.data_sources, s] : t.data_sources.filter((x) => x !== s) })}
                  />
                  {SOURCE_LABEL[s]}
                </label>
              ))}
              <Button variant="quiet" onClick={() => setTasks(tasks.filter((_, j) => j !== i))}>
                Remove
              </Button>
            </fieldset>
          </li>
        ))}
      </ol>
      <Button variant="quiet" disabled={tasks.length >= 10} onClick={() => setTasks([...tasks, { task_id: "", question: "", data_sources: runs.data?.sources.slice(0, 1) ?? [], priority: "medium" }])}>
        Add a question
      </Button>
      <p className="meta">You will get: {gate.outline.expected_deliverable}</p>
      <div className="actions">
        <Button variant="main" busy={busy} disabled={!valid} onClick={() => send(edited ? { type: "edit", tasks } : { type: "accept" })}>
          {edited ? "Start with my changes" : "Approve and start"}
        </Button>
      </div>
    </>
  );
}

const CONFIDENCE = { high: "good", medium: "neutral", low: "bad" } as const;

/** Each source by name, linked to the record, document, or page it stands for. */
export function SourceNames({ names, sources }: { names: string[]; sources: SourceLink[] }) {
  if (names.length === 0) return <p className="meta">No source was named.</p>;
  return (
    <ul className="source-names">
      {names.map((name) => {
        const s = sources.find((x) => x.name === name);
        const outside = s?.href.startsWith("http");
        return (
          <li key={name}>
            {!s?.href ? (
              name
            ) : outside ? (
              <a href={s.href} target="_blank" rel="noreferrer">
                {name}
              </a>
            ) : (
              <Link to={s.href} target="_blank">
                {name}
              </Link>
            )}
            {s && (
              <span className="meta">
                {s.kind}
                {s.updated_at && `, updated ${agoLabel(s.updated_at)}`}
              </span>
            )}
          </li>
        );
      })}
    </ul>
  );
}

function FindingsGate({ gate, sources, send, busy, suggest }: { gate: Extract<Gate, { kind: "discoveries" }>; sources: SourceLink[]; send: Send; busy: boolean; suggest: (text: string) => void }) {
  const { summary, key_discoveries, open_questions, intelligent_follow_ups } = gate.discoveries;
  return (
    <>
      <h2>What the research found</h2>
      {summary.split("\n\n").map((p) => (
        <p key={p}>{p}</p>
      ))}
      <ul className="key">
        {key_discoveries.map((d) => (
          <li key={d}>{d}</li>
        ))}
      </ul>
      <h3>Answers and evidence</h3>
      {Object.entries(gate.findings).map(([id, f]) => (
        <details key={id} className="finding">
          <summary>
            {f.question} <Tag tone={CONFIDENCE[f.confidence]}>{f.confidence} confidence</Tag>
          </summary>
          <p>{f.answer}</p>
          <ul>
            {f.evidence.map((e) => (
              <li key={e}>{e}</li>
            ))}
          </ul>
          <h4>Sources</h4>
          <SourceNames names={f.sources} sources={sources} />
          {f.gaps && <p className="meta">Not known: {f.gaps}</p>}
        </details>
      ))}
      {open_questions.length > 0 && (
        <>
          <h3>Still open</h3>
          <ul>
            {open_questions.map((q) => (
              <li key={q}>{q}</li>
            ))}
          </ul>
        </>
      )}
      <div className="actions">
        <Button variant="main" busy={busy} onClick={() => send({ type: "accept" })}>
          Approve and write the report
        </Button>
      </div>
      {intelligent_follow_ups.length > 0 && (
        <div className="suggestions">
          <h3>Worth asking next</h3>
          {intelligent_follow_ups.map((q) => (
            <Button key={q} onClick={() => suggest(q)}>
              {q}
            </Button>
          ))}
        </div>
      )}
    </>
  );
}

function ReportGate({ gate, send, busy }: { gate: Extract<Gate, { kind: "report" }>; send: Send; busy: boolean }) {
  const sections = Object.entries(gate.report_sections).sort(([, a], [, b]) => a.order - b.order);
  const original = Object.fromEntries(sections.map(([id, s]) => [id, s.content]));
  const disputed = sections.filter(([, s]) => s.concern);
  const [drafts, setDrafts] = useState<Record<string, string> | null>(null);
  const changed = drafts ? Object.entries(drafts).filter(([id, text]) => text !== original[id] && text.trim()) : [];
  return (
    <>
      <h2>{gate.title}</h2>
      {drafts ? (
        <>
          <p className="hint">Sections use Markdown: **bold**, - lists, and | tables |.</p>
          {sections.map(([id, s]) => (
            <Field key={id} label={s.title}>
              {(fieldId) => <textarea id={fieldId} rows={Math.min(18, Math.max(5, Math.ceil((drafts[id]?.length ?? 0) / 70)))} value={drafts[id]} onChange={(e) => setDrafts({ ...drafts, [id]: e.target.value })} />}
            </Field>
          ))}
          <div className="actions">
            <Button variant="main" busy={busy} disabled={changed.length === 0} onClick={() => send({ type: "edit", sections: Object.fromEntries(changed.map(([id, content]) => [id, { content }])) })}>
              Use my edits
            </Button>
            <Button variant="quiet" onClick={() => setDrafts(null)}>
              Discard edits
            </Button>
          </div>
        </>
      ) : (
        <>
          {disputed.length > 0 && (
            <div className="notice">
              <strong>Check before you approve.</strong> The reviewer could not match these to the findings:
              <ul>
                {disputed.map(([id, s]) => (
                  <li key={id}>
                    {s.title}: {s.concern}
                  </li>
                ))}
              </ul>
            </div>
          )}
          <ReportBody blocks={gate.blocks} />
          <div className="actions">
            <Button variant="main" busy={busy} onClick={() => send({ type: "accept" })}>
              Approve and save
            </Button>
            <Button onClick={() => setDrafts(original)}>Edit sections</Button>
          </div>
        </>
      )}
    </>
  );
}
