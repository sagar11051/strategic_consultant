import { useQuery } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { agoLabel, api, formatDate, formatTime, useAct, type Answered, type QuestionRow, type RecordKind } from "../api";
import { Button, Empty, Loaded, PageHead, Placeholder, Problem, Tag } from "../ui";

type AskData = {
  examples: string[];
  /** Only in the demo: a question its records do not cover. */
  unanswerable: string | null;
  scope: { kind: RecordKind; label: string; count: number | null; latest: string | null }[];
  recent: (QuestionRow & { found: boolean })[];
};

const KIND: Record<RecordKind, string> = {
  client: "Client record",
  project: "Project",
  decision: "Decision",
  commitment: "Commitment",
  note: "Note",
  order: "Order",
  report: "Report",
  document: "Document",
};

export function useAsk() {
  const navigate = useNavigate();
  return useAct(
    (question: string) => api<{ id: string }>("/ask", "POST", { question }),
    (made) => navigate(`/ask/${made.id}`),
  );
}

export function AskForm({ ask, label = "Your question", hint }: { ask: ReturnType<typeof useAsk>; label?: string; hint?: string }) {
  const [question, setQuestion] = useState("");
  return (
    <form
      className="ask-bar"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        ask.mutate(question);
      }}
    >
      <label htmlFor="ask-question">{label}</label>
      <div>
        <input id="ask-question" required minLength={5} maxLength={500} autoComplete="off" placeholder="For example: which promises are late?" value={question} onChange={(e) => setQuestion(e.target.value)} />
        <Button variant="main" type="submit" busy={ask.isPending}>
          Ask
        </Button>
      </div>
      {hint && !ask.isPending && <p className="hint">{hint}</p>}
      {ask.isPending && (
        <>
          <p className="hint">Reading your records for “{ask.variables}”</p>
          <Placeholder label="Reading your records" />
        </>
      )}
      <Problem error={ask.error} />
    </form>
  );
}

/** The short form at the top of every other page. */
export function QuickAsk() {
  const ask = useAsk();
  const [question, setQuestion] = useState("");
  return (
    <form
      className="quick-ask"
      role="search"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        ask.mutate(question);
      }}
    >
      <Search aria-hidden size={18} />
      <input aria-label="Ask about your clients, projects, promises, or orders" required minLength={5} maxLength={500} autoComplete="off" placeholder="Ask: which promises are late?" value={question} onChange={(e) => setQuestion(e.target.value)} />
      <Button variant="main" type="submit" busy={ask.isPending}>
        {ask.isPending ? "Reading your records" : "Ask"}
      </Button>
      <Problem error={ask.error} />
    </form>
  );
}

export function Ask() {
  const query = useQuery({ queryKey: ["ask"], queryFn: () => api<AskData>("/ask") });
  const ask = useAsk();
  return (
    <>
      <PageHead title="Ask" lede="Answers come only from the records in this workspace. Each one shows which records it used, and when they were last updated." />
      <AskForm ask={ask} />
      <Loaded query={query}>
        {(d) =>
          d.scope.length === 0 ? (
            <Empty>
              There is nothing to answer from yet. <Link to="/clients">Add a client</Link> and a note about your last call, then ask what you promised.
            </Empty>
          ) : (
            <div className="columns wide-left">
              <div>
                <section aria-labelledby="try-title">
                  <h2 id="try-title">Questions to start from</h2>
                  <ul className="questions">
                    {d.examples.map((q) => (
                      <li key={q}>
                        <button type="button" disabled={ask.isPending} onClick={() => ask.mutate(q)}>
                          {q}
                        </button>
                      </li>
                    ))}
                    {d.unanswerable && (
                      <li>
                        <button type="button" disabled={ask.isPending} onClick={() => ask.mutate(d.unanswerable!)}>
                          {d.unanswerable}
                          <span className="meta">The records do not cover this one. See what it says.</span>
                        </button>
                      </li>
                    )}
                  </ul>
                  {d.unanswerable && (
                    <p className="hint">In this demo, simple rules put the answers together from the sample records. A connected model can take any question.</p>
                  )}
                </section>
                {d.recent.length > 0 && (
                  <section aria-labelledby="recent-title">
                    <h2 id="recent-title">Asked before</h2>
                    <ul className="lines">
                      {d.recent.map((q) => (
                        <li key={q.id}>
                          <Link to={`/ask/${q.id}`}>{q.question}</Link>
                          <span className="aside">
                            {!q.found && "No answer · "}
                            {formatDate(q.created_at)}
                          </span>
                        </li>
                      ))}
                    </ul>
                  </section>
                )}
              </div>
              <section aria-labelledby="scope-title">
                <h2 id="scope-title">What it can read</h2>
                <table className="rows scope">
                  <thead>
                    <tr>
                      <th>Records</th>
                      <th className="right">Number</th>
                      <th className="right">Last updated</th>
                    </tr>
                  </thead>
                  <tbody>
                    {d.scope.map((x) => (
                      <tr key={x.kind}>
                        <td>{x.label}</td>
                        <td className="right">{x.count ?? "Searched"}</td>
                        <td className="right">{x.latest ? agoLabel(x.latest) : "Not known"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            </div>
          )
        }
      </Loaded>
    </>
  );
}

export function AnswerPage() {
  const { id } = useParams();
  const query = useQuery({ queryKey: ["ask", id], queryFn: () => api<Answered>(`/ask/${id}`) });
  const ask = useAsk();
  const [active, setActive] = useState<number[]>([]);
  return (
    <>
      <Loaded query={query}>
        {(a) => {
          const changed = a.sources.filter((s) => s.changed).length;
          const dates = a.sources.flatMap((s) => (s.updated_at ? [s.updated_at] : [])).toSorted();
          return (
            <>
              <PageHead title={a.question} lede={`Asked by ${a.author}, ${formatDate(a.created_at)} at ${formatTime(a.created_at)}`} />
              <div className="columns wide-left answer-page">
                <section aria-label="Answer">
                  {changed > 0 && (
                    <div className="notice again">
                      <p>
                        {changed === 1 ? "One of these records has" : `${changed} of these records have`} changed since this answer was given.
                      </p>
                      <Button busy={ask.isPending} onClick={() => ask.mutate(a.question)}>
                        Ask again
                      </Button>
                    </div>
                  )}
                  {a.found ? (
                    <>
                      <p className="answer">{a.answer}</p>
                      <ul className="points">
                        {a.points.map((p, i) => (
                          <li key={i} onMouseEnter={() => setActive(p.sources)} onMouseLeave={() => setActive([])}>
                            {p.text}{" "}
                            {p.sources.map((n) => (
                              <a key={n} className="cite" href={`#source-${n + 1}`} aria-label={`Source ${n + 1}`} onFocus={() => setActive([n])} onBlur={() => setActive([])}>
                                {n + 1}
                              </a>
                            ))}
                          </li>
                        ))}
                      </ul>
                      {a.missing && (
                        <p className="missing">
                          <strong>Not in the records:</strong> {a.missing}
                        </p>
                      )}
                    </>
                  ) : (
                    <div className="panel">
                      <h2>The records do not answer this</h2>
                      <p>{a.missing || "Nothing in this workspace covers it, so there is no answer to give."}</p>
                      <p>
                        If someone knows, add it as a note on <Link to="/clients">the client's page</Link>. If it needs finding out, <Link to={`/research?q=${encodeURIComponent(a.question)}`}>research it</Link>.
                      </p>
                      <p className="meta">Records read: {a.read}</p>
                    </div>
                  )}
                  {a.unsupported > 0 && a.found && (
                    <p className="hint">
                      {a.unsupported === 1 ? "One statement was" : `${a.unsupported} statements were`} left out because no record could be named for {a.unsupported === 1 ? "it" : "them"}.
                    </p>
                  )}
                  {a.note && <p className="notice">{a.note}</p>}
                  {a.found && (
                    <p className="hint">
                      Need more than your records hold? <Link to={`/research?q=${encodeURIComponent(a.question)}`}>Start a research task</Link>
                    </p>
                  )}
                </section>
                {a.found && (
                  <section aria-labelledby="based-title">
                    <h2 id="based-title">Based on {a.sources.length === 1 ? "one record" : `${a.sources.length} records`}</h2>
                    {dates.length > 0 && (
                      <p className="meta">
                        {agoLabel(dates[0]!) === agoLabel(dates.at(-1)!)
                          ? `Last updated ${agoLabel(dates[0]!)}`
                          : `Newest updated ${agoLabel(dates.at(-1)!)}, oldest ${agoLabel(dates[0]!)}`}
                      </p>
                    )}
                    <ol className="sources">
                      {a.sources.map((s, n) => (
                        <li key={s.kind + s.id} id={`source-${n + 1}`} className={active.includes(n) ? "active" : undefined}>
                          <span className="number">{n + 1}</span>
                          <div>
                            <p className="meta">{[KIND[s.kind], s.kind !== "client" && s.client].filter(Boolean).join(" · ")}</p>
                            <p className="title">{s.link ? <Link to={s.link}>{s.title}</Link> : s.title}</p>
                            <p className="excerpt">{s.text}</p>
                            <p className="meta">
                              {s.updated_at ? `Updated ${agoLabel(s.updated_at)}` : "Update date not known"} {s.changed && <Tag tone="bad">Changed since</Tag>}
                            </p>
                          </div>
                        </li>
                      ))}
                    </ol>
                  </section>
                )}
              </div>
            </>
          );
        }}
      </Loaded>
      <AskForm key={id} ask={ask} label="Ask something else" />
    </>
  );
}
