import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router";
import { api, daysUntil, dueLabel, formatDate, type Commitment, type Decision, type Draft, type Order, type Project, type ReportRow, type RunRow } from "../api";
import { Button, Empty, Loaded, PageHead, Tag } from "../ui";
import { AskForm, useAsk } from "./Ask";
import { CommitmentList } from "./Commitments";
import { DecisionList } from "./Decisions";

/** From workspace/priorities.py, already in order. `waiting` means it is stopped until a person decides. */
type Step = { by: string; what: string; title: string; why: string; link: string; waiting: boolean };
type Risk = { client_name: string; client_id: string | null; level: "high" | "watch"; reasons: { text: string; link: string; high: boolean }[] };
type Day = { date: string; items: { kind: string; text: string; link: string }[] };

type TodayData = {
  next: Step[];
  risks: Risk[];
  calendar: Day[];
  decisions: Decision[];
  waiting_runs: RunRow[];
  active_runs: RunRow[];
  orders: Order[];
  drafts: Draft[];
  suggested: Commitment[];
  due: Commitment[];
  projects: Project[];
  reports: ReportRow[];
};

export const useToday = () => useQuery({ queryKey: ["today"], queryFn: () => api<TodayData>("/today"), refetchInterval: 10_000 });

const greeting = () => {
  const hour = new Date().getHours();
  return hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
};

/** The day in two sentences: how much is waiting, and who needs attention first. */
function summary(d: TodayData): string {
  const waiting = d.next.filter((s) => s.waiting).length;
  const late = d.due.filter((c) => c.owner === "us" && c.due_on && daysUntil(c.due_on) < 0).length;
  const first = d.risks.find((r) => r.level === "high");
  return [
    waiting ? `${waiting} ${waiting === 1 ? "thing is" : "things are"} waiting for your decision${late ? `, and ${late === 1 ? "one promise is" : `${late} promises are`} late` : ""}.` : late ? `${late === 1 ? "One promise is" : `${late} promises are`} late.` : "Nothing is waiting for you.",
    first ? `${first.client_name} needs attention first.` : "",
  ].join(" ");
}

const SHOWN = 6;

export function Today({ name }: { name: string }) {
  const query = useToday();
  const ask = useAsk();
  const [all, setAll] = useState(false);
  return (
    <Loaded query={query}>
      {(d) => (
        <>
          <PageHead title={`${greeting()}, ${name.split(" ")[0]}`} lede={summary(d)} />
          <AskForm ask={ask} label="Ask about your clients, projects, decisions, or orders" />
          <div className="columns wide-left">
            <section aria-labelledby="next-title">
              <h2 id="next-title">Do next</h2>
              {d.next.length === 0 && <Empty>Nothing needs you right now. New orders, research to check, and promises coming due will appear here.</Empty>}
              <ol className="next">
                {(all ? d.next : d.next.slice(0, SHOWN)).map((s) => (
                  <li key={s.link + s.title} className={s.waiting ? "waits" : undefined}>
                    <Link to={s.link}>
                      <span className="what">{s.what}</span>
                      <span className="title">{s.title}</span>
                      <span className="why">{s.why}</span>
                    </Link>
                  </li>
                ))}
              </ol>
              {d.next.length > SHOWN && (
                <Button variant="quiet" onClick={() => setAll(!all)}>
                  {all ? "Show fewer" : `Show ${d.next.length - SHOWN} more`}
                </Button>
              )}
              {d.next.length > 0 && (
                <p className="hint">
                  Sorted by the date each one starts to matter. For an order, that is a week before pickup. <span className="key">Yellow</span> means it cannot move until you decide.
                </p>
              )}
              {d.active_runs.map((r) => (
                <p key={r.id} className="running">
                  <Tag tone="live">Researching</Tag> <Link to={`/research/${r.id}`}>{r.query}</Link>
                </p>
              ))}
            </section>
            <section aria-labelledby="risks-title">
              <h2 id="risks-title">At risk</h2>
              {d.risks.length === 0 && <Empty>Nothing is late, held, or quiet.</Empty>}
              <ul className="risks">
                {d.risks.map((r) => (
                  <li key={r.client_name}>
                    <h3>
                      {r.client_id ? <Link to={`/clients/${r.client_id}`}>{r.client_name}</Link> : r.client_name} <Tag tone={r.level === "high" ? "bad" : "neutral"}>{r.level === "high" ? "Act now" : "Watch"}</Tag>
                    </h3>
                    <ul>
                      {r.reasons.map((x) => (
                        <li key={x.text}>{x.link.startsWith("/clients") ? x.text : <Link to={x.link}>{x.text}</Link>}</li>
                      ))}
                    </ul>
                  </li>
                ))}
              </ul>
            </section>
          </div>
          <section aria-labelledby="calendar-title">
            <h2 id="calendar-title">The next two weeks</h2>
            <Calendar days={d.calendar} />
          </section>
          <div className="columns halves">
            <section aria-labelledby="due-title">
              <h2 id="due-title">Open commitments</h2>
              {d.due.length ? <CommitmentList items={d.due} /> : <Empty>Nothing due in the next two weeks.</Empty>}
            </section>
            <section aria-labelledby="decisions-title">
              <h2 id="decisions-title">Latest decisions</h2>
              {d.decisions.length ? <DecisionList items={d.decisions} /> : <Empty>Decisions you record will show here with the reason.</Empty>}
              <Link to="/decisions">All decisions</Link>
            </section>
          </div>
          <section aria-labelledby="projects-title">
            <h2 id="projects-title">Projects</h2>
            {d.projects.length ? <ProjectTable items={d.projects} /> : <Empty>Add a project from a client's page.</Empty>}
          </section>
          <section aria-labelledby="reports-title">
            <h2 id="reports-title">Recent reports</h2>
            {d.reports.length ? (
              <ul className="lines">
                {d.reports.map((r) => (
                  <li key={r.id}>
                    <Link to={`/reports/${r.id}`}>{r.title}</Link>
                    <span className="aside">{formatDate(r.created_at)}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <Empty>Reports you approve are kept here.</Empty>
            )}
          </section>
        </>
      )}
    </Loaded>
  );
}

const weekday = new Intl.DateTimeFormat("en-GB", { weekday: "short" });
const isoDay = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;

function Calendar({ days }: { days: Day[] }) {
  const found = new Map(days.map((d) => [d.date, d.items]));
  const start = new Date();
  start.setHours(12, 0, 0, 0);
  return (
    <ol className="calendar">
      {Array.from({ length: 14 }, (_, n) => {
        const day = new Date(start);
        day.setDate(start.getDate() + n);
        const items = found.get(isoDay(day)) ?? [];
        return (
          <li key={n} className={[n === 0 ? "today" : "", items.length ? "" : "free"].join(" ").trim()}>
            <time dateTime={isoDay(day)}>{n === 0 ? "Today" : `${weekday.format(day)} ${formatDate(isoDay(day))}`}</time>
            {items.map((x) => (
              <Link key={x.kind + x.text} to={x.link}>
                <span className="meta">{x.kind}</span> {x.text}
              </Link>
            ))}
          </li>
        );
      })}
    </ol>
  );
}

const PROJECT_TONE = { proposed: "neutral", active: "good", paused: "neutral", done: "neutral" } as const;

export function ProjectTable({ items, showClient = true }: { items: Project[]; showClient?: boolean }) {
  return (
    <div className="scroll">
      <table className="rows">
        <thead>
          <tr>
            <th>Project</th>
            {showClient && <th>Client</th>}
            <th>Status</th>
            <th>Next step</th>
            <th>Due</th>
          </tr>
        </thead>
        <tbody>
          {items.map((p) => (
            <tr key={p.id}>
              <td className="strong">{p.name}</td>
              {showClient && (
                <td>
                  <Link to={`/clients/${p.client_id}`}>{p.client_name}</Link>
                </td>
              )}
              <td>
                <Tag tone={PROJECT_TONE[p.status]}>{p.status}</Tag>
              </td>
              <td>{p.next_step}</td>
              <td className="nowrap">{p.due_on ? dueLabel(p.due_on) : ""}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
