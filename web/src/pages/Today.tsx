import { useQuery } from "@tanstack/react-query";
import { ChevronRight, FolderKanban, Handshake, Mail, Package, Scale, Search, StickyNote, type LucideIcon } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { api, daysUntil, dueLabel, formatDate, type Commitment, type Decision, type Draft, type Order, type Project, type ReportRow, type RunRow } from "../api";
import { Button, Empty, Loaded, PageHead, Tag } from "../ui";
import { CommitmentList } from "./Commitments";
import { DecisionList } from "./Decisions";
import { Timeline, type Day } from "./Timeline";

/** From workspace/priorities.py, already in order. `waiting` means it is stopped until a person decides. */
type Step = { by: string; what: string; title: string; why: string; link: string; waiting: boolean };
type Risk = { client_name: string; client_id: string | null; level: "high" | "watch"; reasons: { text: string; link: string; high: boolean }[] };

export type TodayData = {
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
const longDate = new Intl.DateTimeFormat("en-GB", { weekday: "long", day: "numeric", month: "long" });

const count = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;

const KIND: Record<string, [icon: LucideIcon, one: string, many?: string]> = {
  Order: [Package, "order"],
  Email: [Mail, "email"],
  Decision: [Scale, "decision"],
  Research: [Search, "research step"],
  Notes: [StickyNote, "note"],
  Promise: [Handshake, "promise"],
  Project: [FolderKanban, "project"],
};

export function Today({ name }: { name: string }) {
  const query = useToday();
  return (
    <Loaded query={query}>
      {(d) => {
        const waiting = d.next.filter((s) => s.waiting);
        const first = d.risks.find((r) => r.level === "high");
        return (
          <div className="today-page">
            <div className="band">
              <PageHead
                title={`${greeting()}, ${name.split(" ")[0]}`}
                lede={`${longDate.format(new Date())}. ${first ? `${first.client_name} needs attention first.` : "No client needs urgent attention."}`}
              />
              <Figures d={d} waiting={waiting} />
            </div>
            <div className="columns thirds">
              <section aria-labelledby="waiting">
                <h2 id="waiting">Waiting for you</h2>
                <Steps items={waiting} empty="Nothing is waiting. New orders and research to check will appear here." />
              </section>
              <section aria-labelledby="todo-title">
                <h2 id="todo-title">Your next steps</h2>
                <Steps items={d.next.filter((s) => !s.waiting)} empty="No promises or project steps are due soon." />
                {d.active_runs.map((r) => (
                  <p key={r.id} className="running">
                    <Tag tone="live">Researching</Tag> <Link to={`/research/${r.id}`}>{r.query}</Link>
                  </p>
                ))}
              </section>
              <section aria-labelledby="risks-title">
                <PanelHead id="risks-title" title="Clients at risk" to="/clients" all="All clients" />
                <Risks items={d.risks} />
              </section>
            </div>
            <section aria-labelledby="timeline">
              <h2 id="timeline">The next two weeks, by client</h2>
              <Timeline days={d.calendar} late={d.due.filter((c) => c.due_on && daysUntil(c.due_on) < 0)} order={d.risks.map((r) => r.client_name)} held={new Set(d.orders.filter((o) => o.blocked).map((o) => o.id))} />
            </section>
            <div className="columns wide-left stretch">
              <section aria-labelledby="projects">
                <h2 id="projects">Projects</h2>
                {d.projects.length ? <ProjectTable items={d.projects} /> : <Empty>Add a project from a client's page.</Empty>}
              </section>
              <section aria-labelledby="reports-title">
                <PanelHead id="reports-title" title="Recent reports" to="/research" all="New research" />
                {d.reports.length ? (
                  <ul className="lines">
                    {d.reports.map((r) => (
                      <li key={r.id}>
                        <span>
                          <Link to={`/reports/${r.id}`}>{r.title}</Link>
                          <span className="meta">{[r.client_name, formatDate(r.created_at)].filter(Boolean).join(" · ")}</span>
                        </span>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <Empty>Reports you approve are kept here.</Empty>
                )}
              </section>
            </div>
            <div className="columns halves">
              <section aria-labelledby="due-title">
                <PanelHead id="due-title" title="Promises due" to="/commitments" all="All commitments" />
                {d.due.length ? <CommitmentList items={d.due} /> : <Empty>Nothing due in the next two weeks.</Empty>}
              </section>
              <section aria-labelledby="decisions-title">
                <PanelHead id="decisions-title" title="Latest decisions" to="/decisions" all="All decisions" />
                {d.decisions.length ? <DecisionList items={d.decisions} /> : <Empty>Decisions you record will show here with the reason.</Empty>}
              </section>
            </div>
          </div>
        );
      }}
    </Loaded>
  );
}

const PanelHead = ({ id, title, to, all }: { id: string; title: string; to: string; all: string }) => (
  <div className="panel-head">
    <h2 id={id}>{title}</h2>
    <Link className="all" to={to}>
      {all} <ChevronRight aria-hidden size={16} />
    </Link>
  </div>
);

/** The numbers someone would ask for first. Each one comes from the records shown further down. */
function Figures({ d, waiting }: { d: TodayData; waiting: Step[] }) {
  const kinds = [...new Set(waiting.map((s) => s.what))];
  const mine = d.due.filter((c) => c.owner === "us" && c.due_on);
  const late = mine.filter((c) => daysUntil(c.due_on!) < 0);
  const week = mine.filter((c) => daysUntil(c.due_on!) >= 0 && daysUntil(c.due_on!) < 7);
  const pickups = d.calendar.flatMap((day) => day.items.filter((x) => x.kind === "Pickup").map((x) => ({ ...x, date: day.date })));
  const open = d.projects.filter((p) => p.status === "proposed").length;
  const figures: [n: number, label: string, detail: string, tone: string][] = [
    [
      waiting.length,
      "Waiting for you",
      kinds.map((k) => count(waiting.filter((s) => s.what === k).length, KIND[k]?.[1] ?? k.toLowerCase())).join(", ") || "Nothing to decide",
      waiting.length ? "wait" : "",
    ],
    [late.length, late.length === 1 ? "Late promise" : "Late promises", [...new Set(late.map((c) => c.client_name))].join(", ") || "All on time", late.length ? "late" : ""],
    [week.length, "Promises due this week", week[0] ? `Next ${dueLabel(week[0].due_on).toLowerCase()}` : "None this week", ""],
    [pickups.length, "Pickups in two weeks", pickups[0] ? `First on ${formatDate(pickups[0].date)}` : "None booked", ""],
    [d.projects.length, "Open projects", open ? `${open} not agreed yet` : "All agreed", ""],
  ];
  return (
    <dl className="figures">
      {figures.map(([n, label, detail, tone]) => (
        <div key={label} className={tone || undefined}>
          <dt>{label}</dt>
          <dd>{n}</dd>
          <dd className="detail">{detail}</dd>
        </div>
      ))}
    </dl>
  );
}

const SHOWN = 5;

function Steps({ items, empty }: { items: Step[]; empty: string }) {
  const [all, setAll] = useState(false);
  if (items.length === 0) return <Empty>{empty}</Empty>;
  return (
    <>
      <ol className="next">
        {(all ? items : items.slice(0, SHOWN)).map((s) => {
          const Icon = KIND[s.what]?.[0] ?? ChevronRight;
          return (
            <li key={s.link + s.title} className={s.waiting ? "waits" : undefined}>
              <Link to={s.link}>
                <span className="icon" title={s.what}>
                  <Icon aria-hidden size={18} />
                </span>
                <span className="title">{s.title}</span>
                <span className="why">{s.why}</span>
              </Link>
            </li>
          );
        })}
      </ol>
      {items.length > SHOWN && (
        <Button variant="quiet" onClick={() => setAll(!all)}>
          {all ? "Show fewer" : `Show ${items.length - SHOWN} more`}
        </Button>
      )}
    </>
  );
}

function Risks({ items }: { items: Risk[] }) {
  if (items.length === 0) return <Empty>Nothing is late, held, or quiet.</Empty>;
  return (
    <ul className="risks">
      {items.map((r) => (
        <li key={r.client_name}>
          <h3>
            {r.client_id ? <Link to={`/clients/${r.client_id}`}>{r.client_name}</Link> : r.client_name}
            <Tag tone={r.level === "high" ? "bad" : "neutral"}>{r.level === "high" ? "Act now" : "Watch"}</Tag>
          </h3>
          <ul>
            {r.reasons.map((x) => (
              <li key={x.text}>{x.link.startsWith("/clients") ? x.text : <Link to={x.link}>{x.text}</Link>}</li>
            ))}
          </ul>
        </li>
      ))}
    </ul>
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
