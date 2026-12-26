import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Link } from "react-router";
import { api, daysUntil, dueLabel, formatDate, type Commitment, type Draft, type Order, type Project, type ReportRow, type RunRow } from "../api";
import { Empty, Loaded, PageHead, Tag } from "../ui";
import { CommitmentList } from "./Commitments";

type TodayData = {
  waiting_runs: (RunRow & { gate_kind: "plan" | "discoveries" | "report" })[];
  active_runs: RunRow[];
  orders: Order[];
  drafts: Draft[];
  suggested: Commitment[];
  due: Commitment[];
  projects: Project[];
  reports: ReportRow[];
};

export const useToday = () => useQuery({ queryKey: ["today"], queryFn: () => api<TodayData>("/today"), refetchInterval: 10_000 });

const GATE_ASK = {
  plan: "Check the research plan",
  discoveries: "Check the findings",
  report: "Check the report",
};

function Waiting({ to, what, title, why }: { to: string; what: string; title: string; why: ReactNode }) {
  return (
    <li>
      <Link to={to} className="waiting">
        <span className="what">{what}</span>
        <span className="title">{title}</span>
        <span className="why">{why}</span>
      </Link>
    </li>
  );
}

const orderReason = (order: Order) => {
  if (order.status === "ready") return "All checks passed. Accept it to send it on.";
  if (order.status === "delivery_failed") return order.delivery_note;
  const [first, ...rest] = order.issues;
  return first ? first.message + (rest.length ? ` And ${rest.length} more.` : "") : "";
};

export function Today({ name }: { name: string }) {
  const query = useToday();
  return (
    <Loaded query={query}>
      {(d) => {
        const count = d.waiting_runs.length + d.orders.length + d.drafts.length + (d.suggested.length ? 1 : 0);
        const overdue = d.due.filter((c) => c.due_on && daysUntil(c.due_on) < 0).length;
        return (
          <>
            <PageHead
              title={`Hello ${name.split(" ")[0]}`}
              lede={
                (count ? `${count} ${count === 1 ? "thing needs" : "things need"} a decision from you.` : "Nothing is waiting for you.") +
                (overdue ? ` ${overdue} ${overdue === 1 ? "commitment is" : "commitments are"} overdue.` : "")
              }
            />
            <div className="columns wide-left">
              <section aria-labelledby="waiting-title">
                <h2 id="waiting-title">Waiting for you</h2>
                {count === 0 && <Empty>New orders, research to check, and email drafts will appear here.</Empty>}
                <ul className="waiting-list">
                  {d.waiting_runs.map((r) => (
                    <Waiting key={r.id} to={`/research/${r.id}`} what="Research" title={GATE_ASK[r.gate_kind]} why={r.query} />
                  ))}
                  {d.orders.map((o) => (
                    <Waiting key={o.id} to={`/orders/${o.id}`} what="Order" title={o.source_name} why={orderReason(o)} />
                  ))}
                  {d.drafts.map((x) => (
                    <Waiting key={x.id} to={`/drafts/${x.id}`} what="Email" title={x.subject} why={`Draft to ${x.client_name}`} />
                  ))}
                  {d.suggested.length > 0 && (
                    <Waiting
                      to="/commitments"
                      what="Commitments"
                      title={`${d.suggested.length} found in your notes`}
                      why={d.suggested.map((c) => c.statement).join("; ")}
                    />
                  )}
                </ul>
                {d.active_runs.map((r) => (
                  <p key={r.id} className="running">
                    <Tag tone="live">Researching</Tag> <Link to={`/research/${r.id}`}>{r.query}</Link>
                  </p>
                ))}
              </section>
              <section aria-labelledby="due-title">
                <h2 id="due-title">Commitments due</h2>
                {d.due.length ? <CommitmentList items={d.due} /> : <Empty>Nothing due in the next two weeks.</Empty>}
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
        );
      }}
    </Loaded>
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
