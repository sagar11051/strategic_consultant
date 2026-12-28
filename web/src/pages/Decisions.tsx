import { useQuery } from "@tanstack/react-query";
import { useEffect, useState, type FormEvent } from "react";
import { Link, useLocation } from "react-router";
import { api, daysUntil, formatDate, useAct, type Client, type Decision } from "../api";
import { Button, Dialog, Empty, Field, Loaded, PageHead, Problem, Tag } from "../ui";

const reviewDue = (d: Decision) => d.status === "standing" && d.review_on !== null && daysUntil(d.review_on) <= 0;

export function DecisionList({ items, actions = false, showClient = true }: { items: Decision[]; actions?: boolean; showClient?: boolean }) {
  const { hash } = useLocation();
  const change = useAct((c: { id: string; body: Partial<Decision> }) => api(`/decisions/${c.id}`, "PATCH", c.body));
  return (
    <>
      <Problem error={change.error} />
      <ul className="decisions">
        {items.map((d) => (
          <li key={d.id} id={d.id} className={[d.status, reviewDue(d) && actions ? "review" : "", hash === `#${d.id}` ? "linked" : ""].join(" ").trim()}>
            <p className="statement">{d.statement}</p>
            {d.reason && <p>{d.reason}</p>}
            <p className="meta">
              {showClient && d.client_id && (
                <>
                  <Link to={`/clients/${d.client_id}`}>{d.client_name}</Link>
                  {" · "}
                </>
              )}
              {d.decided_by}, {formatDate(d.decided_on)}
              {d.status === "standing" && d.review_on && (reviewDue(d) ? ` · Set for review on ${formatDate(d.review_on)}` : ` · Review on ${formatDate(d.review_on)}`)}
            </p>
            {actions && d.status === "standing" && (
              <div className="actions">
                {reviewDue(d) && (
                  <Button busy={change.isPending} onClick={() => change.mutate({ id: d.id, body: { review_on: null } })}>
                    Still stands
                  </Button>
                )}
                <Button variant="quiet" busy={change.isPending} onClick={() => change.mutate({ id: d.id, body: { status: "replaced" } })}>
                  No longer applies
                </Button>
              </div>
            )}
          </li>
        ))}
      </ul>
    </>
  );
}

export function Decisions() {
  const query = useQuery({ queryKey: ["decisions"], queryFn: () => api<Decision[]>("/decisions") });
  const [adding, setAdding] = useState(false);
  const { hash } = useLocation();
  const ready = query.data !== undefined;
  // Opened from an answer: show the decision it came from.
  useEffect(() => {
    if (ready && hash) document.getElementById(hash.slice(1))?.scrollIntoView({ block: "center" });
  }, [ready, hash]);
  return (
    <>
      <PageHead title="Decisions" lede="What was decided, and why, so the reason is still there in six months.">
        <Button variant="main" onClick={() => setAdding(true)}>
          Record a decision
        </Button>
      </PageHead>
      {adding && <AddDecision onClose={() => setAdding(false)} />}
      <Loaded query={query}>
        {(all) => {
          const groups: [string, Decision[]][] = [
            ["Due for review", all.filter(reviewDue)],
            ["In force", all.filter((d) => d.status === "standing" && !reviewDue(d))],
            ["No longer in force", all.filter((d) => d.status === "replaced")],
          ];
          return all.length === 0 ? (
            <Empty>Record the first one after your next call. Ask and the research agents will take it into account.</Empty>
          ) : (
            groups.map(
              ([title, items]) =>
                items.length > 0 && (
                  <section key={title} aria-label={title}>
                    <h2>
                      {title} {title === "Due for review" && <Tag tone="wait">Confirm</Tag>}
                    </h2>
                    <DecisionList items={items} actions />
                  </section>
                ),
            )
          );
        }}
      </Loaded>
    </>
  );
}

function AddDecision({ onClose }: { onClose: () => void }) {
  const clients = useQuery({ queryKey: ["clients"], queryFn: () => api<Client[]>("/clients") });
  const [form, setForm] = useState({ statement: "", reason: "", client_id: "", review_on: "" });
  const set = (key: keyof typeof form) => (e: { target: { value: string } }) => setForm({ ...form, [key]: e.target.value });
  const add = useAct(() => api("/decisions", "POST", { ...form, client_id: form.client_id || null, review_on: form.review_on || null }), onClose);
  return (
    <Dialog title="Record a decision" onClose={onClose}>
      <form
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          add.mutate();
        }}
      >
        <Field label="What was decided">{(id) => <input id={id} required maxLength={300} value={form.statement} onChange={set("statement")} />}</Field>
        <Field label="Why">{(id) => <textarea id={id} rows={3} maxLength={5000} value={form.reason} onChange={set("reason")} />}</Field>
        <div className="pair">
          <Field label="Client">
            {(id) => (
              <select id={id} value={form.client_id} onChange={set("client_id")}>
                <option value="">None</option>
                {clients.data?.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            )}
          </Field>
          <Field label="Look at it again on">{(id) => <input id={id} type="date" value={form.review_on} onChange={set("review_on")} />}</Field>
        </div>
        <Problem error={add.error} />
        <div className="actions">
          <Button variant="main" type="submit" busy={add.isPending}>
            Record decision
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
