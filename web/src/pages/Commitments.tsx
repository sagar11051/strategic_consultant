import { useQuery } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link } from "react-router";
import { api, daysUntil, dueLabel, formatDate, useAct, type Client, type Commitment } from "../api";
import { Button, Dialog, Empty, Field, Loaded, PageHead, Problem, Tag } from "../ui";

/** `grouped` lists already say who owes what in their heading. */
export function CommitmentList({ items, grouped = false }: { items: Commitment[]; grouped?: boolean }) {
  const change = useAct((c: { id: string; status: "open" | "done" | "dropped" }) => api(`/commitments/${c.id}`, "PATCH", { status: c.status }));
  return (
    <>
      <Problem error={change.error} />
      <ul className="commitments">
        {items.map((c) => {
          const overdue = c.status === "open" && c.due_on !== null && daysUntil(c.due_on) < 0;
          const about = c.owner === "us" ? "You owe" : `Owed by ${c.owner_name || "them"}`;
          return (
            <li key={c.id} className={c.status}>
              {c.status === "suggested" ? (
                <div className="suggestion">
                  <p>{c.statement}</p>
                  <p className="meta">
                    {about}
                    {c.client_name && ` · ${c.client_name}`} · {dueLabel(c.due_on)}
                  </p>
                  <blockquote>“{c.quote}”</blockquote>
                  <div className="actions">
                    <Button onClick={() => change.mutate({ id: c.id, status: "open" })}>Keep</Button>
                    <Button variant="quiet" onClick={() => change.mutate({ id: c.id, status: "dropped" })}>
                      Dismiss
                    </Button>
                  </div>
                </div>
              ) : (
                <label>
                  <input
                    type="checkbox"
                    checked={c.status === "done"}
                    onChange={(e) => change.mutate({ id: c.id, status: e.target.checked ? "done" : "open" })}
                  />
                  <span>
                    <span className="statement">{c.statement}</span>
                    <span className="meta">
                      {!(grouped && c.owner === "us") && `${about} · `}
                      {c.client_id && (
                        <>
                          <Link to={`/clients/${c.client_id}`}>{c.client_name}</Link>
                          {" · "}
                        </>
                      )}
                      {overdue ? <strong className="late">{dueLabel(c.due_on)}</strong> : c.status === "done" && c.due_on ? `Was due ${formatDate(c.due_on)}` : dueLabel(c.due_on)}
                    </span>
                  </span>
                </label>
              )}
            </li>
          );
        })}
      </ul>
    </>
  );
}

export function Commitments() {
  const query = useQuery({ queryKey: ["commitments"], queryFn: () => api<Commitment[]>("/commitments") });
  const [adding, setAdding] = useState(false);
  return (
    <>
      <PageHead title="Commitments" lede="What you have promised clients, and what they have promised you.">
        <Button variant="main" onClick={() => setAdding(true)}>
          Add commitment
        </Button>
      </PageHead>
      {adding && <AddCommitment onClose={() => setAdding(false)} />}
      <Loaded query={query}>
        {(all) => {
          const groups: [string, Commitment[]][] = [
            ["Found in your notes", all.filter((c) => c.status === "suggested")],
            ["You owe", all.filter((c) => c.status === "open" && c.owner === "us")],
            ["They owe", all.filter((c) => c.status === "open" && c.owner === "them")],
            ["Done", all.filter((c) => c.status === "done")],
          ];
          return all.length === 0 ? (
            <Empty>Add one here, or save a note on a client's page and the promises in it will be listed for you to confirm.</Empty>
          ) : (
            groups.map(
              ([title, items]) =>
                items.length > 0 && (
                  <section key={title} aria-label={title}>
                    <h2>
                      {title} {title === "Found in your notes" && <Tag tone="wait">Confirm</Tag>}
                    </h2>
                    <CommitmentList items={items} grouped={title !== "Done"} />
                  </section>
                ),
            )
          );
        }}
      </Loaded>
    </>
  );
}

function AddCommitment({ onClose }: { onClose: () => void }) {
  const clients = useQuery({ queryKey: ["clients"], queryFn: () => api<Client[]>("/clients") });
  const [form, setForm] = useState({ statement: "", owner: "us", client_id: "", due_on: "" });
  const set = (key: keyof typeof form) => (e: { target: { value: string } }) => setForm({ ...form, [key]: e.target.value });
  const add = useAct(
    () => api("/commitments", "POST", { ...form, client_id: form.client_id || null, due_on: form.due_on || null }),
    onClose,
  );
  return (
    <Dialog title="Add commitment" onClose={onClose}>
      <form
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          add.mutate();
        }}
      >
        <Field label="What was promised">
          {(id) => <input id={id} required maxLength={300} value={form.statement} onChange={set("statement")} />}
        </Field>
        <div className="pair">
          <Field label="Who owes it">
            {(id) => (
              <select id={id} value={form.owner} onChange={set("owner")}>
                <option value="us">We do</option>
                <option value="them">They do</option>
              </select>
            )}
          </Field>
          <Field label="Due">{(id) => <input id={id} type="date" value={form.due_on} onChange={set("due_on")} />}</Field>
        </div>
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
        <Problem error={add.error} />
        <div className="actions">
          <Button variant="main" type="submit" busy={add.isPending}>
            Add commitment
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
