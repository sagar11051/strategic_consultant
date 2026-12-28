import { useQuery } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api, formatDate, STAGES, useAct, type Activity, type Client, type Commitment, type Contact, type Decision, type Draft, type Project, type ReportRow, type Stage } from "../api";
import { Button, Dialog, Empty, Field, Loaded, PageHead, Problem, Tag } from "../ui";
import { CommitmentList } from "./Commitments";
import { DecisionList } from "./Decisions";
import { ProjectTable } from "./Today";

type Connection = { name: string; connected: boolean; detail: string };

export function Clients() {
  const query = useQuery({ queryKey: ["clients"], queryFn: () => api<(Client & { open_commitments: number })[]>("/clients") });
  const connections = useQuery({ queryKey: ["connections"], queryFn: () => api<Connection[]>("/connections") });
  const crm = connections.data?.find((c) => c.name === "CRM" && c.connected);
  const [stage, setStage] = useState<Stage | "">("");
  const [adding, setAdding] = useState(false);
  const sync = useAct(() => api<{ crm: string; added: number; updated: number }>("/crm/sync", "POST"));
  return (
    <>
      <PageHead title="Clients" lede="Who you are talking to, and what happens next.">
        {crm && (
          <Button busy={sync.isPending} onClick={() => sync.mutate()}>
            Sync from {crm.detail}
          </Button>
        )}
        <Button variant="main" onClick={() => setAdding(true)}>
          Add client
        </Button>
      </PageHead>
      {adding && <AddClient onClose={() => setAdding(false)} />}
      <Problem error={sync.error} />
      {sync.data && (
        <p className="notice" role="status">
          {sync.data.crm}: {sync.data.added} added, {sync.data.updated} updated.
        </p>
      )}
      <Loaded query={query}>
        {(all) => {
          if (all.length === 0) return <Empty>Add a client, or connect your CRM to bring them in.</Empty>;
          const shown = stage ? all.filter((c) => c.stage === stage) : all;
          return (
            <>
              <div className="filters" role="group" aria-label="Filter by stage">
                <button type="button" aria-pressed={stage === ""} onClick={() => setStage("")}>
                  All {all.length}
                </button>
                {STAGES.map((s) => {
                  const n = all.filter((c) => c.stage === s).length;
                  return (
                    n > 0 && (
                      <button key={s} type="button" aria-pressed={stage === s} onClick={() => setStage(s)}>
                        {s} {n}
                      </button>
                    )
                  );
                })}
              </div>
              <div className="scroll table">
                <table className="rows">
                  <thead>
                    <tr>
                      <th>Client</th>
                      <th>Stage</th>
                      <th>Next step</th>
                      <th className="right">Open commitments</th>
                    </tr>
                  </thead>
                  <tbody>
                    {shown.map((c) => (
                      <tr key={c.id}>
                        <td>
                          <Link className="strong" to={`/clients/${c.id}`}>
                            {c.name}
                          </Link>
                          <span className="meta">{[c.industry, c.location].filter(Boolean).join(", ")}</span>
                        </td>
                        <td>
                          <Tag>{c.stage}</Tag>
                        </td>
                        <td>{c.next_step}</td>
                        <td className="right wide-only">{c.open_commitments || ""}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          );
        }}
      </Loaded>
    </>
  );
}

function AddClient({ onClose }: { onClose: () => void }) {
  const navigate = useNavigate();
  const [form, setForm] = useState({ name: "", domain: "", industry: "", location: "" });
  const add = useAct(
    () => api<Client>("/clients", "POST", form),
    (c) => navigate(`/clients/${c.id}`),
  );
  const input = (key: keyof typeof form, label: string, required = false) => (
    <Field label={label}>{(id) => <input id={id} required={required} maxLength={300} value={form[key]} onChange={(e) => setForm({ ...form, [key]: e.target.value })} />}</Field>
  );
  return (
    <Dialog title="Add client" onClose={onClose}>
      <form
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          add.mutate();
        }}
      >
        {input("name", "Name", true)}
        {input("domain", "Website")}
        <div className="pair">
          {input("industry", "What they do")}
          {input("location", "Location")}
        </div>
        <Problem error={add.error} />
        <div className="actions">
          <Button variant="main" type="submit" busy={add.isPending}>
            Add client
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

// ── One client ───────────────────────────────────────────────────────────────

type ClientDetail = Client & {
  contacts: Contact[];
  activity: Activity[];
  commitments: Commitment[];
  projects: Project[];
  decisions: Decision[];
  reports: ReportRow[];
  drafts: Draft[];
  crm_connected: boolean;
};

export function ClientPage() {
  const { id } = useParams();
  const query = useQuery({ queryKey: ["client", id], queryFn: () => api<ClientDetail>(`/clients/${id}`) });
  const save = useAct((change: Partial<Client>) => api(`/clients/${id}`, "PATCH", change));
  const [dialog, setDialog] = useState<"project" | "contact" | "crm">();
  return (
    <Loaded query={query}>
      {(c) => (
        <>
          <PageHead title={c.name} lede={[c.industry, c.location, c.domain].filter(Boolean).join(" · ")}>
            <Link className="button plain" to={`/research?client=${c.id}`}>
              Research
            </Link>
            <Link className="button plain" to={`/drafts?client=${c.id}`}>
              Draft email
            </Link>
          </PageHead>
          {dialog === "project" && <AddProject clientId={c.id} onClose={() => setDialog(undefined)} />}
          {dialog === "contact" && <AddContact clientId={c.id} onClose={() => setDialog(undefined)} />}
          {dialog === "crm" && <AddCrmNote client={c} onClose={() => setDialog(undefined)} />}
          <div className="facts">
            <Field label="Stage">
              {(fid) => (
                <select id={fid} value={c.stage} onChange={(e) => save.mutate({ stage: e.target.value as Stage })}>
                  {STAGES.map((s) => (
                    <option key={s} value={s}>
                      {s.charAt(0).toUpperCase() + s.slice(1)}
                    </option>
                  ))}
                </select>
              )}
            </Field>
            <SaveOnBlur label="Next step" value={c.next_step} onSave={(next_step) => save.mutate({ next_step })} />
            <SaveOnBlur label="Summary" value={c.summary} onSave={(summary) => save.mutate({ summary })} />
          </div>
          <Problem error={save.error} />
          <div className="columns wide-left">
            <section aria-labelledby="activity-title">
              <h2 id="activity-title">History</h2>
              <AddNote clientId={c.id} />
              <ol className="activity">
                {c.activity.map((a) => (
                  <li key={a.id}>
                    <p className="meta">
                      {formatDate(a.created_at)} · {a.author}
                    </p>
                    <p>{a.kind === "report" && a.ref_id ? <Link to={`/reports/${a.ref_id}`}>{a.body}</Link> : a.body}</p>
                  </li>
                ))}
              </ol>
              {c.activity.length === 0 && <Empty>Notes, emails, and reports for this client will collect here.</Empty>}
            </section>
            <div>
              <section aria-labelledby="c-title">
                <h2 id="c-title">Commitments</h2>
                {c.commitments.length ? <CommitmentList items={c.commitments} /> : <Empty>None open.</Empty>}
              </section>
              {c.decisions.length > 0 && (
                <section aria-labelledby="d-title">
                  <h2 id="d-title">Decisions</h2>
                  <DecisionList items={c.decisions} showClient={false} />
                </section>
              )}
              <section aria-labelledby="p-title">
                <h2 id="p-title">People</h2>
                <ul className="lines">
                  {c.contacts.map((p) => (
                    <li key={p.id}>
                      <span>
                        {p.name}
                        <span className="meta">{p.title}</span>
                      </span>
                      <a className="aside" href={`mailto:${p.email}`}>
                        {p.email}
                      </a>
                    </li>
                  ))}
                </ul>
                <Button variant="quiet" onClick={() => setDialog("contact")}>
                  Add person
                </Button>
              </section>
              {c.crm_connected && (
                <section aria-labelledby="crm-title">
                  <h2 id="crm-title">{c.crm_source}</h2>
                  <Button onClick={() => setDialog("crm")}>Add a note to {c.crm_source}</Button>
                </section>
              )}
            </div>
          </div>
          <section aria-labelledby="pr-title">
            <h2 id="pr-title">Projects</h2>
            {c.projects.length > 0 && <ProjectTable items={c.projects} showClient={false} />}
            <Button variant="quiet" onClick={() => setDialog("project")}>
              Add project
            </Button>
          </section>
        </>
      )}
    </Loaded>
  );
}

function SaveOnBlur({ label, value, onSave }: { label: string; value: string; onSave: (value: string) => void }) {
  return (
    <Field label={label}>
      {(id) => <textarea key={value} id={id} rows={2} defaultValue={value} onBlur={(e) => e.target.value.trim() !== value && onSave(e.target.value)} />}
    </Field>
  );
}

function AddNote({ clientId }: { clientId: string }) {
  const [body, setBody] = useState("");
  const add = useAct(
    () => api<{ suggested: number; warning: string }>(`/clients/${clientId}/notes`, "POST", { body }),
    () => setBody(""),
  );
  return (
    <form
      className="note"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        add.mutate();
      }}
    >
      <Field label="Add a note" hint="Promises in your note are picked out for you to confirm.">
        {(id) => <textarea id={id} rows={3} required value={body} onChange={(e) => setBody(e.target.value)} />}
      </Field>
      <Button type="submit" busy={add.isPending}>
        Save note
      </Button>
      <Problem error={add.error} />
      {add.data && (
        <p className="notice" role="status">
          Note saved. {add.data.warning || (add.data.suggested ? `${add.data.suggested} possible ${add.data.suggested === 1 ? "commitment" : "commitments"} to confirm.` : "No commitments found in it.")}
        </p>
      )}
    </form>
  );
}

function AddProject({ clientId, onClose }: { clientId: string; onClose: () => void }) {
  const [form, setForm] = useState({ name: "", goal: "", next_step: "", due_on: "" });
  const add = useAct(() => api("/projects", "POST", { ...form, client_id: clientId, due_on: form.due_on || null }), onClose);
  const set = (key: keyof typeof form) => (e: { target: { value: string } }) => setForm({ ...form, [key]: e.target.value });
  return (
    <Dialog title="Add project" onClose={onClose}>
      <form
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          add.mutate();
        }}
      >
        <Field label="Name">{(id) => <input id={id} required maxLength={300} value={form.name} onChange={set("name")} />}</Field>
        <Field label="What it should achieve">{(id) => <textarea id={id} rows={2} value={form.goal} onChange={set("goal")} />}</Field>
        <Field label="Next step">{(id) => <input id={id} value={form.next_step} onChange={set("next_step")} />}</Field>
        <Field label="Due">{(id) => <input id={id} type="date" value={form.due_on} onChange={set("due_on")} />}</Field>
        <Problem error={add.error} />
        <div className="actions">
          <Button variant="main" type="submit" busy={add.isPending}>
            Add project
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

function AddContact({ clientId, onClose }: { clientId: string; onClose: () => void }) {
  const [form, setForm] = useState({ name: "", email: "", title: "" });
  const add = useAct(() => api(`/clients/${clientId}/contacts`, "POST", form), onClose);
  const set = (key: keyof typeof form) => (e: { target: { value: string } }) => setForm({ ...form, [key]: e.target.value });
  return (
    <Dialog title="Add person" onClose={onClose}>
      <form
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          add.mutate();
        }}
      >
        <Field label="Name">{(id) => <input id={id} required maxLength={300} value={form.name} onChange={set("name")} />}</Field>
        <Field label="Email">{(id) => <input id={id} type="email" value={form.email} onChange={set("email")} />}</Field>
        <Field label="Job title">{(id) => <input id={id} value={form.title} onChange={set("title")} />}</Field>
        <Problem error={add.error} />
        <div className="actions">
          <Button variant="main" type="submit" busy={add.isPending}>
            Add person
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

function AddCrmNote({ client, onClose }: { client: ClientDetail; onClose: () => void }) {
  const [body, setBody] = useState("");
  const add = useAct(() => api(`/clients/${client.id}/crm-note`, "POST", { body }), onClose);
  return (
    <Dialog title={`Add a note to ${client.crm_source}`} onClose={onClose}>
      <form
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          add.mutate();
        }}
      >
        <Field label="Note" hint={`Everyone with access to ${client.name} in ${client.crm_source} will see it.`}>
          {(id) => <textarea id={id} rows={5} required value={body} onChange={(e) => setBody(e.target.value)} />}
        </Field>
        <Problem error={add.error} />
        <div className="actions">
          <Button variant="main" type="submit" busy={add.isPending}>
            Add note
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
