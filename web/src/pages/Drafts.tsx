import { useQuery } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";
import { api, formatDate, useAct, type Client, type Draft, type ReportRow } from "../api";
import { Button, Dialog, Empty, Field, Loaded, PageHead, Problem, Tag } from "../ui";

const STATUS: Record<Draft["status"], [tone: "wait" | "good" | "live", label: string]> = {
  draft: ["wait", "Check"],
  approved: ["good", "Approved"],
  sending: ["live", "Sending"],
  sent: ["good", "Sent"],
};

export function Drafts() {
  const { id } = useParams();
  const [params, setParams] = useSearchParams();
  const query = useQuery({ queryKey: ["drafts"], queryFn: () => api<Draft[]>("/drafts") });
  const [adding, setAdding] = useState(params.has("client") || params.has("report"));
  const close = () => {
    setAdding(false);
    setParams({}, { replace: true });
  };
  return (
    <>
      <PageHead title="Emails" lede="Drafted from what is known about the client. You edit, approve, and send.">
        <Button variant="main" onClick={() => setAdding(true)}>
          Draft email
        </Button>
      </PageHead>
      {adding && <NewDraft clientId={params.get("client") ?? ""} reportId={params.get("report") ?? ""} onClose={close} />}
      <Loaded query={query}>
        {(all) => {
          const selected = all.find((d) => d.id === id) ?? all[0];
          if (!selected) return <Empty>Say who you are writing to and why, and a draft will appear here.</Empty>;
          return (
            <div className="split">
              <ul className="picker" aria-label="Emails">
                {all.map((d) => (
                  <li key={d.id}>
                    <Link to={`/drafts/${d.id}`} aria-current={d.id === selected.id ? "true" : undefined}>
                      <span className="title">{d.subject || "No subject"}</span>
                      <span className="meta">
                        {d.client_name} · {formatDate(d.created_at)}
                      </span>
                      <Tag tone={STATUS[d.status][0]}>{STATUS[d.status][1]}</Tag>
                    </Link>
                  </li>
                ))}
              </ul>
              <Editor key={selected.id} draft={selected} />
            </div>
          );
        }}
      </Loaded>
    </>
  );
}

function Editor({ draft }: { draft: Draft }) {
  const connections = useQuery({ queryKey: ["connections"], queryFn: () => api<{ name: string; connected: boolean }[]>("/connections") });
  const canSend = connections.data?.some((c) => c.name === "Email" && c.connected);
  const [form, setForm] = useState({ to_email: draft.to_email, subject: draft.subject, body: draft.body });
  const dirty = form.to_email !== draft.to_email || form.subject !== draft.subject || form.body !== draft.body;
  const locked = draft.status === "sent" || draft.status === "sending";
  const save = () => api(`/drafts/${draft.id}`, "PATCH", form);
  const act = useAct(async (step: "save" | "approve" | "send" | "mark-sent") => {
    if (step === "save") return save();
    if (step === "approve" && dirty) await save();
    return api(`/drafts/${draft.id}/${step}`, "POST");
  });
  const set = (key: keyof typeof form) => (e: { target: { value: string } }) => setForm({ ...form, [key]: e.target.value });
  return (
    <form
      className="editor"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        act.mutate("save");
      }}
    >
      <Field label="To">{(id) => <input id={id} type="email" readOnly={locked} value={form.to_email} onChange={set("to_email")} />}</Field>
      <Field label="Subject">{(id) => <input id={id} readOnly={locked} maxLength={300} value={form.subject} onChange={set("subject")} />}</Field>
      <Field label="Message">{(id) => <textarea id={id} rows={16} readOnly={locked} value={form.body} onChange={set("body")} />}</Field>
      <Problem error={act.error} />
      {draft.status === "sent" ? (
        <p className="notice">Sent{draft.sent_at && ` on ${formatDate(draft.sent_at)}`}. It is in the client's history.</p>
      ) : draft.status === "approved" && !dirty ? (
        <>
          <p className="notice">Approved by {draft.approved_by}. Editing it will take the approval back.</p>
          <div className="actions">
            {canSend && (
              <Button variant="main" busy={act.isPending} onClick={() => act.mutate("send")}>
                Send to {draft.to_email}
              </Button>
            )}
            <a className={`button ${canSend ? "plain" : "main"}`} href={`/api/drafts/${draft.id}/eml`}>
              Open in your mail app
            </a>
            <Button busy={act.isPending} onClick={() => act.mutate("mark-sent")}>
              I have sent it
            </Button>
          </div>
        </>
      ) : (
        <div className="actions">
          <Button variant="main" busy={act.isPending} onClick={() => act.mutate("approve")}>
            Approve
          </Button>
          {dirty && (
            <Button type="submit" busy={act.isPending}>
              Save changes
            </Button>
          )}
        </div>
      )}
    </form>
  );
}

function NewDraft({ clientId, reportId, onClose }: { clientId: string; reportId: string; onClose: () => void }) {
  const navigate = useNavigate();
  const clients = useQuery({ queryKey: ["clients"], queryFn: () => api<Client[]>("/clients") });
  const reports = useQuery({ queryKey: ["reports"], queryFn: () => api<ReportRow[]>("/reports") });
  const [form, setForm] = useState({ client_id: clientId, report_id: reportId, goal: "" });
  const set = (key: keyof typeof form) => (e: { target: { value: string } }) => setForm({ ...form, [key]: e.target.value });
  const create = useAct(
    () => api<{ id: string }>("/drafts", "POST", { ...form, report_id: form.report_id || null }),
    (d) => {
      onClose();
      navigate(`/drafts/${d.id}`);
    },
  );
  return (
    <Dialog title="Draft email" onClose={onClose}>
      <form
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          create.mutate();
        }}
      >
        <Field label="Client">
          {(id) => (
            <select id={id} required value={form.client_id} onChange={set("client_id")}>
              <option value="">Choose a client</option>
              {clients.data?.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          )}
        </Field>
        <Field label="What should it achieve">
          {(id) => <textarea id={id} rows={3} required minLength={4} placeholder="Propose a call about the weekly service" value={form.goal} onChange={set("goal")} />}
        </Field>
        <Field label="Draw on a report">
          {(id) => (
            <select id={id} value={form.report_id} onChange={set("report_id")}>
              <option value="">None</option>
              {reports.data?.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.title}
                </option>
              ))}
            </select>
          )}
        </Field>
        <Problem error={create.error} />
        <div className="actions">
          <Button variant="main" type="submit" busy={create.isPending}>
            {create.isPending ? "Writing" : "Write draft"}
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
