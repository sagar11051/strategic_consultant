import { useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link, useNavigate, useParams } from "react-router";
import { api, formatDate, formatTime, useAct, type Order, type OrderField } from "../api";
import { Button, Dialog, Empty, Field, Loaded, PageHead, Problem, Tag } from "../ui";

type OrdersData = { orders: Order[]; fields: OrderField[]; destination: string | null };

const STATUS: Record<Order["status"], [tone: "wait" | "good" | "bad" | "neutral" | "live", label: string]> = {
  needs_review: ["wait", "Check"],
  ready: ["wait", "Ready to accept"],
  accepted: ["good", "Accepted"],
  delivering: ["live", "Sending"],
  delivered: ["good", "Sent on"],
  delivery_failed: ["bad", "Not delivered"],
  rejected: ["neutral", "Rejected"],
};
const OPEN = new Set<Order["status"]>(["needs_review", "ready", "delivery_failed"]);

export function Orders() {
  const { id } = useParams();
  const query = useQuery({ queryKey: ["orders"], queryFn: () => api<OrdersData>("/orders") });
  const [adding, setAdding] = useState(false);
  return (
    <>
      <PageHead title="Orders" lede="Booking emails, read and checked before they reach the transport system.">
        <a className="button plain" href="/api/orders/export">
          Export accepted
        </a>
        <Button variant="main" onClick={() => setAdding(true)}>
          Add booking
        </Button>
      </PageHead>
      {adding && <AddOrder onClose={() => setAdding(false)} />}
      <Loaded query={query}>
        {(d) => {
          const sorted = [...d.orders].sort((a, b) => Number(OPEN.has(b.status)) - Number(OPEN.has(a.status)));
          const selected = d.orders.find((o) => o.id === id) ?? sorted[0];
          if (!selected) return <Empty>Paste a booking email, or upload the .eml or PDF, to see it read and checked.</Empty>;
          return (
            <div className="split">
              <ul className="picker" aria-label="Orders">
                {sorted.map((o) => (
                  <li key={o.id}>
                    <Link to={`/orders/${o.id}`} aria-current={o.id === selected.id ? "true" : undefined}>
                      <span className="title">{o.source_name}</span>
                      <span className="meta">
                        {o.fields.customer?.value || "Unknown customer"} · {formatDate(o.created_at)}, {formatTime(o.created_at)}
                      </span>
                      <Tag tone={STATUS[o.status][0]}>{STATUS[o.status][1]}</Tag>
                    </Link>
                  </li>
                ))}
              </ul>
              <OrderDetail key={selected.id} order={selected} fields={d.fields} destination={d.destination} />
            </div>
          );
        }}
      </Loaded>
    </>
  );
}

/** Split the email into runs, marking the words each field was read from. */
function mark(text: string, fields: Order["fields"]): { text: string; field?: string }[] {
  const lower = text.toLowerCase();
  const spans: { start: number; end: number; field: string }[] = [];
  for (const [field, { quote }] of Object.entries(fields)) {
    if (!quote) continue;
    let start = lower.indexOf(quote.toLowerCase());
    while (start !== -1 && spans.some((s) => start < s.end && start + quote.length > s.start)) {
      start = lower.indexOf(quote.toLowerCase(), start + 1);
    }
    if (start !== -1) spans.push({ start, end: start + quote.length, field });
  }
  spans.sort((a, b) => a.start - b.start);
  const parts: { text: string; field?: string }[] = [];
  let at = 0;
  for (const s of spans) {
    if (s.start > at) parts.push({ text: text.slice(at, s.start) });
    parts.push({ text: text.slice(s.start, s.end), field: s.field });
    at = s.end;
  }
  parts.push({ text: text.slice(at) });
  return parts;
}

function OrderDetail({ order, fields, destination }: { order: Order; fields: OrderField[]; destination: string | null }) {
  const navigate = useNavigate();
  const saved = useMemo(() => Object.fromEntries(fields.map((f) => [f.name, order.fields[f.name]?.value ?? ""])), [order, fields]);
  const [values, setValues] = useState(saved);
  const [active, setActive] = useState<string>();
  useEffect(() => setValues(saved), [saved]);

  const changed = Object.fromEntries(Object.entries(values).filter(([k, v]) => v !== saved[k]));
  const dirty = Object.keys(changed).length > 0;
  const editable = order.status === "needs_review" || order.status === "ready";
  const recheck = useAct(() => api(`/orders/${order.id}`, "PATCH", { values: changed }));
  // Stay on this order, so its result is visible.
  const stay = () => void navigate(`/orders/${order.id}`, { replace: true });
  const accept = useAct(() => api(`/orders/${order.id}/accept`, "POST"), stay);
  const reject = useAct(() => api(`/orders/${order.id}/reject`, "POST"), stay);
  const blocks = order.issues.filter((i) => i.level === "block").length;

  return (
    <div className="order">
      <section aria-labelledby="fields-title">
        <h2 id="fields-title">{order.source_name}</h2>
        <p className="lede">
          {!OPEN.has(order.status)
            ? `${STATUS[order.status][1]}${order.decided_by ? ` by ${order.decided_by}` : ""}. ${order.delivery_note}`
            : order.status === "delivery_failed"
              ? order.delivery_note
              : blocks
                ? `${blocks} ${blocks === 1 ? "field needs" : "fields need"} fixing before this can be accepted.`
                : order.issues.length
                  ? "Nothing is blocking this order. Look at the marked fields, then accept it."
                  : "Every check passed."}
        </p>
        <form
          onSubmit={(e: FormEvent) => {
            e.preventDefault();
            recheck.mutate();
          }}
        >
          <dl className="order-fields">
            {fields.map((f) => {
              const issues = order.issues.filter((i) => i.field === f.name);
              const level = issues.some((i) => i.level === "block") ? "block" : issues.length ? "check" : "";
              return (
                <div key={f.name} className={level} onMouseEnter={() => setActive(f.name)} onMouseLeave={() => setActive(undefined)}>
                  <dt>
                    <label htmlFor={f.name}>{f.label}</label>
                  </dt>
                  <dd>
                    <input
                      id={f.name}
                      value={values[f.name] ?? ""}
                      readOnly={!editable}
                      placeholder={f.required ? "Missing" : "Not stated"}
                      aria-describedby={issues.length ? `${f.name}-issue` : undefined}
                      aria-invalid={level === "block"}
                      onFocus={() => setActive(f.name)}
                      onBlur={() => setActive(undefined)}
                      onChange={(e) => setValues({ ...values, [f.name]: e.target.value })}
                    />
                    {issues.length > 0 && (
                      <p id={`${f.name}-issue`} className="issue">
                        {issues.map((i) => i.message).join(" ")}
                      </p>
                    )}
                    {order.corrected.includes(f.name) && <p className="hint">Changed by hand</p>}
                  </dd>
                </div>
              );
            })}
          </dl>
          <Problem error={recheck.error ?? accept.error ?? reject.error} />
          {OPEN.has(order.status) && (
            <div className="actions">
              {dirty ? (
                <Button variant="main" type="submit" busy={recheck.isPending}>
                  Check again
                </Button>
              ) : (
                <Button variant="main" busy={accept.isPending} disabled={order.blocked} onClick={() => accept.mutate()}>
                  {order.status === "delivery_failed" ? "Try again" : destination ? "Accept and send on" : "Accept"}
                </Button>
              )}
              <Button variant="quiet" busy={reject.isPending} onClick={() => reject.mutate()}>
                Reject
              </Button>
            </div>
          )}
        </form>
      </section>
      <section className="source" aria-labelledby="source-title">
        <h3 id="source-title">Original email</h3>
        <pre>
          {mark(order.source_text, order.fields).map((part, i) =>
            part.field ? (
              <mark key={i} className={part.field === active ? "active" : ""}>
                {part.text}
              </mark>
            ) : (
              part.text
            ),
          )}
        </pre>
      </section>
    </div>
  );
}

function AddOrder({ onClose }: { onClose: () => void }) {
  const navigate = useNavigate();
  const [text, setText] = useState("");
  const [file, setFile] = useState<File>();
  const add = useAct(
    () => {
      if (!file) return api<Order>("/orders", "POST", { text });
      const form = new FormData();
      form.append("file", file);
      return api<Order>("/orders/upload", "POST", form);
    },
    (order) => {
      onClose();
      navigate(`/orders/${order.id}`);
    },
  );
  return (
    <Dialog title="Add booking" onClose={onClose}>
      <form
        onSubmit={(e: FormEvent) => {
          e.preventDefault();
          add.mutate();
        }}
      >
        <Field label="Booking email">
          {(id) => <textarea id={id} rows={10} minLength={20} required={!file} disabled={!!file} value={text} onChange={(e) => setText(e.target.value)} />}
        </Field>
        <Field label="Or upload a file" hint="An .eml, .pdf, or .txt file, up to 10 MB">
          {(id) => <input id={id} type="file" accept=".eml,.pdf,.txt" onChange={(e) => setFile(e.target.files?.[0])} />}
        </Field>
        <Problem error={add.error} />
        <div className="actions">
          <Button variant="main" type="submit" busy={add.isPending}>
            {add.isPending ? "Reading" : "Read booking"}
          </Button>
          <Button variant="quiet" onClick={onClose}>
            Cancel
          </Button>
        </div>
      </form>
    </Dialog>
  );
}
