import { useMutation, useQueryClient } from "@tanstack/react-query";

// ── Shapes returned by the server (server/routes.py) ─────────────────────────

export type Session = {
  user: { name: string; email: string; role: string; company: string } | null;
  demo: boolean;
};

export type Stage = "lead" | "contacted" | "proposal" | "pilot" | "active" | "paused" | "closed";
export const STAGES: Stage[] = ["lead", "contacted", "proposal", "pilot", "active", "paused", "closed"];

export type Client = {
  id: string;
  name: string;
  domain: string;
  industry: string;
  location: string;
  stage: Stage;
  summary: string;
  next_step: string;
  crm_source: string | null;
  updated_at: string;
};
export type Contact = { id: string; name: string; email: string; title: string };
export type Activity = { id: string; kind: string; body: string; ref_id: string | null; author: string; created_at: string };

export type Commitment = {
  id: string;
  client_id: string | null;
  client_name: string;
  statement: string;
  owner: "us" | "them";
  owner_name: string;
  due_on: string | null;
  status: "suggested" | "open" | "done" | "dropped";
  quote: string;
  created_at: string;
};

export type Project = {
  id: string;
  client_id: string;
  client_name: string;
  name: string;
  status: "proposed" | "active" | "paused" | "done";
  goal: string;
  next_step: string;
  due_on: string | null;
};

export type Decision = {
  id: string;
  client_id: string | null;
  client_name: string;
  statement: string;
  reason: string;
  decided_by: string;
  decided_on: string;
  review_on: string | null;
  status: "standing" | "replaced";
};

/** Where an answer or a report got something. `href` is empty when there is nothing to open. */
export type SourceLink = { name: string; kind: string; href: string; updated_at: string | null };

export type RecordKind = "client" | "project" | "decision" | "commitment" | "note" | "order" | "report" | "document";
export type QuestionRow = { id: string; question: string; author: string; created_at: string };
export type Answered = QuestionRow & {
  found: boolean;
  answer: string;
  points: { text: string; sources: number[] }[];
  missing: string;
  unsupported: number;
  note: string;
  read: number;
  of: number;
  sources: { kind: RecordKind; id: string; title: string; text: string; link: string; client: string; updated_at: string | null; changed: boolean }[];
};

export type ReportRow = {
  id: string;
  client_id: string | null;
  client_name: string;
  title: string;
  summary: string;
  tags: string[];
  author: string;
  created_at: string;
};

export type Draft = {
  id: string;
  client_id: string | null;
  client_name: string;
  to_email: string;
  subject: string;
  body: string;
  goal: string;
  status: "draft" | "approved" | "sending" | "sent";
  approved_by: string;
  sent_at: string | null;
  created_at: string;
};

export type Issue = { field: string; level: "block" | "check"; message: string };
export type Order = {
  id: string;
  source_name: string;
  source_text: string;
  fields: Record<string, { value: string; quote: string }>;
  issues: Issue[];
  corrected: string[];
  status: "needs_review" | "ready" | "accepted" | "delivering" | "delivered" | "delivery_failed" | "rejected";
  blocked: boolean;
  decided_by: string;
  delivery_note: string;
  created_at: string;
};
export type OrderField = { name: string; label: string; required: boolean };

export type RunStatus = "running" | "awaiting_review" | "completed" | "cancelled" | "failed";
export type RunRow = {
  id: string;
  client_id: string | null;
  client_name: string;
  query: string;
  status: RunStatus;
  phase: string;
  error: string;
  report_id: string | null;
  created_at: string;
  updated_at: string;
};

export type Source = "company_db" | "web" | "crm" | "apps";
export type Task = { task_id: string; question: string; data_sources: Source[]; priority: "high" | "medium" | "low" };
export type Finding = {
  question: string;
  answer: string;
  evidence: string[];
  sources: string[];
  confidence: "high" | "medium" | "low";
  gaps: string;
};
/** `concern` is what the reviewer still disputes after the section was corrected once. */
export type Section = { title: string; content: string; order: number; concern?: string };

export type Gate =
  | {
      kind: "plan";
      research_tasks: Task[];
      outline: { title: string; objective: string; background: string; expected_deliverable: string; frameworks: string[] };
    }
  | {
      kind: "discoveries";
      discoveries: {
        summary: string;
        key_discoveries: string[];
        open_questions: string[];
        intelligent_follow_ups: string[];
      };
      findings: Record<string, Finding>;
    }
  | { kind: "report"; title: string; blocks: Block[]; report_sections: Record<string, Section> };

export type RunEvent = { id: number; kind: "step" | "person" | "error"; title: string; detail: string; created_at: string };
export type Run = RunRow & { gate: Gate | null; events: RunEvent[]; sources?: SourceLink[] };

/** Report content, already parsed by the server (reports/blocks.py). */
export type Block =
  | { type: "text" | "codespan" | "code"; text: string }
  | { type: "break" | "rule" }
  | { type: "strong" | "emph" | "strike" | "paragraph" | "quote"; children: Block[] }
  | { type: "link"; href: string; children: Block[] }
  | { type: "heading"; level: number; children: Block[] }
  | { type: "list"; ordered: boolean; start: number; items: Block[][] }
  | { type: "table"; align: string[]; head: Block[][]; rows: Block[][][] };

// ── Requests ─────────────────────────────────────────────────────────────────

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export async function api<T = void>(path: string, method = "GET", body?: unknown): Promise<T> {
  const form = body instanceof FormData;
  let response: Response;
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body && !form ? { "Content-Type": "application/json" } : undefined,
      body: form ? body : body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw new ApiError(0, "The server cannot be reached. Check that it is running.");
  }
  // Signed out elsewhere, or the session ended: show the sign-in page.
  if (response.status === 401 && path !== "/login") window.location.reload();
  if (!response.ok) {
    const detail = await response.json().then((d) => d.detail, () => null);
    const message = typeof detail === "string" ? detail : Array.isArray(detail) ? "Check the highlighted values and try again." : null;
    throw new ApiError(response.status, message ?? `Something went wrong (error ${response.status}).`);
  }
  const text = await response.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

/** A write that refreshes everything on screen afterwards. */
export function useAct<V = void, R = unknown>(fn: (input: V) => Promise<R>, onSuccess?: (result: R) => void) {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: fn,
    onSuccess: async (result) => {
      onSuccess?.(result);
      await queries.invalidateQueries();
    },
  });
}

// ── Dates ────────────────────────────────────────────────────────────────────

const dayMonth = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short" });
const time = new Intl.DateTimeFormat("en-GB", { hour: "2-digit", minute: "2-digit" });

export const formatDate = (iso: string) => dayMonth.format(new Date(iso.length === 10 ? `${iso}T00:00` : iso));
export const formatTime = (iso: string) => time.format(new Date(iso));

export function daysUntil(isoDate: string): number {
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  return Math.round((new Date(`${isoDate}T00:00`).getTime() - today.getTime()) / 86_400_000);
}

export function dueLabel(isoDate: string | null): string {
  if (!isoDate) return "No date";
  const days = daysUntil(isoDate);
  if (days < -1) return `${-days} days overdue`;
  if (days === -1) return "Due yesterday";
  if (days === 0) return "Due today";
  if (days === 1) return "Due tomorrow";
  return days < 7 ? `Due in ${days} days` : `Due ${formatDate(isoDate)}`;
}

/** "today", "yesterday", "9 days ago", or a date once it is a while back. */
export function agoLabel(iso: string): string {
  const then = new Date(iso);
  then.setHours(0, 0, 0, 0);
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const days = Math.round((today.getTime() - then.getTime()) / 86_400_000);
  if (days <= 0) return "today";
  if (days === 1) return "yesterday";
  return days <= 60 ? `${days} days ago` : `on ${formatDate(iso)}`;
}
