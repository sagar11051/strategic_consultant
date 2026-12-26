import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api, type Block, type Gate, type Source } from "../api";
import type { Namespace } from "../pages/Context";

// ── Shapes returned by the studio server (studio/app.py) ─────────────────────

export type BoardNode = { name: string; label: string; does: string; kind: "step" | "team" | "gate" };
export type Board = { lanes: { title: string; subgraph: string; nodes: BoardNode[] }[]; loops: [from: string, to: string][] };
export type Person = { id: string; name: string; role: string; company: string };
export type StudioInfo = { board: Board; profiles: Person[]; sources: Source[]; model: string; demo: { question: string; notes: string } | null };

export type Status = "running" | "awaiting_review" | "stopped" | "failed" | "completed" | "cancelled";
export type StudioRow = { id: string; query: string; status: Status; error: string; created_at: string };
export type ReportRow = { id: string; query: string; title: string; summary: string; tags: string[]; created_at: string };
export type Report = ReportRow & { blocks: Block[] };

type Common = { id: number; at: string };
type OnNode = Common & { node: string; task: string };
export type StartEvent = OnNode & { kind: "start"; label?: string; input?: Record<string, unknown> };
export type EndEvent = OnNode & { kind: "end"; title?: string; detail?: string; output?: Record<string, unknown>; error?: string };
export type ModelEvent = OnNode & { kind: "model"; model: string; seconds: number; read?: number; wrote?: number; error?: string };
export type ToolEvent = OnNode & { kind: "tool"; name: string; args: Record<string, unknown>; seconds: number; result?: string; error?: string };
export type MemoryEvent = Common & { kind: "memory"; namespace: Namespace; before: string; after: string; reason: string };
export type GateEvent = Common & { kind: "gate"; node: string; gate: Gate["kind"] };
export type NoteEvent = Common & { kind: "question" | "person" | "resumed" | "saved" | "ended" | "stopped" | "failed"; title: string; detail?: string };
export type StudioEvent = StartEvent | EndEvent | ModelEvent | ToolEvent | MemoryEvent | GateEvent | NoteEvent;

export type StudioRun = StudioRow & { profile_id: string; notes: string; gate: Gate | null; updated_at: string; events: StudioEvent[]; reports: ReportRow[] };
export type Step = { id: string; namespace: string; subgraph: string; at: string; changed: string[]; next: string[] };
export type Message = { role: "human" | "ai" | "tool" | "system"; content: string };
export type State = Record<string, unknown> & { messages?: Message[]; memory_context?: Record<Namespace, string>; session_notes?: string };

// ── Requests ─────────────────────────────────────────────────────────────────

/** The run, asking only for what happened since the last answer. */
export function useRun(id: string) {
  const queries = useQueryClient();
  const queryKey = ["run", id];
  return useQuery({
    queryKey,
    queryFn: async () => {
      const seen = queries.getQueryData<StudioRun>(queryKey)?.events ?? [];
      const run = await api<StudioRun>(`/runs/${id}?after=${seen.at(-1)?.id ?? 0}`);
      return { ...run, events: [...seen, ...run.events] };
    },
    refetchInterval: (q) => (q.state.data?.status === "running" ? 800 : false),
  });
}

/** Every saved step. `last` is the newest event, so this follows a live run. */
export const useSteps = (id: string, last: number) =>
  useQuery({ queryKey: ["steps", id, last], queryFn: () => api<Step[]>(`/runs/${id}/checkpoints`), placeholderData: (old) => old });

export const useSavedState = (id: string, step: Step | undefined) =>
  useQuery({
    queryKey: ["state", id, step?.id],
    queryFn: () => api<State>(`/runs/${id}/state?${new URLSearchParams({ checkpoint: step!.id, namespace: step!.namespace })}`),
    enabled: !!step,
    staleTime: Infinity, // a saved step never changes
    placeholderData: (old) => old,
  });
