import type { EndEvent, ModelEvent, StartEvent, StudioEvent, ToolEvent } from "./api";

export type VisitState = "running" | "waiting" | "done" | "stopped" | "failed";
/** One time a node ran. An agent that is sent back gets a new visit under the same label. */
export type Visit = { task: string; node: string; state: VisitState; from: number; to: number | null; start?: StartEvent; end?: EndEvent; calls: (ModelEvent | ToolEvent)[] };
export type Picture = { visits: Visit[]; returned: Set<string> };

const time = (e: { at: string }) => new Date(e.at).getTime();

/** What the board looks like after these events. A new question clears it. */
export function pictureOf(events: StudioEvent[]): Picture {
  let visits = new Map<string, Visit>();
  let returned = new Set<string>();
  let last = "";
  const visit = (node: string, task: string, at: number) => {
    let found = visits.get(task);
    if (!found) visits.set(task, (found = { task, node, state: "running", from: at, to: null, calls: [] }));
    return found;
  };
  for (const e of events) {
    switch (e.kind) {
      case "question":
        visits = new Map();
        returned = new Set();
        last = "";
        break;
      case "start": {
        const v = visit(e.node, e.task, time(e));
        // A gate starts again when it is answered, and a cut-off node when the run continues.
        Object.assign(v, { state: "running", to: null, start: e, from: v.state === "running" ? v.from : time(e) });
        if (last) returned.add(`${last}>${e.node}`);
        break;
      }
      case "end":
        Object.assign(visit(e.node, e.task, time(e)), { state: e.error ? "failed" : "done", to: time(e), end: e });
        if (!e.node.endsWith("_subgraph")) last = e.node;
        break;
      case "model":
      case "tool":
        visit(e.node, e.task, time(e)).calls.push(e);
        break;
      case "gate":
        for (const v of visits.values()) if (v.node === e.node && v.state === "running") Object.assign(v, { state: "waiting", to: time(e) });
        break;
      case "stopped":
      case "failed":
        for (const v of visits.values()) if (v.state === "running") Object.assign(v, { state: e.kind, to: time(e) });
        break;
    }
  }
  return { visits: [...visits.values()], returned };
}

/** Agents and writers, one per question or section, newest attempt last. */
export function unitsOf(visits: Visit[]): { label: string; tries: Visit[] }[] {
  const units = new Map<string, Visit[]>();
  for (const v of visits) {
    const label = v.start?.label ?? "";
    units.set(label, [...(units.get(label) ?? []), v]);
  }
  return [...units].map(([label, tries]) => ({ label, tries }));
}

/** Time spent working, without the time spent waiting for a person. */
export function workingTime(events: StudioEvent[], now: number): number {
  let total = 0;
  let since: number | null = null;
  for (const e of events) {
    if (["question", "person", "resumed"].includes(e.kind)) since = time(e);
    else if (["gate", "saved", "ended", "stopped", "failed"].includes(e.kind) && since !== null) {
      total += time(e) - since;
      since = null;
    }
  }
  return total + (since === null ? 0 : Math.max(0, now - since));
}

export function usage(events: StudioEvent[]) {
  const calls = events.filter((e) => e.kind === "model");
  const sum = (key: "read" | "wrote") => calls.reduce((n, e) => n + (e[key] ?? 0), 0);
  return { calls: calls.length, read: sum("read"), wrote: sum("wrote") };
}

export function duration(ms: number): string {
  const s = Math.round(ms / 1000);
  if (ms < 950) return "<1s";
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
}
