import { useState } from "react";
import { formatTime } from "../api";
import { Loaded, Problem } from "../ui";
import { useSavedState, useSteps, type BoardNode, type Step, type StudioRun } from "./api";

const GRAPH: Record<string, string> = { "": "Main graph", research_subgraph: "Research", report_subgraph: "Report" };

/** LangGraph's checkpoints: the whole state as it was saved after every step. */
export function StateView({ run, nodes }: { run: StudioRun; nodes: BoardNode[] }) {
  const steps = useSteps(run.id, run.events.at(-1)?.id ?? 0);
  const [chosen, setChosen] = useState<string | null>(null);
  const label = (name: string) => nodes.find((n) => n.name === name)?.label ?? GRAPH[name] ?? name;
  return (
    <Loaded query={steps}>
      {(all) => {
        const step = all.find((s) => s.id === chosen) ?? all.at(-1);
        return (
          <div className="split state">
            <section>
              <h2>{all.length} saved steps</h2>
              <ol className="picker steps-list">
                {all.toReversed().map((s) => (
                  <li key={s.id}>
                    <button type="button" aria-current={s.id === step?.id ? "true" : undefined} onClick={() => setChosen(s.id)}>
                      <span className="title">{nextLabel(s, label)}</span>
                      <span className="meta">
                        {formatTime(s.at)}, {GRAPH[s.subgraph] ?? s.subgraph}
                      </span>
                    </button>
                  </li>
                ))}
              </ol>
            </section>
            {step && <SavedState run={run} step={step} />}
          </div>
        );
      }}
    </Loaded>
  );
}

function nextLabel(step: Step, label: (name: string) => string): string {
  const [first] = step.next;
  if (!first) return step.subgraph ? `${GRAPH[step.subgraph]} finished` : "Finished";
  return `Before ${label(first)}${step.next.length > 1 ? ` (${step.next.length} at once)` : ""}`;
}

const isEmpty = (v: unknown) => v === "" || v === null || v === false || v === 0 || (typeof v === "object" && Object.keys(v as object).length === 0);

function sizeOf(v: unknown): string {
  if (Array.isArray(v)) return `${v.length} ${v.length === 1 ? "item" : "items"}`;
  if (typeof v === "object" && v) return `${Object.keys(v).length} ${Object.keys(v).length === 1 ? "entry" : "entries"}`;
  if (typeof v === "string" && v.length > 80) return `${v.length.toLocaleString("en-GB")} characters`;
  return String(v);
}

function SavedState({ run, step }: { run: StudioRun; step: Step }) {
  const state = useSavedState(run.id, step);
  if (!state.data) return state.error ? <Problem error={state.error} /> : <p className="loading">Loading</p>;
  const all = Object.entries(state.data).sort(([a], [b]) => Number(step.changed.includes(b)) - Number(step.changed.includes(a)) || a.localeCompare(b));
  const filled = all.filter(([, v]) => !isEmpty(v));
  const empty = all.filter(([, v]) => isEmpty(v)).map(([k]) => k);
  return (
    <section aria-label="State at this step">
      <h2>State at {formatTime(step.at)}</h2>
      <p className="meta">Fields that this step wrote come first.</p>
      <div className="fields">
        {filled.map(([key, value]) => (
          <details key={key} className={step.changed.includes(key) ? "changed" : ""}>
            <summary>
              <code>{key}</code> <span className="meta">{sizeOf(value)}</span>
            </summary>
            <pre>{typeof value === "string" ? value : JSON.stringify(value, null, 2)}</pre>
          </details>
        ))}
      </div>
      {empty.length > 0 && <p className="meta empty-fields">Empty: {empty.join(", ")}</p>}
    </section>
  );
}
