import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router";
import { api } from "../api";
import { Profile, PROFILES, type ContextData, type Namespace } from "../pages/Context";
import { Empty, Loaded, PageHead } from "../ui";
import { useSavedState, useSteps, type MemoryEvent, type Person, type StudioRun } from "./api";

/** What each long-term profile is, in the usual terms for agent memory. */
const KIND: Record<Namespace, string> = {
  user_profile: "Semantic memory",
  company_profile: "Semantic memory",
  user_preferences: "Procedural memory",
  episodic_memory: "Episodic memory",
};

// ── Long-term memory of one person ───────────────────────────────────────────

export function MemoryPage({ person }: { person: Person }) {
  const path = `/profiles/${person.id}/memory`;
  const query = useQuery({ queryKey: ["memory", person.id], queryFn: () => api<ContextData>(path) });
  return (
    <>
      <PageHead title={`What it remembers about ${person.name}`} lede="This is long-term memory. Every run starts by reading it, and changes it when you correct something or finish a report. Edit anything that is wrong." />
      <Loaded query={query}>
        {(d) => (
          <div className="profiles">
            {PROFILES.map(([ns, title, about]) => (
              <Profile
                key={ns + d.current[ns]}
                ns={ns}
                path={path}
                title={title}
                about={
                  <>
                    {KIND[ns]}. {about}.
                  </>
                }
                text={d.current[ns]}
                versions={d.history.filter((v) => v.namespace === ns)}
              />
            ))}
          </div>
        )}
      </Loaded>
    </>
  );
}

// ── Memory of one run ────────────────────────────────────────────────────────

export function RunMemory({ run }: { run: StudioRun }) {
  const steps = useSteps(run.id, run.events.at(-1)?.id ?? 0);
  const state = useSavedState(run.id, steps.data?.at(-1));
  const changes = run.events.filter((e) => e.kind === "memory");
  const messages = state.data?.messages ?? [];
  return (
    <div className="columns memory">
      <section>
        <h2>Short-term</h2>
        <p className="meta">
          This session only: the conversation and the working state, saved after each of {steps.data?.length ?? 0} steps.
        </p>
        {messages.length === 0 && <Empty>Nothing has been said yet.</Empty>}
        <ol className="talk">
          {messages.map((m, i) => (
            <li key={i} className={m.role}>
              <p className="meta">{m.role === "human" ? "You" : "Analyst"}</p>
              <Clipped text={m.content} />
            </li>
          ))}
        </ol>
      </section>
      <section>
        <h2>Long-term</h2>
        <p className="meta">
          Kept between sessions. <Link to="/memory">Read or edit all of it</Link>
        </p>
        {PROFILES.map(([ns, title]) => (
          <LongTerm key={ns} title={title} kind={KIND[ns]} read={state.data?.memory_context?.[ns] ?? ""} changes={changes.filter((c) => c.namespace === ns)} />
        ))}
      </section>
    </div>
  );
}

function Clipped({ text }: { text: string }) {
  if (text.length < 320) return <pre>{text}</pre>;
  return (
    <details>
      <summary>{text.slice(0, 160).trimEnd()}…</summary>
      <pre>{text}</pre>
    </details>
  );
}

function LongTerm({ title, kind, read, changes }: { title: string; kind: string; read: string; changes: MemoryEvent[] }) {
  return (
    <div className="long-term">
      <h3>{title}</h3>
      <p className="meta">
        {kind}. {changes.length ? `This run changed it${changes.length > 1 ? ` ${changes.length} times` : ""}.` : "This run did not change it."}
      </p>
      {changes.length > 0 && <Diff before={changes[0]!.before} after={changes.at(-1)!.after} />}
      {read && (
        <details>
          <summary>What this run read at the start</summary>
          <pre>{read}</pre>
        </details>
      )}
    </div>
  );
}

/** Lines that were taken out and put in. Good enough for short profiles that are edited line by line. */
function Diff({ before, after }: { before: string; after: string }) {
  const lines = (text: string) => text.split("\n").filter((l) => l.trim());
  const was = new Set(lines(before));
  const is = new Set(lines(after));
  return (
    <div className="diff">
      {[...was].filter((l) => !is.has(l)).map((l) => (
        <del key={l}>{l}</del>
      ))}
      {[...is].filter((l) => !was.has(l)).map((l) => (
        <ins key={l}>{l}</ins>
      ))}
    </div>
  );
}
