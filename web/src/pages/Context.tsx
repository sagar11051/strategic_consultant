import { useQuery } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";
import { api, formatDate, formatTime, useAct } from "../api";
import { Button, Loaded, PageHead, Problem } from "../ui";

export type Namespace = "user_profile" | "company_profile" | "user_preferences" | "episodic_memory";
export type Version = { id: number; namespace: Namespace; content: string; reason: string; created_at: string };
export type ContextData = { current: Record<Namespace, string>; history: Version[] };

export const PROFILES: [Namespace, string, string][] = [
  ["user_profile", "You", "Who you are and what you are working on"],
  ["company_profile", "Your company", "What you do, and the words you use for it"],
  ["user_preferences", "How you like things", "Learned from your edits and feedback"],
  ["episodic_memory", "Past work", "Dated notes from earlier research"],
];

export function Context() {
  const query = useQuery({ queryKey: ["context"], queryFn: () => api<ContextData>("/context") });
  return (
    <>
      <PageHead title="What it knows" lede="This shapes every plan, report, and email. Correct anything that is wrong." />
      <Loaded query={query}>
        {(d) => (
          <div className="profiles">
            {PROFILES.map(([ns, title, about]) => (
              <Profile key={ns + d.current[ns]} ns={ns} path="/context" title={title} about={about} text={d.current[ns]} versions={d.history.filter((v) => v.namespace === ns)} />
            ))}
          </div>
        )}
      </Loaded>
    </>
  );
}

export function Profile({ ns, path, title, about, text, versions }: { ns: Namespace; path: string; title: string; about: ReactNode; text: string; versions: Version[] }) {
  const [draft, setDraft] = useState(text);
  const save = useAct((content: string) => api(`${path}/${ns}`, "PUT", { content }));
  const earlier = versions.filter((v) => v.content !== text);
  return (
    <section aria-labelledby={ns}>
      <h2 id={ns}>{title}</h2>
      <p className="meta">{about}</p>
      <textarea aria-labelledby={ns} rows={8} value={draft} onChange={(e) => setDraft(e.target.value)} />
      <Problem error={save.error} />
      {draft !== text && (
        <div className="actions">
          <Button variant="main" busy={save.isPending} onClick={() => save.mutate(draft)}>
            Save
          </Button>
          <Button variant="quiet" onClick={() => setDraft(text)}>
            Undo
          </Button>
        </div>
      )}
      <details hidden={earlier.length === 0}>
        <summary>Earlier versions ({earlier.length})</summary>
        <ul className="versions">
          {earlier.map((v) => (
            <li key={v.id}>
              <p className="meta">
                {formatDate(v.created_at)}, {formatTime(v.created_at)} · {v.reason}
              </p>
              <pre>{v.content}</pre>
              <Button variant="quiet" busy={save.isPending} onClick={() => save.mutate(v.content)}>
                Restore this version
              </Button>
            </li>
          ))}
        </ul>
      </details>
    </section>
  );
}
