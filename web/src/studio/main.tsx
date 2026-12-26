import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { StrictMode, useState, type FormEvent } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, NavLink, Route, Routes, useNavigate } from "react-router";
import "@fontsource/barlow/400.css";
import "@fontsource/barlow/500.css";
import "@fontsource/barlow/600.css";
import "@fontsource/barlow-semi-condensed/600.css";
import "@fontsource/libertinus-serif/400.css";
import "@fontsource/libertinus-serif/400-italic.css";
import "@fontsource/libertinus-serif/700.css";
import "../styles.css";
import "./studio.css";
import { api, ApiError, useAct } from "../api";
import { SOURCE_LABEL } from "../pages/Research";
import { Button, Dialog, Empty, Field, Loaded, PageHead, Problem, Tag } from "../ui";
import type { Person, StudioInfo, StudioRow } from "./api";
import { MemoryPage } from "./Memory";
import { RunLink, RunPage, STATUS } from "./Run";

const queries: QueryClient = new QueryClient({
  defaultOptions: { queries: { retry: (count, error) => count < 2 && !(error instanceof ApiError && error.status >= 400 && error.status < 500) } },
});

function App() {
  const info = useQuery({ queryKey: ["studio"], queryFn: () => api<StudioInfo>("/studio") });
  return <Loaded query={info}>{(d) => <Shell info={d} />}</Loaded>;
}

function Shell({ info }: { info: StudioInfo }) {
  const [chosen, setChosen] = useState(() => localStorage.getItem("person"));
  const [adding, setAdding] = useState(false);
  const navigate = useNavigate();
  const person = info.profiles.find((p) => p.id === chosen) ?? info.profiles[0];
  const choose = (id: string) => {
    localStorage.setItem("person", id);
    setChosen(id);
    setAdding(false);
    void navigate("/");
  };
  return (
    <>
      <header className="top">
        <p className="brand">Strategic Consultant Studio</p>
        <nav aria-label="Main">
          <NavLink to="/">Runs</NavLink>
          {person && <NavLink to="/memory">Memory</NavLink>}
        </nav>
        {person && (
          <label className="working-for">
            Working for
            <select value={person.id} onChange={(e) => (e.target.value === "new" ? setAdding(true) : choose(e.target.value))}>
              {info.profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
              <option value="new">Someone new…</option>
            </select>
          </label>
        )}
      </header>
      <main id="main" className="studio">
        {info.demo && <p className="demo-note">Demo. The company and figures are invented and the AI replies are scripted. The graph, the saved state, and the memory are real.</p>}
        {!person ? (
          <section className="first">
            <h1>Who should it work for?</h1>
            <p className="lede">Memory belongs to a person. It starts with this and grows with every run.</p>
            <NewPerson onDone={choose} />
          </section>
        ) : (
          <Routes>
            <Route path="/" element={<Home person={person} info={info} />} />
            <Route path="/runs/:id" element={<RunPage info={info} />} />
            <Route path="/memory" element={<MemoryPage key={person.id} person={person} />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        )}
        {adding && (
          <Dialog title="Who should it work for?" onClose={() => setAdding(false)}>
            <NewPerson onDone={choose} />
          </Dialog>
        )}
      </main>
    </>
  );
}

function NewPerson({ onDone }: { onDone: (id: string) => void }) {
  const [form, setForm] = useState({ name: "", role: "", company: "", about: "" });
  const create = useAct(
    () => api<Person>("/profiles", "POST", form),
    (p) => onDone(p.id),
  );
  const input = (key: keyof typeof form, label: string, required = false) => (
    <Field label={label}>{(id) => <input id={id} required={required} maxLength={200} value={form[key]} onChange={(e) => setForm({ ...form, [key]: e.target.value })} />}</Field>
  );
  return (
    <form
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        create.mutate();
      }}
    >
      {input("name", "Name", true)}
      <div className="pair">
        {input("role", "Role")}
        {input("company", "Company")}
      </div>
      <Field label="What the company does" hint="Optional. It learns more as you work.">
        {(id) => <textarea id={id} rows={3} value={form.about} onChange={(e) => setForm({ ...form, about: e.target.value })} />}
      </Field>
      <Button variant="main" type="submit" busy={create.isPending}>
        Start with this
      </Button>
      <Problem error={create.error} />
    </form>
  );
}

function Home({ person, info }: { person: Person; info: StudioInfo }) {
  const runs = useQuery({
    queryKey: ["runs", person.id],
    queryFn: () => api<{ runs: StudioRow[] }>(`/runs?profile=${person.id}`),
    refetchInterval: (q) => (q.state.data?.runs.some((r) => r.status === "running") ? 2000 : false),
  });
  return (
    <>
      <PageHead title="Ask a question, and watch it being worked out" />
      <Ask person={person} info={info} />
      <section>
        <h2>Earlier runs</h2>
        <Loaded query={runs}>
          {(d) =>
            d.runs.length === 0 ? (
              <Empty>None yet. Every run is saved here with its full state, and can be replayed.</Empty>
            ) : (
              <table className="rows">
                <tbody>
                  {d.runs.map((r) => (
                    <tr key={r.id}>
                      <td>
                        <RunLink {...r} />
                      </td>
                      <td className="right nowrap">
                        <Tag tone={STATUS[r.status][0]}>{STATUS[r.status][1]}</Tag>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )
          }
        </Loaded>
      </section>
    </>
  );
}

function Ask({ person, info }: { person: Person; info: StudioInfo }) {
  const [query, setQuery] = useState(info.demo?.question ?? "");
  const [notes, setNotes] = useState(info.demo?.notes ?? "");
  const navigate = useNavigate();
  const start = useAct(
    () => api<{ id: string }>("/runs", "POST", { profile_id: person.id, query, notes }),
    (r) => navigate(`/runs/${r.id}`),
  );
  const looksIn = info.sources.map((s) => SOURCE_LABEL[s].toLowerCase());
  return (
    <form
      className="ask"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        start.mutate();
      }}
    >
      <Field label="Question">{(id) => <textarea id={id} rows={2} required minLength={8} maxLength={2000} readOnly={!!info.demo} value={query} onChange={(e) => setQuery(e.target.value)} />}</Field>
      <Field label="What it should know" hint="Figures, emails, notes from a call. Every agent can read this.">
        {(id) => <textarea id={id} rows={4} maxLength={20000} readOnly={!!info.demo} value={notes} onChange={(e) => setNotes(e.target.value)} />}
      </Field>
      <div className="ask-foot">
        <p className="meta sources">
          {looksIn.length ? `Agents can look in: ${looksIn.join(", ")}.` : "No document or web search is connected, so agents work from what you write here and from memory. Add TAVILY_API_KEY to .env for web research."}
          <br />
          Model: {info.model}.
        </p>
        <Button variant="main" type="submit" busy={start.isPending}>
          Start the run
        </Button>
      </div>
      <Problem error={start.error} />
    </form>
  );
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queries}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>,
);
