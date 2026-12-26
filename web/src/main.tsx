import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { StrictMode, useEffect } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Navigate, NavLink, Route, Routes, useLocation } from "react-router";
import "@fontsource/barlow/400.css";
import "@fontsource/barlow/500.css";
import "@fontsource/barlow/600.css";
import "@fontsource/barlow-semi-condensed/600.css";
import "@fontsource/libertinus-serif/400.css";
import "@fontsource/libertinus-serif/400-italic.css";
import "@fontsource/libertinus-serif/700.css";
import "./styles.css";
import { api, ApiError, useAct, type Session } from "./api";
import { Loaded } from "./ui";
import { ClientPage, Clients } from "./pages/Clients";
import { Commitments } from "./pages/Commitments";
import { Connections } from "./pages/Connections";
import { Context } from "./pages/Context";
import { Drafts } from "./pages/Drafts";
import { Login } from "./pages/Login";
import { Orders } from "./pages/Orders";
import { ReportPage, Reports } from "./pages/Reports";
import { Research, RunPage } from "./pages/Research";
import { Today, useToday } from "./pages/Today";

const queries: QueryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: (count, error) => count < 2 && !(error instanceof ApiError && error.status >= 400 && error.status < 500) },
  },
});

function App() {
  const session = useQuery({ queryKey: ["session"], queryFn: () => api<Session>("/session") });
  return (
    <Loaded query={session}>
      {(s) => (s.user ? <Shell user={s.user} demo={s.demo} /> : <Login demo={s.demo} />)}
    </Loaded>
  );
}

function Shell({ user, demo }: { user: NonNullable<Session["user"]>; demo: boolean }) {
  const today = useToday();
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
    // On a phone the menu scrolls sideways.
    document.querySelector(".rail a.active")?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [pathname]);
  // A full reload also drops everything held in memory.
  const signOut = useAct(() => api("/logout", "POST"), () => window.location.assign("/"));
  const waiting = today.data && {
    orders: today.data.orders.length,
    research: today.data.waiting_runs.length,
    drafts: today.data.drafts.length,
    commitments: today.data.suggested.length,
  };
  const links: [to: string, label: string, waiting?: number][] = [
    ["/", "Today"],
    ["/orders", "Orders", waiting?.orders],
    ["/clients", "Clients"],
    ["/commitments", "Commitments", waiting?.commitments],
    ["/research", "Research", waiting?.research],
    ["/reports", "Reports"],
    ["/drafts", "Emails", waiting?.drafts],
  ];
  const setup: [to: string, label: string][] = [
    ["/context", "What it knows"],
    ["/connections", "Connections"],
  ];
  return (
    <div className="shell">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <nav className="rail" aria-label="Main">
        <p className="company">{user.company}</p>
        <ul>
          {links.map(([to, label, count]) => (
            <li key={to}>
              <NavLink to={to} end={to === "/"}>
                {label}
                {!!count && (
                  <span className="count" aria-label={`${count} waiting for you`}>
                    {count}
                  </span>
                )}
              </NavLink>
            </li>
          ))}
        </ul>
        <ul className="setup">
          {setup.map(([to, label]) => (
            <li key={to}>
              <NavLink to={to}>{label}</NavLink>
            </li>
          ))}
        </ul>
        <div className="who">
          <p>{user.name}</p>
          <button type="button" onClick={() => signOut.mutate()}>
            Sign out
          </button>
        </div>
      </nav>
      <main id="main">
        {demo && (
          <p className="demo-note">
            Demo workspace. Every company and figure is invented, and the AI replies are scripted.
          </p>
        )}
        <Routes>
          <Route path="/" element={<Today name={user.name} />} />
          <Route path="/orders/:id?" element={<Orders />} />
          <Route path="/clients" element={<Clients />} />
          <Route path="/clients/:id" element={<ClientPage />} />
          <Route path="/commitments" element={<Commitments />} />
          <Route path="/research" element={<Research />} />
          <Route path="/research/:id" element={<RunPage />} />
          <Route path="/reports" element={<Reports />} />
          <Route path="/reports/:id" element={<ReportPage />} />
          <Route path="/drafts/:id?" element={<Drafts />} />
          <Route path="/context" element={<Context />} />
          <Route path="/connections" element={<Connections />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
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
