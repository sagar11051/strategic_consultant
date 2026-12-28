import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { Brain, FileText, Handshake, LayoutDashboard, Mail, MessageCircleQuestion, Package, Plug, Scale, Search, Users, type LucideIcon } from "lucide-react";
import { StrictMode, useEffect } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Link, Navigate, NavLink, Route, Routes, useLocation } from "react-router";
import "@fontsource-variable/hanken-grotesk/wght.css";
import "@fontsource/libertinus-serif/400.css";
import "@fontsource/libertinus-serif/400-italic.css";
import "@fontsource/libertinus-serif/700.css";
import "./styles.css";
import { api, ApiError, useAct, type Session } from "./api";
import { Loaded } from "./ui";
import { AnswerPage, Ask, QuickAsk } from "./pages/Ask";
import { ClientPage, Clients } from "./pages/Clients";
import { Commitments } from "./pages/Commitments";
import { Connections } from "./pages/Connections";
import { Context } from "./pages/Context";
import { Decisions } from "./pages/Decisions";
import { DocumentPage } from "./pages/Document";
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

type MenuItem = [to: string, label: string, icon: LucideIcon, waiting?: number];

function Menu({ items, last = false }: { items: MenuItem[]; last?: boolean }) {
  return (
    <ul className={last ? "setup" : "group"}>
      {items.map(([to, label, Icon, count]) => (
        <li key={to}>
          <NavLink to={to} end={to === "/"}>
            <Icon aria-hidden size={18} />
            <span>{label}</span>
            {!!count && (
              <span className="count" aria-label={`${count} waiting for you`}>
                {count}
              </span>
            )}
          </NavLink>
        </li>
      ))}
    </ul>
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
    decisions: today.data.next.filter((s) => s.what === "Decision").length,
  };
  const know: MenuItem[] = [
    ["/", "Overview", LayoutDashboard],
    ["/ask", "Ask", MessageCircleQuestion],
    ["/research", "Research", Search, waiting?.research],
    ["/reports", "Reports", FileText],
  ];
  const work: MenuItem[] = [
    ["/orders", "Orders", Package, waiting?.orders],
    ["/clients", "Clients", Users],
    ["/commitments", "Commitments", Handshake, waiting?.commitments],
    ["/decisions", "Decisions", Scale, waiting?.decisions],
    ["/drafts", "Emails", Mail, waiting?.drafts],
  ];
  const setup: MenuItem[] = [
    ["/context", "What it knows", Brain],
    ["/connections", "Connections", Plug],
  ];
  return (
    <div className="shell">
      <a className="skip" href="#main">
        Skip to content
      </a>
      <nav className="rail" aria-label="Main">
        <p className="company">
          <span className="mark" aria-hidden />
          {user.company}
        </p>
        <Menu items={know} />
        <Menu items={work} />
        <Menu items={setup} last />
        <div className="who">
          <p>{user.name}</p>
          <button type="button" onClick={() => signOut.mutate()}>
            Sign out
          </button>
        </div>
      </nav>
      <div className="page">
        <header className="bar">
          {pathname.startsWith("/ask") ? <span className="spacer" /> : <QuickAsk key={pathname} />}
          {demo && (
            <p className="demo-note">
              <strong>Sample data:</strong> invented companies, scripted AI replies. <Link to="/connections">What is simulated</Link>
            </p>
          )}
        </header>
        <main id="main">
        <Routes>
          <Route path="/" element={<Today name={user.name} />} />
          <Route path="/ask" element={<Ask />} />
          <Route path="/ask/:id" element={<AnswerPage />} />
          <Route path="/orders/:id?" element={<Orders />} />
          <Route path="/clients" element={<Clients />} />
          <Route path="/clients/:id" element={<ClientPage />} />
          <Route path="/commitments" element={<Commitments />} />
          <Route path="/decisions" element={<Decisions />} />
          <Route path="/documents/:slug" element={<DocumentPage />} />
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
