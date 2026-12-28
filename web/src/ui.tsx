import { useEffect, useId, useRef, type ButtonHTMLAttributes, type ReactNode } from "react";
import type { UseQueryResult } from "@tanstack/react-query";
import { ApiError, type Block } from "./api";

export function Button({ variant = "plain", busy, children, disabled, ...rest }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "main" | "plain" | "quiet"; busy?: boolean }) {
  return (
    <button type="button" className={`button ${variant}`} disabled={disabled || busy} aria-busy={busy} {...rest}>
      {children}
    </button>
  );
}

export function Tag({ tone = "neutral", children }: { tone?: "neutral" | "wait" | "good" | "bad" | "live"; children: ReactNode }) {
  return <span className={`tag ${tone}`}>{children}</span>;
}

export function Problem({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <p className="problem" role="alert">
      {error instanceof ApiError || error instanceof Error ? error.message : "Something went wrong."}
    </p>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <p className="empty">{children}</p>;
}

/** Grey lines where text will be. They stay hidden for a moment, so a fast answer does not flicker. */
export function Placeholder({ label }: { label: string }) {
  return (
    <div className="skeleton" role="status">
      <span className="visually-hidden">{label}</span>
      <i />
      <i />
      <i />
    </div>
  );
}

/** Renders children once the query has data; otherwise a placeholder, or the error with a way to retry. */
export function Loaded<T>({ query, children }: { query: UseQueryResult<T>; children: (data: T) => ReactNode }) {
  if (query.data !== undefined) return <>{children(query.data)}</>;
  if (query.error)
    return (
      <div className="failed">
        <Problem error={query.error} />
        <Button busy={query.isFetching} onClick={() => void query.refetch()}>
          Try again
        </Button>
      </div>
    );
  return <Placeholder label="Loading" />;
}

export function PageHead({ title, lede, children }: { title: ReactNode; lede?: ReactNode; children?: ReactNode }) {
  return (
    <header className="page-head">
      <div>
        <h1>{title}</h1>
        {lede && <p className="lede">{lede}</p>}
      </div>
      {children && <div className="actions">{children}</div>}
    </header>
  );
}

export function Field({ label, hint, children }: { label: string; hint?: ReactNode; children: (id: string) => ReactNode }) {
  const id = useId();
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      {children(id)}
      {hint && <p className="hint">{hint}</p>}
    </div>
  );
}

export function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleId = useId();
  useEffect(() => {
    const dialog = ref.current;
    if (dialog && !dialog.open) dialog.showModal();
  }, []);
  return (
    <dialog ref={ref} aria-labelledby={titleId} onClose={onClose}>
      <h2 id={titleId}>{title}</h2>
      {children}
    </dialog>
  );
}

// ── Report content ───────────────────────────────────────────────────────────

const inline = (nodes: Block[]) => nodes.map((n, i) => <Node key={i} node={n} />);

function Node({ node: n }: { node: Block }): ReactNode {
  switch (n.type) {
    case "text":
      return n.text;
    case "codespan":
      return <code>{n.text}</code>;
    case "code":
      return <pre>{n.text}</pre>;
    case "break":
      return <br />;
    case "rule":
      return <hr />;
    case "strong":
      return <strong>{inline(n.children)}</strong>;
    case "emph":
      return <em>{inline(n.children)}</em>;
    case "strike":
      return <s>{inline(n.children)}</s>;
    case "paragraph":
      return <p>{inline(n.children)}</p>;
    case "quote":
      return <blockquote>{inline(n.children)}</blockquote>;
    case "link":
      // A citation, linked by the server to its place in the source list beside the text.
      if (n.href.startsWith("#"))
        return (
          <a className="cite" href={n.href} aria-label={`Source ${n.href.replace("#source-", "")}`}>
            {inline(n.children)}
          </a>
        );
      return n.href ? (
        <a href={n.href} target="_blank" rel="noreferrer">
          {inline(n.children)}
        </a>
      ) : (
        inline(n.children)
      );
    case "heading": {
      const Heading = n.level <= 2 ? "h2" : "h3";
      return <Heading>{inline(n.children)}</Heading>;
    }
    case "list": {
      const items = n.items.map((item, i) => <li key={i}>{inline(item)}</li>);
      return n.ordered ? <ol start={n.start}>{items}</ol> : <ul>{items}</ul>;
    }
    case "table":
      return (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {n.head.map((cell, i) => (
                  <th key={i} className={n.align[i]}>
                    {inline(cell)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {n.rows.map((row, r) => (
                <tr key={r}>
                  {row.map((cell, i) => (
                    <td key={i} className={n.align[i]}>
                      {inline(cell)}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
  }
}

export function ReportBody({ blocks }: { blocks: Block[] }) {
  return <article className="report-body">{inline(blocks)}</article>;
}
