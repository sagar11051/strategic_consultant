import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams } from "react-router";
import { agoLabel, api, formatDate, type Block, type ReportRow, type SourceLink } from "../api";
import { Empty, Loaded, PageHead, ReportBody } from "../ui";

export function Reports() {
  const query = useQuery({ queryKey: ["reports"], queryFn: () => api<ReportRow[]>("/reports") });
  const [search, setSearch] = useState("");
  return (
    <>
      <PageHead title="Reports" lede="Every report you have approved." />
      <Loaded query={query}>
        {(all) => {
          const words = search.toLowerCase().split(/\s+/).filter(Boolean);
          const shown = all.filter((r) => {
            const text = [r.title, r.summary, r.client_name, ...r.tags].join(" ").toLowerCase();
            return words.every((w) => text.includes(w));
          });
          return all.length === 0 ? (
            <Empty>
              No reports yet. <Link to="/research">Ask a question</Link> to make the first one.
            </Empty>
          ) : (
            <>
              <input className="search" type="search" aria-label="Search reports" placeholder="Search by title, client, or tag" value={search} onChange={(e) => setSearch(e.target.value)} />
              {shown.length === 0 && <Empty>No report matches “{search}”.</Empty>}
              <ul className="report-list">
                {shown.map((r) => (
                  <li key={r.id}>
                    <div>
                      <h2>
                        <Link to={`/reports/${r.id}`}>{r.title}</Link>
                      </h2>
                      <p>{r.summary}</p>
                      <p className="meta">
                        {[r.client_name, r.author, formatDate(r.created_at)].filter(Boolean).join(" · ")}
                      </p>
                    </div>
                    <a className="button plain" href={`/api/reports/${r.id}/pdf`}>
                      Download PDF
                    </a>
                  </li>
                ))}
              </ul>
            </>
          );
        }}
      </Loaded>
    </>
  );
}

export function ReportPage() {
  const { id } = useParams();
  const query = useQuery({ queryKey: ["report", id], queryFn: () => api<ReportRow & { blocks: Block[]; sources: SourceLink[] }>(`/reports/${id}`) });
  return (
    <Loaded query={query}>
      {(r) => (
        <>
          <PageHead title={r.title} lede={[r.client_name, r.author, formatDate(r.created_at)].filter(Boolean).join(" · ")}>
            <Link className="button plain" to={`/drafts?report=${r.id}${r.client_id ? `&client=${r.client_id}` : ""}`}>
              Email about this
            </Link>
            <a className="button plain" href={`/api/reports/${r.id}/markdown`}>
              Markdown
            </a>
            <a className="button main" href={`/api/reports/${r.id}/pdf`}>
              Download PDF
            </a>
          </PageHead>
          <div className="columns report-page">
            <ReportBody blocks={r.blocks} />
            {r.sources.length > 0 && (
              <aside aria-labelledby="sources-title">
                <h2 id="sources-title">Sources</h2>
                <ol className="sources">
                  {r.sources.map((s, i) => (
                    <li key={s.name} id={`source-${i + 1}`}>
                      <span className="number">{i + 1}</span>
                      <div>
                        <p className="title">
                          {!s.href ? (
                            s.name
                          ) : s.href.startsWith("http") ? (
                            <a href={s.href} target="_blank" rel="noreferrer">
                              {s.name}
                            </a>
                          ) : (
                            <Link to={s.href}>{s.name}</Link>
                          )}
                        </p>
                        <p className="meta">
                          {s.kind}
                          {s.updated_at && `, updated ${agoLabel(s.updated_at)}`}
                        </p>
                      </div>
                    </li>
                  ))}
                </ol>
              </aside>
            )}
          </div>
        </>
      )}
    </Loaded>
  );
}
