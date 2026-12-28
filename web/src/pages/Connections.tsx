import { useQuery } from "@tanstack/react-query";
import { api } from "../api";
import { Loaded, PageHead, Tag } from "../ui";

type Connection = { name: string; use: string; connected: boolean; simulated: boolean; detail: string; needs: string[] };

export function Connections() {
  const query = useQuery({ queryKey: ["connections"], queryFn: () => api<Connection[]>("/connections") });
  return (
    <>
      <PageHead title="Connections" lede="The systems this workspace reads from and writes to. Keys are set on the server and never shown here." />
      <Loaded query={query}>
        {(all) => (
          <>
          {all.some((c) => c.simulated) && (
            <p className="notice">
              <strong>This is the demo.</strong> The connections marked “Simulated” are stand-ins that run on this computer with sample data. No outside system is read or written.
            </p>
          )}
          <ul className="connections">
            {all.map((c) => (
              <li key={c.name}>
                <div>
                  <h2>{c.name}</h2>
                  <p>{c.use}</p>
                </div>
                <div>
                  {c.simulated ? <Tag tone="live">Simulated</Tag> : <Tag tone={c.connected ? "good" : "neutral"}>{c.connected ? "Connected" : "Not connected"}</Tag>}
                  <p className="meta">{c.connected ? c.detail : <>Set {c.needs.join(", ")}</>}</p>
                </div>
              </li>
            ))}
          </ul>
          </>
        )}
      </Loaded>
    </>
  );
}
