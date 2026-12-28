import { Link } from "react-router";
import { formatDate, type Commitment } from "../api";

type Item = { kind: string; text: string; link: string; client_name: string; client_id: string | null; until: string | null };
export type Day = { date: string; items: Item[] };
type Placed = Item & { date: string; from: number; to: number; row: number; open: boolean; late: boolean };

const DAYS = 14;
const weekday = new Intl.DateTimeFormat("en-GB", { weekday: "short" });
const isoDay = (d: Date) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
const OURS = "Your company";

/**
 * One lane per client. The first column holds what is already late, then one column per day. A pickup
 * runs on to its delivery day, and past the edge when that is later than two weeks.
 */
export function Timeline({ days, late, order, held }: { days: Day[]; late: Commitment[]; order: string[]; held: Set<string> }) {
  const start = new Date();
  start.setHours(12, 0, 0, 0);
  const dates = Array.from({ length: DAYS }, (_, n) => {
    const day = new Date(start);
    day.setDate(start.getDate() + n);
    return day;
  });
  const column = new Map(dates.map((d, n) => [isoDay(d), n + 2]));
  const lanes = new Map<string, Placed[]>(order.map((name) => [name, []]));

  const place = (x: Item, date: string, from: number, isLate = false) => {
    const name = x.client_name || OURS;
    const lane = lanes.get(name) ?? [];
    lanes.set(name, lane);
    const end = x.until ? (column.get(x.until) ?? DAYS + 1) : from;
    // Labels need room, so each entry is at least three days wide, and moves left near the edge.
    const to = Math.min(DAYS + 2, Math.max(end + 1, from + (isLate ? 1 : 3)));
    let row = 1;
    while (lane.some((p) => p.row === row && from < p.to && p.from < to)) row += 1;
    lane.push({ ...x, date, from: isLate ? from : Math.min(from, to - 2), to, row, late: isLate, open: !!x.until && !column.has(x.until) });
  };
  for (const c of late) {
    place({ kind: "Late", text: c.statement, link: c.client_id ? `/clients/${c.client_id}` : "/commitments", client_name: c.client_name, client_id: c.client_id, until: null }, c.due_on!, 1, true);
  }
  for (const day of days) for (const x of day.items) place(x, day.date, column.get(day.date) ?? 2);

  return (
    <div className="scroll">
      <div className="timeline">
        <div className="lane dates" aria-hidden>
          <span />
          <span className="late">Late</span>
          {dates.map((d, n) => (
            <span key={n} className={n === 0 ? "now" : undefined}>
              {n === 0 ? "Today" : weekday.format(d)}
              <b>{d.getDate()}</b>
            </span>
          ))}
        </div>
        {[...lanes].map(([name, items]) => (
          <div key={name} className="lane">
            <h3>{name}</h3>
            <ul>
              {dates.map((d, n) => (d.getDay() % 6 === 0 ? <li key={n} aria-hidden className="weekend" style={{ gridColumn: `${n + 2} / ${n + 3}` }} /> : null))}
              {items.length === 0 && <li className="none">Nothing dated</li>}
              {items.map((x) => {
                const stopped = held.has(x.link.replace("/orders/", ""));
                const when = x.late ? `was due ${formatDate(x.date)}` : x.until ? `${formatDate(x.date)} to ${formatDate(x.until)}` : formatDate(x.date);
                return (
                  <li key={x.link + x.kind + x.text} style={{ gridColumn: `${x.from} / ${x.to}`, gridRow: x.row }} className={["entry", x.late && "late", x.kind === "Pickup" && "trip", stopped && "stopped", x.open && "open"].filter(Boolean).join(" ")}>
                    <Link to={x.link} title={`${x.kind}: ${x.text}, ${when}`}>
                      <b>{x.late ? "Late" : `${stopped ? "Held, pickup" : x.kind} ${formatDate(x.date)}`}</b>
                      <span>{x.text}</span>
                      <span className="visually-hidden">, {when}</span>
                    </Link>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}
