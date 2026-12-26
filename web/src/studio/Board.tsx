import { useEffect, useRef, useState } from "react";
import type { Board, BoardNode } from "./api";
import { duration, unitsOf, type Picture, type Visit, type VisitState } from "./timeline";

type Look = VisitState | "idle";
type Box = { x: number; y: number; w: number; h: number };

const COLUMNS = 5;
const TITLE_W = 88;
const NODE_H = 44;
const UNIT_H = 26;
const UNIT_GAP = 24; // room for the tracks that split and join the agents
const LANE_GAP = 46;
const TOP = 26; // above the first lane, for its loop

const SAY: Record<Look, string> = { idle: "Not started", running: "Working", waiting: "Waiting for you", done: "Done", stopped: "Stopped", failed: "Failed" };

/** How a node looks: its newest visit, or for a team the visits that matter most. */
function lookOf(visits: Visit[]): Look {
  const states = visits.map((v) => v.state);
  for (const s of ["waiting", "running", "failed", "stopped"] as const) if (states.includes(s)) return s;
  return visits.length ? "done" : "idle";
}

/** Gates sit in the last column, so everything that waits for a person lines up. */
const columnOf = (node: BoardNode, i: number) => (node.kind === "gate" ? COLUMNS - 1 : i);

function layout(board: Board, width: number) {
  const pitch = (width - TITLE_W) / COLUMNS;
  const w = pitch - 34;
  const boxes: Record<string, Box> = {};
  const lanes: { title: string; y: number; bottom: number }[] = [];
  let y = TOP;
  for (const lane of board.lanes) {
    lane.nodes.forEach((n, i) => (boxes[n.name] = { x: TITLE_W + columnOf(n, i) * pitch, y, w, h: NODE_H }));
    const bottom = y + NODE_H + (lane.nodes.some((n) => n.kind === "team") ? UNIT_GAP + UNIT_H : 0);
    lanes.push({ title: lane.title, y, bottom });
    y = bottom + LANE_GAP;
  }
  return { boxes, lanes, height: y - LANE_GAP + 8 };
}

export function BoardView({ board, picture, now, selected, onSelect }: { board: Board; picture: Picture; now: number; selected: string | null; onSelect: (node: string) => void }) {
  const frame = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(1100);
  useEffect(() => {
    const watch = new ResizeObserver(([entry]) => entry && setWidth(Math.max(860, entry.contentRect.width)));
    if (frame.current) watch.observe(frame.current);
    return () => watch.disconnect();
  }, []);

  const { boxes, lanes, height } = layout(board, width);
  const of = (name: string) => picture.visits.filter((v) => v.node === name);
  const look = Object.fromEntries(Object.keys(boxes).map((name) => [name, lookOf(of(name))])) as Record<string, Look>;

  // On a narrow screen the board scrolls sideways. Keep the working node in view.
  const current = Object.keys(look).find((n) => look[n] === "waiting") ?? Object.keys(look).find((n) => look[n] === "running");
  const at = current ? boxes[current]?.x : undefined;
  useEffect(() => {
    if (at !== undefined) frame.current?.scrollTo({ left: at - 120, behavior: "smooth" });
  }, [at]);

  const track = (to: string) => (look[to] === "running" ? "now" : look[to] === "idle" ? "" : "past");
  return (
    <div className="board" ref={frame}>
      <div className="board-inner" style={{ width, height }}>
        <svg width={width} height={height} aria-hidden="true">
          <defs>
            {["idle", "past"].map((k) => (
              <marker key={k} id={`tip-${k}`} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">
                <path d="M0 0 8 4 0 8Z" className={`tip ${k}`} />
              </marker>
            ))}
          </defs>
          {board.lanes.map((lane, l) => {
            const next = board.lanes[l + 1];
            const from = boxes[lane.nodes.at(-1)!.name]!;
            const bottom = lanes[l]!.bottom;
            return (
              <g key={lane.title}>
                {lane.nodes.slice(1).map((n, i) => {
                  const a = boxes[lane.nodes[i]!.name]!;
                  const b = boxes[n.name]!;
                  return <path key={n.name} className={`track ${track(n.name)}`} d={`M${a.x + a.w} ${a.y + NODE_H / 2}H${b.x}`} />;
                })}
                {next && <Return from={from} to={boxes[next.nodes[0]!.name]!} y={bottom + 15} className={`track ${track(next.nodes[0]!.name)}`} />}
              </g>
            );
          })}
          {board.loops.map(([from, to]) => {
            const a = boxes[from]!;
            const b = boxes[to]!;
            const taken = picture.returned.has(`${from}>${to}`);
            const x1 = a.x + a.w / 2;
            const x2 = b.x + b.w / 2;
            const top = a.y - (x1 - x2 > a.w * 1.6 ? 19 : 10);
            return <path key={from + to} className={`loop ${taken ? "past" : ""}`} markerEnd={`url(#tip-${taken ? "past" : "idle"})`} d={`M${x1} ${a.y}V${top + 6}q0-6-6-6H${x2 + 6}q-6 0-6 6V${b.y - 2}`} />;
          })}
          {board.lanes.flatMap((lane) => lane.nodes.filter((n) => n.kind === "team")).map((n) => (
            <Fan key={n.name} box={boxes[n.name]!} units={unitBoxes(boxes[n.name]!, of(n.name), width)} />
          ))}
        </svg>
        {lanes.map((lane) => (
          <p key={lane.title} className="lane-title" style={{ top: lane.y, height: NODE_H }}>
            {lane.title}
          </p>
        ))}
        {board.lanes.flatMap((lane) => lane.nodes).map((n) => {
          const visits = of(n.name);
          const box = boxes[n.name]!;
          return (
            <div key={n.name}>
              <button type="button" className={`node s-${look[n.name]} ${n.kind}`} aria-pressed={selected === n.name} title={n.name} style={{ left: box.x, top: box.y, width: box.w, height: box.h }} onClick={() => onSelect(n.name)}>
                <span className="node-label">{n.label}</span>
                <span className="node-note">{noteFor(n, look[n.name]!, visits, now)}</span>
              </button>
              {n.kind === "team" &&
                unitBoxes(box, visits, width).map((u, i) => (
                  <button key={i} type="button" className={`unit s-${u.look}`} title={u.label || undefined} aria-label={u.label ? `${u.label}: ${SAY[u.look]}` : "Not started"} disabled={!u.label} style={{ left: u.x, top: u.y, width: u.w, height: u.h }} onClick={() => onSelect(n.name)}>
                    {u.label ? i + 1 : ""}
                    {u.tries > 1 && <sup>{ordinal(u.tries)} try</sup>}
                  </button>
                ))}
            </div>
          );
        })}
      </div>
    </div>
  );
}

const ordinal = (n: number) => (n === 2 ? "2nd" : n === 3 ? "3rd" : `${n}th`);

function noteFor(node: BoardNode, look: Look, visits: Visit[], now: number): string {
  if (look === "idle") return node.kind === "team" ? "Several at once" : "";
  if (node.kind === "team") {
    const units = unitsOf(visits);
    const done = units.filter((u) => u.tries.at(-1)!.state === "done").length;
    return `${done} of ${units.length} done`;
  }
  if (node.kind === "gate") return look === "waiting" ? "Waiting for you" : look === "done" ? "You answered" : "";
  const last = visits.at(-1)!;
  const spent = duration((last.to ?? now) - last.from);
  if (look !== "done") return look === "running" ? spent : SAY[look];
  return visits.length > 1 ? `${spent}, ran ${visits.length} times` : spent;
}

/** The path from the end of one lane back to the start of the next. */
function Return({ from, to, y, className }: { from: Box; to: Box; y: number; className: string }) {
  const x1 = from.x + from.w / 2;
  const x2 = to.x - 20;
  return <path className={className} d={`M${x1} ${from.y + NODE_H}V${y - 8}q0 8-8 8H${x2 + 8}q-8 0-8 8V${to.y + NODE_H / 2 - 8}q0 8 8 8H${to.x}`} />;
}

type UnitBox = Box & { label: string; look: Look; tries: number };

/** One small box per agent, centred under its node. Before they start, three empty ones. */
function unitBoxes(node: Box, visits: Visit[], width: number): UnitBox[] {
  const units = unitsOf(visits);
  const shown = units.length ? units : [0, 1, 2].map(() => ({ label: "", tries: [] as Visit[] }));
  const gap = 8;
  const w = Math.min(54, (width * 0.36 - gap * (shown.length - 1)) / shown.length);
  const total = shown.length * w + (shown.length - 1) * gap;
  const left = Math.max(TITLE_W - 24, node.x + node.w / 2 - total / 2);
  return shown.map((u, i) => ({ x: left + i * (w + gap), y: node.y + NODE_H + UNIT_GAP, w, h: UNIT_H, label: u.label, look: u.tries.at(-1)?.state ?? "idle", tries: u.tries.length }));
}

/** Tracks that split from the node to each agent. */
function Fan({ box, units }: { box: Box; units: UnitBox[] }) {
  const x = box.x + box.w / 2;
  const top = box.y + NODE_H;
  const bar = top + UNIT_GAP / 2;
  return units.map((u, i) => {
    const mid = u.x + u.w / 2;
    const bend = Math.min(6, Math.abs(mid - x));
    const way = Math.sign(mid - x);
    return <path key={i} className={`track thin ${u.look === "running" ? "now" : u.look === "idle" ? "" : "past"}`} d={way === 0 ? `M${x} ${top}V${u.y}` : `M${x} ${top}V${bar}H${mid - way * bend}q${way * bend} 0 ${way * bend} ${bend}V${u.y}`} />;
  });
}
