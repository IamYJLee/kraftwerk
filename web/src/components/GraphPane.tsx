// Graph view of the current function: basic blocks laid out by
// dagre (in a worker, see graphLayout.ts), branch edges colored (taken green, fall-through red, jumps blue),
// pan and zoom, cursor and lift overlay shared with the listing. After a
// resolved lift of the function the graph shows what resolution found:
// jump-table and computed-jump edges (with the code only they reach),
// decided branches with their dead side, and unresolved jumps.

import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { api, big, hex, type Insn, type Resolution } from '../api';
import { displayName, navigate, useStore } from '../store';
import { Operands } from './DisasmPane';
import { CveBubble } from './CveBubble';
import { type EdgeKind, type Laid, type LayoutBlock } from './graphLayout';

interface Edge { to: string; kind: EdgeKind; inside: boolean; name: string; dead?: boolean }
interface Block {
  addr: string; insns: Insn[]; succs: Edge[]; term: string;
  decided?: 'proven' | 'constant'; unreached?: boolean; unresolved?: boolean;
}
interface Cfg { addr: string; name: string; truncated: boolean; resolved?: boolean; blocks: Block[] }

function layoutInput(cfg: Cfg): LayoutBlock[] {
  return cfg.blocks.map((b) => ({
    addr: b.addr,
    chars: Math.max(0, ...b.insns.map((i) => 13 + i.text.length + (i.comment ? i.comment.length + 4 : 0))),
    lines: b.insns.length,
    succs: b.succs,
  }));
}

// One worker; a new request replaces a running one (the old layout is of no
// use any more). Recent layouts are kept, so going back to a function or
// re-fetching its graph after a rename does not lay it out again.
let worker: Worker | null = null;
let workerBusy = false;
let nextJob = 0;
const layoutCache = new Map<string, Laid>();

function requestLayout(blocks: LayoutBlock[], done: (l: Laid | null, error?: string) => void): () => void {
  const key = JSON.stringify(blocks);
  const hit = layoutCache.get(key);
  if (hit) {
    layoutCache.delete(key);
    layoutCache.set(key, hit);
    done(hit);
    return () => {};
  }
  if (worker && workerBusy) { worker.terminate(); worker = null; }
  if (!worker) worker = new Worker(new URL('./graphLayout.worker.ts', import.meta.url), { type: 'module' });
  const id = ++nextJob;
  let live = true;
  workerBusy = true;
  worker.onmessage = (e: MessageEvent<{ id: number; laid?: Laid; error?: string }>) => {
    if (e.data.id !== id) return;
    workerBusy = false;
    if (e.data.laid) {
      layoutCache.set(key, e.data.laid);
      while (layoutCache.size > 16) layoutCache.delete(layoutCache.keys().next().value!);
    }
    if (live) done(e.data.laid ?? null, e.data.error);
  };
  worker.onerror = (e) => { workerBusy = false; if (live) done(null, e.message || 'layout failed'); };
  worker.postMessage({ id, blocks });
  return () => { live = false; };
}

/** Below this zoom, blocks are drawn as outlines without text. */
const OUTLINE_ZOOM = 0.3;
/** Fit shows the whole graph even for thousands of blocks (as outlines). */
const MIN_ZOOM = 0.002;

function path(points: { x: number; y: number }[]) {
  if (!points.length) return '';
  let d = `M ${points[0].x} ${points[0].y}`;
  for (let i = 1; i < points.length - 1; ++i) {
    const p = points[i], q = points[i + 1];
    d += ` Q ${p.x} ${p.y} ${(p.x + q.x) / 2} ${(p.y + q.y) / 2}`;
  }
  const last = points[points.length - 1];
  return d + ` L ${last.x} ${last.y}`;
}

const EDGE_COLOR: Record<string, string> = {
  true: 'var(--ok)', false: 'var(--danger)', jump: 'var(--mnemonic)', next: 'var(--mnemonic)', tail: 'var(--call)',
  table: 'var(--func)', computed: 'var(--func)', dead: 'var(--fg-dim)',
};

interface GraphBlockProps {
  n: { x: number; y: number; w: number; h: number }; b: Block; isCur: boolean; dim: boolean;
  /** The cursor, when it is in this block (so moving it re-renders only two blocks). */
  cursorHex: string;
  comments: Map<bigint, string>; lifted: Set<string>;
}

const GraphBlock = memo(function GraphBlock({ n, b, isCur, dim, cursorHex, comments, lifted }: GraphBlockProps) {
  const cveMarks = useStore((s) => s.cveMarks);
  const badge = b.unreached ? 'dead code' : b.unresolved ? 'unresolved jump'
    : b.decided === 'proven' ? 'opaque predicate' : b.decided === 'constant' ? 'constant branch'
    : b.term === 'ijump' && b.succs.length ? (b.succs.length > 1 ? `jump table · ${b.succs.length}` : 'computed jump') : '';
  return (
    <foreignObject x={n.x} y={n.y} width={n.w} height={n.h}>
      <div className={'gnode mono' + (isCur ? ' current' : '') + (dim ? ' dim' : '') + (b.unreached ? ' unreached' : '') + (b.unresolved ? ' unresolved' : '')}>
        <div className="ghead">
          {b.insns[0]?.label ?? 'loc_' + big(b.addr).toString(16)}
          {badge && <span className={'gbadge' + (b.unresolved ? ' bad' : b.unreached ? ' dead' : '')}>{badge}</span>}
        </div>
        {b.insns.map((x) => {
          const c = comments.get(big(x.addr)) ?? x.comment;
          return (
            <div key={x.addr} className={'gline' + (x.addr === cursorHex ? ' cursor' : '')}
                 onMouseDown={() => navigate(big(x.addr), false)}
                 onDoubleClick={() => { const t = x.target ?? x.ref; if (t) navigate(big(t)); }}>
              <span className={lifted.has(x.addr) ? 'd-lifted' : 'd-sep'}>{lifted.size ? (lifted.has(x.addr) ? '▌' : ' ') : ''}</span>
              <span className="d-seg">{x.addr.replace(/^0x/, '').slice(-8)}</span>{' '}
              <span className={'d-mn ' + x.kind}>{x.text.split(' ')[0].padEnd(7)}</span>{' '}
              <Operands insn={x} onFollow={(a) => navigate(a)} />
              <CveBubble addr={x.addr} marks={cveMarks.get(big(x.addr))} />
              {c && <span className="d-cmt">{'  ; '}{c}</span>}
            </div>
          );
        })}
      </div>
    </foreignObject>
  );
});

export function GraphPane() {
  const session = useStore((s) => s.session);
  const func = useStore((s) => s.func);
  const cursor = useStore((s) => s.cursor);
  const annotationsVersion = useStore((s) => s.annotationsVersion);
  const comments = useStore((s) => s.comments);
  const lift = useStore((s) => s.lift);
  const [cfg, setCfg] = useState<Cfg | null>(null);
  const [error, setError] = useState('');
  const [view, setView] = useState({ x: 0, y: 0, k: 1 });
  const host = useRef<HTMLDivElement>(null);
  const drag = useRef<{ x: number; y: number; vx: number; vy: number } | null>(null);
  const fitted = useRef('');

  const target = func ? func.addr : cursor !== null ? hex(cursor) : null;
  // A resolved lift of this function adds what resolution found.
  const resolution: Resolution | undefined =
    lift?.result?.ok && lift.result.resolution && target && hex(lift.addr) === target ? lift.result.resolution : undefined;
  const resolutionKey = resolution ? JSON.stringify(resolution) : '';
  useEffect(() => {
    if (!target || !session) { setCfg(null); return; }
    setError('');
    api.cfg(target, resolution).then((c) => setCfg(c as Cfg)).catch((e: any) => {
      setCfg(null);
      setError(String(e.message ?? e));
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target, session, annotationsVersion, resolutionKey]);

  const summary = useMemo(() => {
    if (!cfg?.resolved || !resolution) return '';
    const proven = resolution.branches.filter((b) => b.proven).length;
    const unresolved = cfg.blocks.filter((b) => b.unresolved).length;
    const dead = cfg.blocks.filter((b) => b.unreached).length;
    const parts = [];
    if (resolution.branches.length)
      parts.push(`${resolution.branches.length} decided branches` + (proven ? ` (${proven} opaque predicates)` : ''));
    if (resolution.indirect.length) parts.push(`${resolution.indirect.length} indirect jumps resolved`);
    if (dead) parts.push(`${dead} dead blocks`);
    if (unresolved) parts.push(`${unresolved} unresolved`);
    return parts.length ? parts.join(' · ') : 'nothing to resolve';
  }, [cfg, resolution]);

  // The layout of the current cfg; while a new one is computed nothing stale
  // is drawn (its blocks would not match).
  const [lay, setLay] = useState<{ cfg: Cfg; laid: Laid | null } | null>(null);
  useEffect(() => {
    if (!cfg) return;
    return requestLayout(layoutInput(cfg), (l, err) => {
      setLay({ cfg, laid: l });
      if (err) setError('layout: ' + err);
    });
  }, [cfg]);
  const laid = cfg && lay?.cfg === cfg ? lay.laid : null;
  const laying = !!cfg && lay?.cfg !== cfg;
  const edgeShapes = useMemo(() => (laid?.edges ?? []).map((e) => {
    const xs = e.points.map((p) => p.x), ys = e.points.map((p) => p.y);
    return { ...e, d: path(e.points), x0: Math.min(...xs), y0: Math.min(...ys), x1: Math.max(...xs), y1: Math.max(...ys) };
  }), [laid]);
  const blockAt = useMemo(() => new Map(cfg?.blocks.map((b) => [b.addr, b]) ?? []), [cfg]);

  const lifted = useMemo(() => {
    const s = new Set<string>();
    lift?.result?.mach.addrs.forEach((a) => a && s.add(a));
    return s;
  }, [lift?.result]);
  const liftCovers = !!cfg && lift?.result && hex(lift.addr) === cfg.addr;

  const cursorHex = cursor !== null ? hex(cursor) : '';
  const cursorNode = useMemo(() => laid?.nodes.find((n) => blockAt.get(n.id)?.insns.some((i) => i.addr === cursorHex)), [laid, blockAt, cursorHex]);

  const fit = () => {
    const el = host.current;
    if (!el || !laid || !el.clientWidth || !el.clientHeight || !laid.width) return;
    const k = Math.min(1.2, Math.max(MIN_ZOOM, Math.min(el.clientWidth / (laid.width + 40), el.clientHeight / (laid.height + 40))));
    setView({ k, x: (el.clientWidth - laid.width * k) / 2, y: 20 });
  };
  const center = (n: { x: number; y: number; w: number; h: number }, k = view.k) => {
    const el = host.current;
    if (!el || !el.clientWidth) return;
    setView({ k, x: el.clientWidth / 2 - (n.x + n.w / 2) * k, y: el.clientHeight / 3 - (n.y + n.h / 2) * k });
  };

  // New function: fit (small graphs) or show the entry at 100%; a hidden
  // pane (zero size) does it when it becomes visible.
  const [size, setSize] = useState(0);
  useEffect(() => {
    const el = host.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setSize(el.clientWidth * el.clientHeight));
    ro.observe(el);
    return () => ro.disconnect();
  }, [laid]);
  useEffect(() => {
    if (!laid || !cfg || fitted.current === cfg.addr) return;
    const el = host.current;
    if (!el || !el.clientWidth || !el.clientHeight) return;
    fitted.current = cfg.addr;
    if (laid.width * 0.9 < el.clientWidth && laid.height * 0.9 < el.clientHeight) { fit(); return; }
    const entry = laid.nodes.find((n) => n.id === cfg.addr);
    if (entry) center(entry, 1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [laid, size]);

  // Follow the cursor when its block is off screen.
  useEffect(() => {
    const el = host.current;
    if (!cursorNode || !el) return;
    const x0 = cursorNode.x * view.k + view.x, y0 = cursorNode.y * view.k + view.y;
    const x1 = x0 + cursorNode.w * view.k, y1 = y0 + cursorNode.h * view.k;
    if (x1 < 0 || y1 < 0 || x0 > el.clientWidth || y0 > el.clientHeight) center(cursorNode);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cursorNode]);

  const onWheel = (e: React.WheelEvent) => {
    const el = host.current!;
    const r = el.getBoundingClientRect();
    const mx = e.clientX - r.left, my = e.clientY - r.top;
    const k = Math.min(3, Math.max(MIN_ZOOM, view.k * Math.exp(-e.deltaY * 0.0015)));
    setView({ k, x: mx - ((mx - view.x) * k) / view.k, y: my - ((my - view.y) * k) / view.k });
  };

  if (!session) return <div className="pane"><div className="empty">No binary</div></div>;
  if (error)
    return (
      <div className="pane">
        <div className="error-box">
          The graph could not be loaded: {error}
          {/not found|404/i.test(error) && '\nThe server is older than this page: restart kraftwerk-server.'}
        </div>
      </div>
    );
  if (cfg && laying)
    return <div className="pane"><div className="empty">Laying out {cfg.blocks.length} blocks…</div></div>;
  if (!cfg || !laid || !laid.nodes.length)
    return <div className="pane"><div className="empty">No code at the cursor</div></div>;

  // Only what intersects the visible area (with a margin) is drawn: a resolved
  // obfuscated function has thousands of instruction lines.
  const el = host.current;
  const W = el?.clientWidth || 2000, H = el?.clientHeight || 1200;
  const margin = 200 / view.k;
  const vx0 = -view.x / view.k - margin, vy0 = -view.y / view.k - margin;
  const vx1 = (W - view.x) / view.k + margin, vy1 = (H - view.y) / view.k + margin;
  const visible = (x0: number, y0: number, x1: number, y1: number) => x1 >= vx0 && x0 <= vx1 && y1 >= vy0 && y0 <= vy1;
  const outline = view.k < OUTLINE_ZOOM;

  return (
    <div className="pane">
      <div className="pane-header">
        <span style={{ color: 'var(--func)', fontWeight: 600 }}>{displayName(big(cfg.addr))}</span>
        <span style={{ color: 'var(--fg-dim)' }}>{cfg.blocks.length} blocks{cfg.truncated ? ' (truncated)' : ''}{liftCovers && !cfg.resolved ? ' · dimmed: not in the lift' : ''}</span>
        {summary && <span className="graph-summary" title="From the last resolved lift of this function">{summary}</span>}
        <span style={{ flex: 1 }} />
        <button className="btn small" onClick={fit}>Fit</button>
        <button className="btn small" onClick={() => cursorNode && center(cursorNode, 1)}>100%</button>
        <span style={{ color: 'var(--fg-dim)', fontSize: 11 }}>{view.k < 0.01 ? (view.k * 100).toFixed(1) : Math.round(view.k * 100)}%</span>
      </div>
      <div className="pane-body graph-host" ref={host} onWheel={onWheel}
           onMouseDown={(e) => { if (e.button === 0 && (e.target as HTMLElement).closest('.gnode') === null) drag.current = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y }; }}
           onMouseMove={(e) => { const d = drag.current; if (d) setView({ ...view, x: d.vx + e.clientX - d.x, y: d.vy + e.clientY - d.y }); }}
           onMouseUp={() => { drag.current = null; }} onMouseLeave={() => { drag.current = null; }}>
        <svg width="100%" height="100%">
          <defs>
            {Object.entries(EDGE_COLOR).map(([k, c]) => (
              <marker key={k} id={'arrow-' + k} viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
                <path d="M 0 0 L 10 5 L 0 10 z" fill={c} />
              </marker>
            ))}
          </defs>
          <g transform={`translate(${view.x},${view.y}) scale(${view.k})`}>
            {edgeShapes.map((e, i) => visible(e.x0, e.y0, e.x1, e.y1) && (
              <path key={i} d={e.d} fill="none" stroke={EDGE_COLOR[e.dead ? 'dead' : e.kind]}
                    strokeWidth={outline ? 1 : (e.dead ? 1 : 1.4) / Math.max(view.k, 0.5)} opacity={e.dead ? 0.6 : 1}
                    vectorEffect={outline ? 'non-scaling-stroke' : undefined}
                    strokeDasharray={outline ? undefined : e.dead ? '2 3' : e.back ? '5 3' : undefined}
                    markerEnd={outline ? undefined : `url(#arrow-${e.dead ? 'dead' : e.kind})`} />
            ))}
            {laid.nodes.map((n) => {
              if (!visible(n.x, n.y, n.x + n.w, n.y + n.h)) return null;
              const b = blockAt.get(n.id);
              const isCur = n === cursorNode;
              if (outline)
                return <rect key={n.id} x={n.x} y={n.y} width={n.w} height={n.h} rx={3}
                             className={'gbox' + (n.stub ? ' gstub' : '') + (isCur ? ' current' : '') + (b?.unreached ? ' unreached' : '') + (b?.unresolved ? ' unresolved' : '')}
                             onMouseDown={() => navigate(big(n.target ?? n.id), false)} />;
              if (n.stub || !b)
                return (
                  <foreignObject key={n.id} x={n.x} y={n.y} width={n.w} height={n.h}>
                    <div className="gnode gstub mono" onDoubleClick={() => n.target && navigate(big(n.target))} title={n.target}>{n.stub}</div>
                  </foreignObject>
                );
              const dim = !cfg.resolved && !!liftCovers && !b.insns.some((i) => lifted.has(i.addr));
              return <GraphBlock key={n.id} n={n} b={b} isCur={isCur} dim={dim} cursorHex={isCur ? cursorHex : ''}
                                 comments={comments} lifted={lifted} />;
            })}
          </g>
        </svg>
      </div>
    </div>
  );
}
