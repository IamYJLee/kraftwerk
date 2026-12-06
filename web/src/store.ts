// Global UI state: one small store with subscriptions (useStore picks a
// slice and re-renders when it changes).

import { useSyncExternalStore } from 'react';
import {
  api, big, hex, type FunctionExtent, type FunctionRow, type LiftOptions,
  type LiftResult, type SessionInfo, type AgentConfig, type Summary, type AnalysisStatus, type NamingStatus,
  type CveResult,
} from './api';
import { loadDexSession, refreshDexAnnotations } from './components/DexPanes';
import { loadJsSession, refreshJsView } from './components/JsPanes';
import { loadWasmSession } from './components/WasmPanes';

export type ThemeName =
  | 'dark' | 'light' | 'solarized-dark' | 'solarized-light' | 'nord' | 'monokai' | 'classic'
  | 'starfield' | 'cyberpunk' | 'softice';

export const THEMES: { id: ThemeName; label: string }[] = [
  { id: 'dark', label: 'Dark' },
  { id: 'light', label: 'Light' },
  { id: 'solarized-dark', label: 'Solarized dark' },
  { id: 'solarized-light', label: 'Solarized light' },
  { id: 'nord', label: 'Nord' },
  { id: 'monokai', label: 'Monokai' },
  { id: 'classic', label: 'Classic light' },
  { id: 'starfield', label: 'Starfield' },
  { id: 'cyberpunk', label: 'Cyberpunk' },
  { id: 'softice', label: 'SoftICE' },
];

export interface ChatMessage {
  role: 'user' | 'assistant' | 'tool' | 'system';
  content: string;
  tool_calls?: { id: string; type: 'function'; function: { name: string; arguments: string } }[];
  tool_call_id?: string;
  name?: string;
}

/** What the agent pane shows: chat history plus tool cards and live text. */
export interface AgentItem {
  kind: 'user' | 'assistant' | 'tool' | 'error' | 'reasoning';
  text: string;
  tool?: { id: string; name: string; args: string; result?: string; chars?: number; seconds?: number };
}

export interface LiftState {
  key: string;
  addr: bigint;
  job?: string;
  running: boolean;
  elapsed: number;
  phase?: string;
  result?: LiftResult;
  error?: string;
  /** The options the result was lifted with. */
  options?: LiftOptions;
}

/** A CVE marker at one instruction: which side of the fix its evidence is
 *  ("fix": the fix is there, "vulnerable": the code the fix removes, "site":
 *  the function the fix changes), what it is, and the hunk (diff). */
export interface CveMarkAt { side: 'fix' | 'vulnerable' | 'site'; what: string; hunk: number }

/** Shows a CVE check's evidence in the listing, graph and code views. */
export function setCveResult(r: CveResult | null) {
  const marks = new Map<bigint, CveMarkAt[]>();
  r?.hunks.forEach((h, hunk) =>
    h.candidates.forEach((c) =>
      (c.marks ?? []).forEach((m) => {
        const a = big(m.addr);
        const list = marks.get(a) ?? [];
        if (!list.some((x) => x.side === m.side && x.what === m.what))
          list.push({ side: m.side as CveMarkAt['side'], what: m.what, hunk });
        marks.set(a, list);
      })));
  setState({ cve: r, cveMarks: marks, cveDiff: null, cveError: '' });
}

/** Runs a CVE check (deep link ?cve=ID, or ?cve_advisory=FILE.json
 *  [&cve_patch=FILE.patch]) and shows it like the CVE pane does. */
export async function runCveCheck(body: { id?: string; advisory_file?: string; patch_file?: string }) {
  setState({ cveBusy: true, cveError: '' });
  try {
    setCveResult(await api.cve(body));
  } catch (e: any) {
    setState({ cveError: String(e.message ?? e) });
  } finally {
    setState({ cveBusy: false });
  }
}

export interface State {
  session: SessionInfo | null;
  functions: FunctionRow[];
  names: Map<bigint, string>;
  comments: Map<bigint, string>;
  annotationsVersion: number;
  cursor: bigint | null;
  cursorLen: number;
  func: FunctionExtent | null;
  history: bigint[];
  future: bigint[];
  liftOptions: LiftOptions;
  lift: LiftState | null;
  outputTab: 'c' | 'mach' | 'llvm' | 'llvmOpt' | 'asm' | 'diag';
  theme: ThemeName;
  /** The last CVE check (CVE pane), its evidence by instruction address and
   *  the diff pop-up a marker opened. */
  cve: CveResult | null;
  cveMarks: Map<bigint, CveMarkAt[]>;
  cveDiff: { hunk: number; addr: string; x: number; y: number; marks: CveMarkAt[] } | null;
  cveBusy: boolean;
  cveError: string;
  agent: AgentConfig | null;
  /** The server's Kraftwerk version. */
  version: string;
  chat: ChatMessage[];
  agentItems: AgentItem[];
  agentBusy: boolean;
  status: string;
  xrefsFor: bigint | null;
  /** Import slots by address ("KERNEL32.dll!CreateFileW"), for names. */
  importNames: Map<bigint, string>;
  summaries: Map<string, Summary>;
  analysis: AnalysisStatus | null;
  naming: NamingStatus | null;
  dialog: null | { kind: 'open' | 'goto' | 'rename' | 'comment' | 'loader' | 'agentSettings' | 'nameAll' | 'nameAllDex' | 'renameVar'; addr?: bigint; word?: string };
}

const savedTheme = (() => {
  try {
    const raw = localStorage.getItem('kw.theme');
    return THEMES.some((t) => t.id === raw) ? (raw as ThemeName) : 'starfield';
  } catch { return 'starfield'; }
})();
const savedLiftOptions = (() => {
  try {
    const s = localStorage.getItem('kw.liftOptions');
    if (s) return JSON.parse(s) as LiftOptions;
  } catch { /* ignore */ }
  return null;
})();

let state: State = {
  session: null,
  functions: [],
  names: new Map(),
  comments: new Map(),
  annotationsVersion: 0,
  cursor: null,
  cursorLen: 1,
  func: null,
  history: [],
  future: [],
  liftOptions: savedLiftOptions ?? { abi: '', resolve: true, mba: false, optimize: true, optLevel: 2, returns: 'rax', calleeArity: true, snapshot: false },
  lift: null,
  outputTab: 'llvmOpt',
  theme: savedTheme,
  cve: null,
  cveMarks: new Map(),
  cveDiff: null,
  cveBusy: false,
  cveError: '',
  agent: null,
  version: '',
  chat: [],
  agentItems: [],
  agentBusy: false,
  status: '',
  xrefsFor: null,
  importNames: new Map(),
  summaries: new Map(),
  analysis: null,
  naming: null,
  dialog: null,
};

const listeners = new Set<() => void>();

export function getState() { return state; }

export function setState(patch: Partial<State> | ((s: State) => Partial<State>)) {
  const p = typeof patch === 'function' ? patch(state) : patch;
  state = { ...state, ...p };
  listeners.forEach((l) => l());
}

export function useStore<T>(sel: (s: State) => T): T {
  return useSyncExternalStore(
    (cb) => { listeners.add(cb); return () => listeners.delete(cb); },
    () => sel(state),
  );
}

export function setStatus(status: string) { setState({ status }); }

//===----------------------------------------------------------------------===//
// Actions
//===----------------------------------------------------------------------===//

export function applyTheme(t: ThemeName) {
  document.documentElement.dataset.theme = t;
  try { localStorage.setItem('kw.theme', t); } catch { /* ignore */ }
  setState({ theme: t });
}

export function setLiftOptions(o: Partial<LiftOptions>) {
  const liftOptions = { ...state.liftOptions, ...o };
  try { localStorage.setItem('kw.liftOptions', JSON.stringify(liftOptions)); } catch { /* ignore */ }
  setState({ liftOptions });
}

export async function loadSession(session: SessionInfo | null) {
  setState({
    session, functions: [], cursor: null, func: null, history: [], future: [],
    lift: null, chat: [], agentItems: [], xrefsFor: null, importNames: new Map(),
    cve: null, cveMarks: new Map(), cveDiff: null,
  });
  if (!session) return;
  // Lift options are remembered across binaries: an ABI of the other
  // architecture falls back to none.
  if (session.kind === 'wasm') {
    await loadWasmSession(session.name);
    try {
      const saved = await api.getExtra('agent');
      if (saved && Array.isArray(saved.chat)) setState({ chat: saved.chat, agentItems: saved.items ?? [] });
    } catch { /* none */ }
    return;
  }
  if (session.kind === 'js') {
    await loadJsSession(session.name);
    try {
      const saved = await api.getExtra('agent');
      if (saved && Array.isArray(saved.chat)) setState({ chat: saved.chat, agentItems: saved.items ?? [] });
    } catch { /* none */ }
    return;
  }
  if (session.kind !== 'dex' && state.liftOptions.abi &&
      (state.liftOptions.abi === 'aapcs64') !== (session.abi === 'aapcs64'))
    setLiftOptions({ abi: '' });
  if (session.kind === 'dex') {
    await loadDexSession(session.name);
    setStatus(`${session.name}: ${session.classes} classes, ${session.methods} methods in ${session.dexFiles} DEX file(s)`);
    // The agent conversation is saved in the project database like a binary's.
    try {
      const saved = await api.getExtra('agent');
      if (saved && Array.isArray(saved.chat)) setState({ chat: saved.chat, agentItems: saved.items ?? [] });
    } catch { /* none */ }
    return;
  }
  // The binary decides the calling convention: win64 for PE, aapcs64 for
  // AArch64, sysv for other ELF and x86-64 Mach-O
  // (the toolbar can still change it for this session).
  if (state.liftOptions.abi !== session.abi) setLiftOptions({ abi: session.abi });
  if (session.snapshot && !state.liftOptions.snapshot) setLiftOptions({ snapshot: true });
  setStatus(`Loading ${session.name}…`);
  const [functions] = await Promise.all([api.functions(), refreshAnnotations(), refreshSummaries()]);
  setState({ functions });
  setStatus(`${session.name}: ${functions.length} functions` +
            (session.notes?.length ? ` · ${session.notes.join(' · ')}` : ''));
  // Restore the agent conversation for this binary.
  try {
    const saved = await api.getExtra('agent');
    if (saved && Array.isArray(saved.chat))
      setState({ chat: saved.chat, agentItems: saved.items ?? [] });
  } catch { /* ignore */ }
  let start: bigint | null = null;
  try {
    const last = await api.getExtra('cursor');
    if (typeof last === 'string') start = big(last);
  } catch { /* ignore */ }
  if (start === null) {
    const entry = big(session.entry);
    start = entry !== 0n ? entry : functions.length ? big(functions[0].addr) : null;
  }
  if (start !== null) navigate(start, false);
}

export async function refreshAnnotations() {
  const a = await api.annotations();
  const names = new Map(Object.entries(a.names).map(([k, v]) => [big(k), v]));
  const old = state.names;
  const renamed = names.size !== old.size || [...names].some(([k, v]) => old.get(k) !== v);
  setState((s) => ({
    names,
    comments: new Map(Object.entries(a.comments).map(([k, v]) => [big(k), v])),
    annotationsVersion: s.annotationsVersion + 1,
  }));
  // Renames (the user's or the agent's) rewrite the lifts stored in the
  // project database: show the updated text (no new lift).
  if (renamed) {
    clearLiftCache();
    if (state.lift?.result) void liftCurrent(false);
  }
}

export async function refreshFunctions() {
  setState({ functions: await api.functions() });
}

let saveCursorTimer: number | undefined;

/** Moves the cursor; `record` pushes the old position on the history. */
export async function navigate(addr: bigint, record = true) {
  const s = state;
  if (record && s.cursor !== null && s.cursor !== addr)
    setState({ history: [...s.history.slice(-200), s.cursor], future: [] });
  setState({ cursor: addr });
  window.clearTimeout(saveCursorTimer);
  saveCursorTimer = window.setTimeout(() => { api.setExtra('cursor', hex(addr)).catch(() => {}); }, 1000);
  const f = state.func;
  const inside = f && addr >= big(f.addr) && addr < big(f.end);
  if (!inside) {
    try {
      const func = await api.functionAt(addr);
      if (state.cursor === addr) setState({ func });
    } catch { /* ignore */ }
  }
}

/** Set by the app: brings a pane to the front (re-adding it if closed). */
let paneFocus: (id: string) => void = () => {};
export function setPaneFocus(f: (id: string) => void) { paneFocus = f; }

/** The mapped segment that contains `a`, if any. */
export function segmentOf(a: bigint) {
  for (const sg of state.session?.segments ?? []) {
    const start = big(sg.addr);
    if (a >= start && a < start + BigInt(sg.size)) return sg;
  }
  return undefined;
}

/** A known name for exactly `a` (user name or function symbol), else null. */
export function knownName(a: bigint): string | null {
  const n = state.names.get(a);
  if (n) return n;
  const h = hex(a);
  return state.functions.find((f) => f.addr === h)?.name ?? null;
}

/** Follows an address operand: moves the cursor and shows the disassembly view for
 *  code (an executable section) or the hex view for data. */
export function followAddress(a: bigint) {
  const sg = segmentOf(a);
  navigate(a);
  paneFocus(sg && !sg.exec ? 'hex' : 'disasm');
}

/** Navigates to a function and shows its lift (cached result, or a new lift
 *  with the toolbar options, superseding one still running for another
 *  function). Used by the function list. */
export async function openFunction(addr: bigint) {
  await navigate(addr);
  if (state.cursor !== addr) return; // the user moved on meanwhile
  const f = state.func;
  const target = f ? big(f.addr) : addr;
  if (state.lift && state.lift.addr === target && (state.lift.running || state.lift.result)) return;
  liftCurrent();
}

export function setCursorLen(n: number) { if (n !== state.cursorLen) setState({ cursorLen: n }); }

export function goBack() {
  const s = state;
  if (!s.history.length || s.cursor === null) return;
  const prev = s.history[s.history.length - 1];
  setState({ history: s.history.slice(0, -1), future: [s.cursor, ...s.future] });
  navigate(prev, false);
}

export function goForward() {
  const s = state;
  if (!s.future.length || s.cursor === null) return;
  const next = s.future[0];
  setState({ future: s.future.slice(1), history: [...s.history, s.cursor] });
  navigate(next, false);
}

export function nameOf(addr: bigint): string | undefined {
  return state.names.get(addr);
}

const liftCache = new Map<string, LiftResult>();

function liftKey(addr: bigint, o: LiftOptions) {
  return `${hex(addr)}|${o.abi}|${o.resolve}|${o.mba}|${o.optimize}|${o.optLevel}|${o.returns ?? 'state'}|${o.calleeArity ?? true}|${o.devirtualize ? 'V' : ''}|${o.snapshot ? 'S' : ''}|${state.session?.loader ? 'L' : ''}`;
}

export function clearLiftCache() { liftCache.clear(); }

/** Lifts the function at the cursor (F5). */
// Lifts run as server jobs in the background: switching to another
// function leaves them running; coming back attaches to the running job
// (or shows the stored result). Key -> running job id.
const runningJobs = new Map<string, string>();

export async function liftCurrent(force = false) {
  const s = state;
  const addr = s.func ? big(s.func.addr) : s.cursor;
  if (addr === null) return;
  const key = liftKey(addr, s.liftOptions);
  const options = { ...s.liftOptions };
  if (!force && liftCache.has(key)) {
    setState({ lift: { key, addr, running: false, elapsed: 0, result: liftCache.get(key), options } });
    return;
  }
  const running = runningJobs.get(key);
  if (!force && running) {
    setState({ lift: { key, addr, job: running, running: true, elapsed: 0 } });
    return;
  }
  setState({ lift: { key, addr, running: true, elapsed: 0 } });
  try {
    // F5 (force) lifts again instead of using the result stored in the
    // project database (the server joins a running job for the same lift).
    const { job } = await api.lift(addr, force ? { ...options, fresh: true } : options);
    runningJobs.set(key, job);
    setState((st) => ({ lift: st.lift && st.lift.key === key ? { ...st.lift, job } : st.lift }));
    void pollJob(key, addr, job, options);
  } catch (e: any) {
    setState({ lift: { key, addr, running: false, elapsed: 0, error: String(e.message ?? e) } });
  }
}

/** Follows a lift job to its end, whatever function is shown meanwhile. */
async function pollJob(key: string, addr: bigint, job: string, options: LiftOptions) {
  try {
    for (;;) {
      await new Promise((r) => setTimeout(r, 300));
      const r = await api.job(job);
      if (r.done) {
        runningJobs.delete(key);
        if ((r as LiftResult).ok !== undefined) liftCache.set(key, r as LiftResult);
        if (state.lift?.key === key)
          setState({ lift: { key, addr, job, running: false, elapsed: (r as LiftResult).seconds, result: r as LiftResult, options } });
        refreshSummaries();
        if (state.lift?.key === key && !(r as LiftResult).ok) setState({ outputTab: 'diag' });
        return;
      }
      if (state.lift?.key === key)
        setState((st) => ({ lift: st.lift ? { ...st.lift, job, elapsed: r.elapsed, phase: r.phase } : st.lift }));
    }
  } catch (e: any) {
    runningJobs.delete(key);
    if (state.lift?.key === key)
      setState({ lift: { key, addr, running: false, elapsed: 0, error: String(e.message ?? e) } });
  }
}

/** Cancels the background lift job `job` (Jobs pane). */
export function cancelJob(job: string) {
  api.cancelJob(job).catch(() => {});
  for (const [k, j] of runningJobs) if (j === job) runningJobs.delete(k);
  if (state.lift?.job === job) setState((st) => ({ lift: st.lift ? { ...st.lift, running: false, error: 'cancelled' } : st.lift }));
}

export function cancelLift() {
  const l = state.lift;
  if (l?.running && l.job) cancelJob(l.job);
  else if (l) setState({ lift: { ...l, running: false, error: 'cancelled' } });
}

export async function rename(addr: bigint, name: string) {
  await api.annotate(addr, { name });
  await refreshAnnotations();
  await refreshFunctions();
  const f = state.func;
  if (f && big(f.addr) === addr) setState({ func: { ...f, name: name || f.name } });
}

/** Reloads the shown lift from the server (its stored result, with the
 *  current variable names), not lifting again. */
export function reloadLift() {
  clearLiftCache();
  if (state.lift) void liftCurrent();
}

/** Names a variable of the pseudo C lifted at `func` (the rename_variables
 *  tool, checked against the text shown); the tool's message on failure. */
export async function renameVariable(func: bigint, from: string, to: string): Promise<string | null> {
  const shown = state.lift?.result?.pseudoC?.text;
  const out = await api.tool('rename_variables', { addr: hex(func), names: { [from]: to }, ...(shown ? { pseudo: shown } : {}) });
  if (!out.startsWith('renamed') || out.includes('not renamed:')) return out.replace(/^error:\s*/, '');
  reloadLift();
  return null;
}

export async function comment(addr: bigint, text: string) {
  await api.annotate(addr, { comment: text });
  await refreshAnnotations();
}

export function displayName(addr: bigint): string {
  return state.names.get(addr) ?? state.functions.find((f) => big(f.addr) === addr)?.name ??
    (state.importNames.has(addr) ? '__imp_' + state.importNames.get(addr) : 'sub_' + addr.toString(16));
}

/** Abi the summaries are shown for: the lift option, else the format's. */
export function summaryAbi(): string {
  const s = state;
  return s.liftOptions.abi || s.session?.abi || 'win64';
}

export async function refreshSummaries() {
  try {
    const list = await api.summaries(summaryAbi());
    setState({ summaries: new Map(list.map((x) => [x.addr, x])) });
  } catch { /* ignore */ }
}

let analysisTimer: number | undefined;

/** Whole-binary analysis (parallel, bottom-up over the call graph). */
export async function startAnalysis(redo = false) {
  try {
    await api.analyze(summaryAbi(), redo, getState().liftOptions.snapshot);
  } catch (e: any) {
    setStatus(String(e.message ?? e));
  }
  pollAnalysis();
}

export function pollAnalysis() {
  window.clearTimeout(analysisTimer);
  api.analysis().then((a) => {
    setState({ analysis: a });
    if (a.running) {
      if ((a.done ?? 0) % 50 === 0) refreshSummaries();
      analysisTimer = window.setTimeout(pollAnalysis, 500);
    } else {
      refreshSummaries();
      if (a.phase) setStatus(`analysis ${a.phase}: ${a.done}/${a.total} functions in ${(a.seconds ?? 0).toFixed(1)}s, ${a.incomplete} incomplete, ${a.failed} failed`);
    }
  }).catch(() => {});
}

export function cancelAnalysis() { api.cancelAnalysis().catch(() => {}); }

/** Short argument column text: "2", "1+s2", "?" (not reliable). */
export function argText(s: Summary | undefined): string {
  if (!s) return '';
  const n = s.intArgs + s.fpArgs;
  return (s.complete ? '' : '?') + n + (s.stackArgs ? `+s${s.stackArgs}` : '');
}

let namingTimer: number | undefined;
let lastRenamed = -1;

/** Polls the agent's naming job; refreshes names as they arrive. */
export function pollNaming() {
  window.clearTimeout(namingTimer);
  api.naming().then(async (n) => {
    setState({ naming: n });
    if ((n.renamed ?? 0) + (n.variables ?? 0) !== lastRenamed) {
      lastRenamed = (n.renamed ?? 0) + (n.variables ?? 0);
      if (getState().session?.kind === 'js') {
        await refreshJsView();
      } else if (getState().session?.kind === 'dex') {
        await refreshDexAnnotations();
      } else {
        await refreshAnnotations();
        await refreshFunctions();
        await refreshSummaries();
        reloadLift(); // new names (functions, variables) in the shown lift
      }
    }
    if (n.running) namingTimer = window.setTimeout(pollNaming, 1000);
    else if (n.phase) setStatus(`naming ${n.phase}: ${n.renamed} renamed${n.variables ? `, ${n.variables} variables named` : ''}, ${n.failed} failed, ${n.skipped} skipped of ${n.total}${n.error ? ' — ' + n.error : ''}`);
  }).catch(() => {});
}
