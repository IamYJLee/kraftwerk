// Kraftwerk Studio for JavaScript: the formatted program (original or
// deobfuscated, with the names given so far), js IR, its functions, strings,
// and the agent. n on a variable renames it (checked by the server's scope
// analysis: a rename never changes what any identifier refers to); ; comments
// the current function; names and comments are saved in the project database.
// Its own docking layout.

import { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { DockviewReact, type DockviewApi, type DockviewReadyEvent } from 'dockview';
import { AgentPane } from './AgentPane';
import { CodeView } from './CodeView';
import { VirtualList } from './VirtualList';
import { jsLanguage, mlirLanguage } from '../lang/languages';

//===--- API ----------------------------------------------------------------===//

export interface JsFunction { label: string; line: number; params: number; comment?: string }
export interface JsString { value: string; line: number }
export interface JsBinding { variable: boolean; name?: string; original?: string; kind?: string; uses?: number; renamable?: boolean; reason?: string }
export interface JsView { text: string; functions: JsFunction[]; deobf: boolean; stats: string }

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  const data = await r.json();
  if (!r.ok) throw new Error(data?.error ?? r.statusText);
  return data as T;
}

export const jsApi = {
  view: (deobf: boolean) => call<JsView>(`/api/js/view?deobf=${deobf ? 1 : 0}`),
  ir: () => call<{ text: string }>('/api/js/ir'),
  strings: (deobf: boolean) => call<JsString[]>(`/api/js/strings?deobf=${deobf ? 1 : 0}`),
  binding: (line: number, col: number, deobf: boolean) =>
    call<JsBinding>(`/api/js/binding?line=${line}&col=${col}&deobf=${deobf ? 1 : 0}`),
  rename: (line: number, col: number, name: string, deobf: boolean) =>
    call<{ ok: boolean }>('/api/js/rename', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ line, col, name, deobf }),
    }),
  comment: (line: number, comment: string, deobf: boolean) =>
    call<{ ok: boolean }>('/api/js/comment', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ line, comment, deobf }),
    }),
};

//===--- State --------------------------------------------------------------===//

type JsTab = 'code' | 'ir';

interface JsState {
  text: string;
  irText: string;
  functions: JsFunction[];
  strings: JsString[];
  deobf: boolean;
  tab: JsTab;
  stats: string;
  busy: boolean;
  status: string;
  /** Where the view should scroll (seq: scroll again to the same line). */
  scroll: { line: number; seq: number } | undefined;
  cursorLine: number;
  history: number[];
  dialog: { line: number; col: number; binding: JsBinding } | null;
  commentDialog: { line: number; label: string; comment: string } | null;
}

let js: JsState = {
  text: '', irText: '', functions: [], strings: [],
  deobf: (() => { try { return localStorage.getItem('kw.js.deobf') === '1'; } catch { return false; } })(),
  tab: 'code', stats: '', busy: false, status: '', scroll: undefined, cursorLine: 1, history: [],
  dialog: null, commentDialog: null,
};
const listeners = new Set<() => void>();
function setJs(p: Partial<JsState>) { js = { ...js, ...p }; listeners.forEach((l) => l()); }
function useJs<T>(sel: (s: JsState) => T): T {
  return useSyncExternalStore((cb) => { listeners.add(cb); return () => listeners.delete(cb); }, () => sel(js));
}

/** Reloads the formatted view and strings (after renames, comments, or toggling deobfuscate). */
export async function refreshJsView(deobfOverride?: boolean) {
  const deobf = deobfOverride ?? js.deobf;
  setJs({ busy: true, deobf });
  try {
    const [v, strs] = await Promise.all([jsApi.view(deobf), jsApi.strings(deobf)]);
    setJs({ text: v.text, functions: v.functions, deobf: v.deobf, stats: v.stats, strings: strs, busy: false });
  } catch (e: any) {
    setJs({ status: String(e.message ?? e), busy: false });
  }
}

export async function setJsDeobf(on: boolean) {
  try { localStorage.setItem('kw.js.deobf', on ? '1' : '0'); } catch { /* ignore */ }
  await refreshJsView(on);
}

export async function setJsTab(tab: JsTab) {
  setJs({ tab });
  if (tab === 'ir' && !js.irText) {
    setJs({ busy: true });
    try {
      const r = await jsApi.ir();
      setJs({ irText: r.text || '; no operator trees lowered\n', busy: false });
    } catch (e: any) {
      setJs({ irText: `; ${e.message ?? e}\n`, busy: false });
    }
  }
}

export async function loadJsSession(name: string) {
  const q = new URLSearchParams(location.search);
  const deobf = q.has('deobf') ? q.get('deobf') === '1' : js.deobf;
  setJs({ text: '', irText: '', functions: [], strings: [], stats: '', history: [], tab: 'code', status: `Loading ${name}…`, cursorLine: 1, deobf });
  await refreshJsView(deobf);
  const lines = js.text.split('\n').length - 1;
  setJs({ status: `${name}: ${lines} lines, ${js.functions.length} functions` });
  const line = Number(q.get('line'));
  if (line > 0) gotoLine(line);
}

export function gotoLine(line: number, push = true) {
  if (push && js.cursorLine && js.cursorLine !== line) setJs({ history: [...js.history, js.cursorLine].slice(-100) });
  if (js.tab !== 'code') setJs({ tab: 'code' });
  setJs({ scroll: { line, seq: (js.scroll?.seq ?? 0) + 1 } });
}

/** The function around a view line (the last one starting at or before it). */
function functionAt(line: number): JsFunction | undefined {
  let best: JsFunction | undefined;
  for (const f of js.functions) if (f.line <= line && (!best || f.line >= best.line)) best = f;
  return best;
}

/** Where the user is (agent context). */
export function jsContext() {
  const f = functionAt(js.cursorLine);
  return { line: js.cursorLine, function: f?.label ?? '', deobf: js.deobf };
}

//===--- Panes --------------------------------------------------------------===//

function CodePane() {
  const text = useJs((s) => s.text);
  const irText = useJs((s) => s.irText);
  const tab = useJs((s) => s.tab);
  const deobf = useJs((s) => s.deobf);
  const stats = useJs((s) => s.stats);
  const busy = useJs((s) => s.busy);
  const scroll = useJs((s) => s.scroll);
  const onRename = async (word: string, line: number, col: number) => {
    if (tab !== 'code') return;
    try {
      const b = await jsApi.binding(line, col, deobf);
      if (!b.variable) { setJs({ status: `${word}: ${b.reason}` }); return; }
      if (!b.renamable) { setJs({ status: `${b.name}: ${b.reason}` }); return; }
      setJs({ dialog: { line, col, binding: b } });
    } catch (e: any) { setJs({ status: String(e.message ?? e) }); }
  };
  return (
    <div className="pane">
      <div className="pane-header tabs">
        <button className={'tab' + (tab === 'code' ? ' active' : '')} onClick={() => setJsTab('code')}>JavaScript</button>
        <button className={'tab' + (tab === 'ir' ? ' active' : '')} onClick={() => setJsTab('ir')}>js IR</button>
        <label style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 4 }}
               title="Decode string arrays, inline proxy objects, unflatten dispatch loops, disarm self-defending & debug protection, unpack eval/Function, simplify int32 MBA & opaque predicates">
          <input type="checkbox" checked={deobf} disabled={busy}
                 onChange={(e) => setJsDeobf(e.target.checked)} />
          deobfuscate
        </label>
      </div>
      <div className="pane-body">
        {tab === 'ir'
          ? (irText ? <CodeView text={irText} language={mlirLanguage} /> : <div className="empty">{busy ? 'Working…' : '…'}</div>)
          : (text ? <CodeView text={text} language={jsLanguage} onRenameWord={onRename} scrollToLine={scroll}
                              onCursorLine={(l) => { js = { ...js, cursorLine: l }; }} />
                  : <div className="empty">{busy ? 'Working…' : '…'}</div>)}
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {busy ? 'working…' : deobf ? `deobfuscated${stats ? ' · ' + stats : ''}` : 'original (formatted) · n renames variable · ; comments function'}
      </div>
    </div>
  );
}

function FunctionsPane() {
  const functions = useJs((s) => s.functions);
  const [filter, setFilter] = useState('');
  const rows = useMemo(() => {
    const f = filter.toLowerCase();
    return f ? functions.filter((x) => x.label.toLowerCase().includes(f)) : functions;
  }, [functions, filter]);
  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="filter" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <span className="dim" style={{ fontSize: 12 }}>{rows.length}</span>
      </div>
      <div className="pane-body">
        <VirtualList count={rows.length} render={(i, style) => {
          const f = rows[i];
          return (
            <div key={i} style={style} className="xrow link mono" onClick={() => gotoLine(f.line)}
                 title={`line ${f.line}${f.comment ? '\n// ' + f.comment : ''}`}>
              <span className="faddr" style={{ width: 56 }}>{f.line}</span>
              <span className="fname">{f.label}</span>
              <span className="dim">{f.params}</span>
            </div>
          );
        }} />
      </div>
    </div>
  );
}

function StringsPane() {
  const strings = useJs((s) => s.strings);
  const deobf = useJs((s) => s.deobf);
  const [filter, setFilter] = useState('');
  const rows = useMemo(() => {
    const f = filter.toLowerCase();
    return f ? strings.filter((x) => x.value.toLowerCase().includes(f)) : strings;
  }, [strings, filter]);
  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="Filter strings…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <span className="dim" style={{ fontSize: 12 }}>{rows.length}</span>
      </div>
      <div className="pane-body mono">
        <VirtualList count={rows.length} render={(i, style) => {
          const s = rows[i];
          return (
            <div key={i} style={style} className="xrow link mono" onClick={() => gotoLine(s.line)} title={`line ${s.line}: ${s.value}`}>
              <span className="faddr" style={{ width: 56 }}>{s.line}</span>
              <span className="fname">{JSON.stringify(s.value)}</span>
            </div>
          );
        }} />
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {rows.length} of {strings.length} strings{deobf ? ' (decoded)' : ' (enable deobfuscate to decode string arrays)'}
      </div>
    </div>
  );
}

const components = {
  jscode: () => <CodePane />,
  jsfunctions: () => <FunctionsPane />,
  jsstrings: () => <StringsPane />,
  agent: () => <AgentPane />,
};
const LAYOUT_KEY = 'kw.layout.js.v2';

function defaultLayout(a: DockviewApi) {
  a.clear();
  a.addPanel({ id: 'jscode', component: 'jscode', title: 'Code' });
  a.addPanel({ id: 'jsfunctions', component: 'jsfunctions', title: 'Functions', position: { referencePanel: 'jscode', direction: 'left' } });
  a.addPanel({ id: 'jsstrings', component: 'jsstrings', title: 'Strings', position: { referencePanel: 'jsfunctions', direction: 'within' } });
  a.addPanel({ id: 'agent', component: 'agent', title: 'Agent', position: { referencePanel: 'jscode', direction: 'right' } });
  const w = a.width || window.innerWidth;
  a.getPanel('jsfunctions')?.group.api.setSize({ width: Math.round(w * 0.22) });
  a.getPanel('agent')?.group.api.setSize({ width: Math.round(w * 0.28) });
  a.getPanel('jsfunctions')?.api.setActive();
  a.getPanel('jscode')?.api.setActive();
}

export function JsDock() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) return;
      if (js.dialog || js.commentDialog) return;
      if (e.key === ';' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        const f = functionAt(js.cursorLine);
        if (f) {
          e.preventDefault();
          setJs({ commentDialog: { line: f.line, label: f.label, comment: f.comment ?? '' } });
        }
        return;
      }
      if (e.key === 'Escape' || (e.altKey && e.key === 'ArrowLeft')) {
        const h = js.history;
        if (h.length) { setJs({ history: h.slice(0, -1) }); gotoLine(h[h.length - 1], false); }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);
  const onReady = (e: DockviewReadyEvent) => {
    let restored = false;
    try {
      const saved = localStorage.getItem(LAYOUT_KEY);
      if (saved) { e.api.fromJSON(JSON.parse(saved)); restored = e.api.panels.length > 0; }
    } catch { restored = false; }
    if (!restored) defaultLayout(e.api);
    e.api.onDidLayoutChange(() => {
      try { localStorage.setItem(LAYOUT_KEY, JSON.stringify(e.api.toJSON())); } catch { /* ignore */ }
    });
  };
  return (<>
    <DockviewReact components={components} onReady={onReady} theme={{ name: 'kw', className: 'dockview-theme-kw' }} />
    <JsRenameDialog />
    <JsCommentDialog />
  </>);
}

/** n on a variable: a new name, checked and saved by the server. */
function JsRenameDialog() {
  const d = useJs((s) => s.dialog);
  const deobf = useJs((s) => s.deobf);
  const [v, setV] = useState('');
  const [err, setErr] = useState('');
  useEffect(() => { if (d) { setV(d.binding.name ?? ''); setErr(''); } }, [d]);
  if (!d) return null;
  const close = () => setJs({ dialog: null });
  const ok = async () => {
    try {
      await jsApi.rename(d.line, d.col, v.trim(), deobf);
      close();
      await refreshJsView(deobf);
    } catch (e: any) { setErr(String(e.message ?? e)); }
  };
  const b = d.binding;
  return (
    <div className="modal-back" onMouseDown={(e) => { if (e.target === e.currentTarget) close(); }}
         onKeyDown={(e) => { if (e.key === 'Escape') close(); e.stopPropagation(); }}>
      <div className="modal">
        <h3>Rename {b.kind} {b.name}</h3>
        <div className="hint">{b.uses} use{b.uses === 1 ? '' : 's'}{b.original !== b.name ? ` · originally ${b.original}` : ''}</div>
        <input type="text" autoFocus value={v} onFocus={(e) => e.target.select()}
               onChange={(e) => setV(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') ok(); }} />
        <div className="hint">Empty restores the original name. Saved in the project; refused if it would change what any identifier refers to.</div>
        {err && <div className="warn">{err}</div>}
        <div className="actions"><button className="btn" onClick={close}>Cancel</button><button className="btn primary" onClick={ok}>OK</button></div>
      </div>
    </div>
  );
}

/** ; on a function: set or clear its header comment. */
function JsCommentDialog() {
  const d = useJs((s) => s.commentDialog);
  const deobf = useJs((s) => s.deobf);
  const [v, setV] = useState('');
  const [err, setErr] = useState('');
  useEffect(() => { if (d) { setV(d.comment); setErr(''); } }, [d]);
  if (!d) return null;
  const close = () => setJs({ commentDialog: null });
  const ok = async () => {
    try {
      await jsApi.comment(d.line, v.trim(), deobf);
      close();
      await refreshJsView(deobf);
    } catch (e: any) { setErr(String(e.message ?? e)); }
  };
  return (
    <div className="modal-back" onMouseDown={(e) => { if (e.target === e.currentTarget) close(); }}
         onKeyDown={(e) => { if (e.key === 'Escape') close(); e.stopPropagation(); }}>
      <div className="modal">
        <h3>Comment {d.label}</h3>
        <div className="hint">Shown as // lines above the function at line {d.line}. Empty removes it.</div>
        <input type="text" autoFocus value={v} placeholder="comment"
               onChange={(e) => setV(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') ok(); }} />
        {err && <div className="warn">{err}</div>}
        <div className="actions"><button className="btn" onClick={close}>Cancel</button><button className="btn primary" onClick={ok}>OK</button></div>
      </div>
    </div>
  );
}

export function useJsStatus() { return useJs((s) => s.status); }
