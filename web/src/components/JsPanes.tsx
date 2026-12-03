// Kraftwerk Studio for JavaScript: the formatted program (with the names
// given so far), its functions, and the agent. n on a variable renames it
// (checked by the server's scope analysis: a rename never changes what any
// identifier refers to); names are saved in the project database. Its own
// docking layout.

import { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { DockviewReact, type DockviewApi, type DockviewReadyEvent } from 'dockview';
import { AgentPane } from './AgentPane';
import { CodeView } from './CodeView';
import { VirtualList } from './VirtualList';
import { jsLanguage } from '../lang/languages';

//===--- API ----------------------------------------------------------------===//

export interface JsFunction { label: string; line: number; params: number }
export interface JsBinding { variable: boolean; name?: string; original?: string; kind?: string; uses?: number; renamable?: boolean; reason?: string }

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  const data = await r.json();
  if (!r.ok) throw new Error(data?.error ?? r.statusText);
  return data as T;
}

export const jsApi = {
  view: () => call<{ text: string; functions: JsFunction[] }>('/api/js/view'),
  binding: (line: number, col: number) => call<JsBinding>(`/api/js/binding?line=${line}&col=${col}`),
  rename: (line: number, col: number, name: string) =>
    call<{ ok: boolean }>('/api/js/rename', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ line, col, name }),
    }),
};

//===--- State --------------------------------------------------------------===//

interface JsState {
  text: string;
  functions: JsFunction[];
  status: string;
  /** Where the view should scroll (seq: scroll again to the same line). */
  scroll: { line: number; seq: number } | undefined;
  cursorLine: number;
  history: number[];
  dialog: { line: number; col: number; binding: JsBinding } | null;
}

let js: JsState = { text: '', functions: [], status: '', scroll: undefined, cursorLine: 1, history: [], dialog: null };
const listeners = new Set<() => void>();
function setJs(p: Partial<JsState>) { js = { ...js, ...p }; listeners.forEach((l) => l()); }
function useJs<T>(sel: (s: JsState) => T): T {
  return useSyncExternalStore((cb) => { listeners.add(cb); return () => listeners.delete(cb); }, () => sel(js));
}

/** Reloads the formatted view (after renames). */
export async function refreshJsView() {
  try {
    const v = await jsApi.view();
    setJs({ text: v.text, functions: v.functions });
  } catch (e: any) { setJs({ status: String(e.message ?? e) }); }
}

export async function loadJsSession(name: string) {
  setJs({ text: '', functions: [], history: [], status: `Loading ${name}…`, cursorLine: 1 });
  await refreshJsView();
  const lines = js.text.split('\n').length - 1;
  setJs({ status: `${name}: ${lines} lines, ${js.functions.length} functions` });
  const q = new URLSearchParams(location.search);
  const line = Number(q.get('line'));
  if (line > 0) gotoLine(line);
}

export function gotoLine(line: number, push = true) {
  if (push && js.cursorLine && js.cursorLine !== line) setJs({ history: [...js.history, js.cursorLine].slice(-100) });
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
  return { line: js.cursorLine, function: f?.label ?? '' };
}

//===--- Panes --------------------------------------------------------------===//

function CodePane() {
  const text = useJs((s) => s.text);
  const scroll = useJs((s) => s.scroll);
  const onRename = async (word: string, line: number, col: number) => {
    try {
      const b = await jsApi.binding(line, col);
      if (!b.variable) { setJs({ status: `${word}: ${b.reason}` }); return; }
      if (!b.renamable) { setJs({ status: `${b.name}: ${b.reason}` }); return; }
      setJs({ dialog: { line, col, binding: b } });
    } catch (e: any) { setJs({ status: String(e.message ?? e) }); }
  };
  return (
    <div className="pane">
      {text ? <CodeView text={text} language={jsLanguage} onRenameWord={onRename} scrollToLine={scroll}
                        onCursorLine={(l) => { js = { ...js, cursorLine: l }; }} />
            : <div className="empty">…</div>}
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
            <div key={i} style={style} className="xrow link mono" onClick={() => gotoLine(f.line)} title={`line ${f.line}`}>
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

const components = {
  jscode: () => <CodePane />,
  jsfunctions: () => <FunctionsPane />,
  agent: () => <AgentPane />,
};
const LAYOUT_KEY = 'kw.layout.js.v1';

function defaultLayout(a: DockviewApi) {
  a.clear();
  a.addPanel({ id: 'jscode', component: 'jscode', title: 'Code' });
  a.addPanel({ id: 'jsfunctions', component: 'jsfunctions', title: 'Functions', position: { referencePanel: 'jscode', direction: 'left' } });
  a.addPanel({ id: 'agent', component: 'agent', title: 'Agent', position: { referencePanel: 'jscode', direction: 'right' } });
  const w = a.width || window.innerWidth;
  a.getPanel('jsfunctions')?.group.api.setSize({ width: Math.round(w * 0.2) });
  a.getPanel('agent')?.group.api.setSize({ width: Math.round(w * 0.28) });
  a.getPanel('jscode')?.api.setActive();
}

export function JsDock() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) return;
      if (js.dialog) return;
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
  </>);
}

/** n on a variable: a new name, checked and saved by the server. */
function JsRenameDialog() {
  const d = useJs((s) => s.dialog);
  const [v, setV] = useState('');
  const [err, setErr] = useState('');
  useEffect(() => { if (d) { setV(d.binding.name ?? ''); setErr(''); } }, [d]);
  if (!d) return null;
  const close = () => setJs({ dialog: null });
  const ok = async () => {
    try {
      await jsApi.rename(d.line, d.col, v.trim());
      close();
      await refreshJsView();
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

export function useJsStatus() { return useJs((s) => s.status); }
