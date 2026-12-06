// Kraftwerk Studio for WebAssembly: Functions, WAT Disassembly View, Lifted
// output (Pseudo C, wasm IR, LLVM IR, LLVM IR -O2 with deobfuscation, MBA,
// start-function execution, and VM devirtualization toggles), Strings &
// Libraries, and the Agent.

import { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import { DockviewReact, type DockviewApi, type DockviewReadyEvent } from 'dockview';
import { AgentPane } from './AgentPane';
import { CodeView } from './CodeView';
import { VirtualList } from './VirtualList';
import { cLanguage, llvmLanguage, mlirLanguage, watLanguage } from '../lang/languages';

//===--- API ----------------------------------------------------------------===//

export interface WasmFunction {
  index: number;
  name: string;
  signature: string;
  imported: boolean;
  exported: boolean;
  size: number;
  insns: number;
}
export interface WasmWat { text: string; offsets: number[] }
export interface WasmLift {
  ok: boolean;
  pseudo: string;
  ir: string;
  llvm: string;
  llvmOpt: string;
  stats: string;
  error: string;
}
export interface WasmString { addr: string; value: string }
export interface WasmLibrary { kind: string; name: string; detail: string }

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  const data = await r.json();
  if (!r.ok) throw new Error(data?.error ?? r.statusText);
  return data as T;
}

export const wasmApi = {
  functions: () => call<WasmFunction[]>('/api/wasm/functions'),
  wat: (idx: number) => call<WasmWat>(`/api/wasm/wat?func=${idx}`),
  lift: (idx: number, deobf: boolean, mba: boolean, runStart: boolean, devirt: boolean) =>
    call<WasmLift>(
      `/api/wasm/lift?func=${idx}&deobf=${deobf ? 1 : 0}&mba=${mba ? 1 : 0}` +
      `&run_start=${runStart ? 1 : 0}&devirt=${devirt ? 1 : 0}`,
    ),
  strings: (runStart: boolean) => call<WasmString[]>(`/api/wasm/strings?run_start=${runStart ? 1 : 0}`),
  libraries: () => call<WasmLibrary[]>('/api/wasm/libraries'),
  rename: (index: number, name: string) =>
    call<{ ok: boolean }>('/api/wasm/rename', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ index, name }),
    }),
};

//===--- State --------------------------------------------------------------===//

type WasmTab = 'c' | 'ir' | 'llvm' | 'llvmOpt';

interface WasmState {
  functions: WasmFunction[];
  selected: number | null;
  watText: string;
  lift: WasmLift | null;
  strings: WasmString[];
  libraries: WasmLibrary[];
  tab: WasmTab;
  deobf: boolean;
  mba: boolean;
  runStart: boolean;
  devirt: boolean;
  busy: boolean;
  status: string;
  history: number[];
  renameDialog: WasmFunction | null;
}

let ws: WasmState = {
  functions: [],
  selected: null,
  watText: '',
  lift: null,
  strings: [],
  libraries: [],
  tab: 'c',
  deobf: true,
  mba: true,
  runStart: false,
  devirt: false,
  busy: false,
  status: '',
  history: [],
  renameDialog: null,
};

const listeners = new Set<() => void>();
function setWs(p: Partial<WasmState>) {
  ws = { ...ws, ...p };
  listeners.forEach((l) => l());
}
function useWs<T>(sel: (s: WasmState) => T): T {
  return useSyncExternalStore(
    (cb) => { listeners.add(cb); return () => listeners.delete(cb); },
    () => sel(ws),
  );
}

export async function refreshWasmFunctions() {
  try {
    const functions = await wasmApi.functions();
    setWs({ functions });
  } catch (e: any) {
    setWs({ status: String(e.message ?? e) });
  }
}

export async function selectWasmFunction(idx: number, push = true) {
  if (push && ws.selected !== null && ws.selected !== idx)
    setWs({ history: [...ws.history, ws.selected].slice(-100) });
  setWs({ selected: idx, busy: true });
  try {
    const fn = ws.functions.find((f) => f.index === idx);
    const [wat, lift] = await Promise.all([
      wasmApi.wat(idx),
      fn?.imported
        ? Promise.resolve<WasmLift>({
            ok: true, pseudo: `// imported function ${fn.name}${fn.signature}\n`,
            ir: '', llvm: '', llvmOpt: '', stats: 'imported', error: '',
          })
        : wasmApi.lift(idx, ws.deobf, ws.mba, ws.runStart, ws.devirt),
    ]);
    setWs({ watText: wat.text, lift, busy: false });
  } catch (e: any) {
    setWs({ status: String(e.message ?? e), busy: false });
  }
}

async function reliftSelected() {
  if (ws.selected === null) return;
  await selectWasmFunction(ws.selected, false);
}

export async function loadWasmSession(name: string) {
  setWs({
    functions: [], selected: null, watText: '', lift: null, strings: [], libraries: [],
    history: [], status: `Loading ${name}…`, busy: true,
  });
  try {
    const [functions, strings, libraries] = await Promise.all([
      wasmApi.functions(),
      wasmApi.strings(ws.runStart),
      wasmApi.libraries(),
    ]);
    const defined = functions.filter((f) => !f.imported);
    setWs({
      functions, strings, libraries, busy: false,
      status: `${name}: ${defined.length} defined functions (${functions.length - defined.length} imports)` +
              (libraries.length ? ` · ${libraries.map((l) => l.name).slice(0, 4).join(', ')}` : ''),
    });
    const first = defined.find((f) => f.exported) ?? defined[0] ?? functions[0];
    if (first) await selectWasmFunction(first.index, false);
  } catch (e: any) {
    setWs({ status: String(e.message ?? e), busy: false });
  }
}

export function wasmContext() {
  const f = ws.functions.find((x) => x.index === ws.selected);
  return {
    function: f ? `${f.name} (#${f.index})` : '',
    index: ws.selected ?? undefined,
    deobf: ws.deobf,
  };
}

export function useWasmStatus() { return useWs((s) => s.status); }

//===--- Panes --------------------------------------------------------------===//

function WasmFunctionsPane() {
  const functions = useWs((s) => s.functions);
  const selected = useWs((s) => s.selected);
  const [filter, setFilter] = useState('');
  const [hideImports, setHideImports] = useState(false);
  const rows = useMemo(() => {
    const f = filter.toLowerCase();
    return functions.filter((x) => {
      if (hideImports && x.imported) return false;
      if (!f) return true;
      return x.name.toLowerCase().includes(f) || String(x.index) === f;
    });
  }, [functions, filter, hideImports]);
  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="filter functions" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <label style={{ display: 'flex', alignItems: 'center', gap: 3, fontSize: 11 }} title="Hide imported functions">
          <input type="checkbox" checked={hideImports} onChange={(e) => setHideImports(e.target.checked)} />
          def
        </label>
        <span className="dim" style={{ fontSize: 12 }}>{rows.length}</span>
      </div>
      <div className="pane-body">
        <VirtualList count={rows.length} render={(i, style) => {
          const f = rows[i];
          const active = f.index === selected;
          return (
            <div key={f.index} style={style}
                 className={'xrow link mono' + (active ? ' active' : '')}
                 onClick={() => selectWasmFunction(f.index)}
                 title={`#${f.index} ${f.name} ${f.signature} (${f.size} B, ${f.insns} ops)`}>
              <span className="faddr" style={{ width: 42 }}>#{f.index}</span>
              <span className="fname">{f.name}</span>
              <span className="dim" style={{ fontSize: 11 }}>
                {f.exported ? 'exp' : f.imported ? 'imp' : `${f.size}B`}
              </span>
            </div>
          );
        }} />
      </div>
    </div>
  );
}

function WasmWatPane() {
  const watText = useWs((s) => s.watText);
  const selected = useWs((s) => s.selected);
  const functions = useWs((s) => s.functions);
  const busy = useWs((s) => s.busy);
  const cur = functions.find((f) => f.index === selected);
  return (
    <div className="pane">
      <div className="pane-header">
        <span className="mono" style={{ fontSize: 12 }}>
          {cur ? `#${cur.index} ${cur.name} ${cur.signature}` : 'No function selected'}
        </span>
        {cur && (
          <button className="btn ghost" style={{ marginLeft: 'auto', fontSize: 11 }}
                  onClick={() => setWs({ renameDialog: cur })} title="Rename function (n)">
            Rename
          </button>
        )}
      </div>
      <div className="pane-body">
        {watText
          ? <CodeView text={watText} language={watLanguage} />
          : <div className="empty">{busy ? 'Loading…' : 'Select a function'}</div>}
      </div>
    </div>
  );
}

function WasmLiftedPane() {
  const lift = useWs((s) => s.lift);
  const tab = useWs((s) => s.tab);
  const deobf = useWs((s) => s.deobf);
  const mba = useWs((s) => s.mba);
  const runStart = useWs((s) => s.runStart);
  const devirt = useWs((s) => s.devirt);
  const busy = useWs((s) => s.busy);

  const toggle = async (patch: Partial<Pick<WasmState, 'deobf' | 'mba' | 'runStart' | 'devirt'>>) => {
    setWs(patch);
    if (patch.runStart !== undefined) {
      wasmApi.strings(patch.runStart).then((strings) => setWs({ strings })).catch(() => {});
    }
    await reliftSelected();
  };

  let text = '';
  let lang = cLanguage;
  if (lift) {
    if (!lift.ok) {
      text = `// Lift failed: ${lift.error}\n`;
    } else if (tab === 'c') {
      text = lift.pseudo || '// (empty)\n';
      lang = cLanguage;
    } else if (tab === 'ir') {
      text = lift.ir || '// (empty)\n';
      lang = mlirLanguage;
    } else if (tab === 'llvm') {
      text = lift.llvm || '; (empty)\n';
      lang = llvmLanguage;
    } else {
      text = lift.llvmOpt || '; (empty)\n';
      lang = llvmLanguage;
    }
  }

  return (
    <div className="pane">
      <div className="pane-header tabs">
        <button className={'tab' + (tab === 'c' ? ' active' : '')} onClick={() => setWs({ tab: 'c' })}>Pseudo C</button>
        <button className={'tab' + (tab === 'ir' ? ' active' : '')} onClick={() => setWs({ tab: 'ir' })}>wasm IR</button>
        <button className={'tab' + (tab === 'llvm' ? ' active' : '')} onClick={() => setWs({ tab: 'llvm' })}>LLVM IR</button>
        <button className={'tab' + (tab === 'llvmOpt' ? ' active' : '')} onClick={() => setWs({ tab: 'llvmOpt' })}>LLVM -O2</button>
        <span style={{ flex: 1 }} />
        <label style={{ display: 'flex', alignItems: 'center', gap: 3, fontSize: 11 }}
               title="Run Wasm deobfuscation passes (shadow-stack promotion, unflatten br_table, opaque predicates)">
          <input type="checkbox" checked={deobf} disabled={busy}
                 onChange={(e) => toggle({ deobf: e.target.checked })} />
          deobf
        </label>
        <label style={{ display: 'flex', alignItems: 'center', gap: 3, fontSize: 11 }}
               title="Run SiMBA++ MBA simplification">
          <input type="checkbox" checked={mba} disabled={busy || !deobf}
                 onChange={(e) => toggle({ mba: e.target.checked })} />
          MBA
        </label>
        <label style={{ display: 'flex', alignItems: 'center', gap: 3, fontSize: 11 }}
               title="Run start / __wasm_call_ctors in sandboxed interpreter before lifting">
          <input type="checkbox" checked={runStart} disabled={busy}
                 onChange={(e) => toggle({ runStart: e.target.checked })} />
          start
        </label>
        <label style={{ display: 'flex', alignItems: 'center', gap: 3, fontSize: 11 }}
               title="Devirtualize bytecode interpreters running over constant data segments">
          <input type="checkbox" checked={devirt} disabled={busy}
                 onChange={(e) => toggle({ devirt: e.target.checked })} />
          devirt
        </label>
      </div>
      <div className="pane-body">
        {lift
          ? <CodeView text={text} language={lang} />
          : <div className="empty">{busy ? 'Lifting…' : 'Select a function'}</div>}
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {busy ? 'lifting…' : lift?.stats || 'ready'}
      </div>
    </div>
  );
}

function WasmStringsPane() {
  const strings = useWs((s) => s.strings);
  const libraries = useWs((s) => s.libraries);
  const runStart = useWs((s) => s.runStart);
  const [filter, setFilter] = useState('');
  const rows = useMemo(() => {
    const f = filter.toLowerCase();
    return f ? strings.filter((x) => x.value.toLowerCase().includes(f) || x.addr.toLowerCase().includes(f)) : strings;
  }, [strings, filter]);
  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="Filter strings…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <span className="dim" style={{ fontSize: 12 }}>{rows.length}</span>
      </div>
      {libraries.length > 0 && (
        <div className="pane-header" style={{ flexWrap: 'wrap', gap: 6, fontSize: 11, color: 'var(--fg-dim)' }}>
          {libraries.map((l, i) => (
            <span key={i} title={l.detail} style={{ padding: '1px 5px', border: '1px solid var(--border)', borderRadius: 3 }}>
              {l.kind}: {l.name}
            </span>
          ))}
        </div>
      )}
      <div className="pane-body mono">
        <VirtualList count={rows.length} render={(i, style) => {
          const s = rows[i];
          return (
            <div key={i} style={style} className="xrow mono" title={`${s.addr}: ${s.value}`}>
              <span className="faddr" style={{ width: 72 }}>{s.addr}</span>
              <span className="fname">{JSON.stringify(s.value)}</span>
            </div>
          );
        }} />
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {rows.length} of {strings.length} strings{runStart ? ' (after start/ctors)' : ' (static data segments)'}
      </div>
    </div>
  );
}

const components = {
  wasmfunctions: () => <WasmFunctionsPane />,
  wasmstrings: () => <WasmStringsPane />,
  wasmwat: () => <WasmWatPane />,
  wasmlift: () => <WasmLiftedPane />,
  agent: () => <AgentPane />,
};

const LAYOUT_KEY = 'kw.layout.wasm.v1';

function defaultLayout(a: DockviewApi) {
  a.clear();
  a.addPanel({ id: 'wasmwat', component: 'wasmwat', title: 'Disassembly View (WAT)' });
  a.addPanel({ id: 'wasmfunctions', component: 'wasmfunctions', title: 'Functions', position: { referencePanel: 'wasmwat', direction: 'left' } });
  a.addPanel({ id: 'wasmstrings', component: 'wasmstrings', title: 'Strings', position: { referencePanel: 'wasmfunctions', direction: 'within' } });
  a.addPanel({ id: 'wasmlift', component: 'wasmlift', title: 'Lifted', position: { referencePanel: 'wasmwat', direction: 'right' } });
  a.addPanel({ id: 'agent', component: 'agent', title: 'Agent', position: { referencePanel: 'wasmlift', direction: 'below' }, initialHeight: 340 });
  const w = a.width || window.innerWidth;
  a.getPanel('wasmfunctions')?.group.api.setSize({ width: Math.round(w * 0.22) });
  a.getPanel('wasmlift')?.group.api.setSize({ width: Math.round(w * 0.42) });
  a.getPanel('wasmfunctions')?.api.setActive();
  a.getPanel('wasmwat')?.api.setActive();
}

export function WasmDock() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT')) return;
      if (ws.renameDialog) return;
      if (e.key === 'n' && !e.ctrlKey && !e.metaKey && !e.altKey) {
        const cur = ws.functions.find((f) => f.index === ws.selected);
        if (cur) {
          e.preventDefault();
          setWs({ renameDialog: cur });
        }
      } else if (e.key === 'Escape' || (e.altKey && e.key === 'ArrowLeft')) {
        const h = ws.history;
        if (h.length) {
          setWs({ history: h.slice(0, -1) });
          selectWasmFunction(h[h.length - 1], false);
        }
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

  return (
    <>
      <DockviewReact components={components} onReady={onReady} theme={{ name: 'kw', className: 'dockview-theme-kw' }} />
      <WasmRenameDialog />
    </>
  );
}

function WasmRenameDialog() {
  const fn = useWs((s) => s.renameDialog);
  const [v, setV] = useState('');
  const [err, setErr] = useState('');
  useEffect(() => { if (fn) { setV(fn.name); setErr(''); } }, [fn]);
  if (!fn) return null;
  const close = () => setWs({ renameDialog: null });
  const ok = async () => {
    try {
      await wasmApi.rename(fn.index, v.trim());
      close();
      await refreshWasmFunctions();
      if (ws.selected === fn.index) await selectWasmFunction(fn.index, false);
    } catch (e: any) {
      setErr(String(e.message ?? e));
    }
  };
  return (
    <div className="modal-back" onMouseDown={(e) => { if (e.target === e.currentTarget) close(); }}
         onKeyDown={(e) => { if (e.key === 'Escape') close(); e.stopPropagation(); }}>
      <div className="modal">
        <h3>Rename function #{fn.index}</h3>
        <div className="hint">{fn.signature}</div>
        <input type="text" autoFocus value={v} onFocus={(e) => e.target.select()}
               onChange={(e) => setV(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') ok(); }} />
        <div className="hint">Empty restores the default name. Saved in the project database.</div>
        {err && <div className="warn">{err}</div>}
        <div className="actions">
          <button className="btn" onClick={close}>Cancel</button>
          <button className="btn primary" onClick={ok}>OK</button>
        </div>
      </div>
    </div>
  );
}
