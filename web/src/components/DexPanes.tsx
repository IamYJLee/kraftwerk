// Kraftwerk Studio for DEX/APK: classes tree, per-method views (Java-like
// pseudocode, smali, jir, JNI C, dex dialect) with a deobfuscation switch,
// cross references and string literals. Its own docking layout.

import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { DockviewReact, type DockviewApi, type DockviewReadyEvent, type IDockviewPanelProps } from 'dockview';
import { AgentPane } from './AgentPane';
import { CodeView } from './CodeView';
import { VirtualList } from './VirtualList';
import { asmLanguage, cLanguage, llvmLanguage, mlirLanguage } from '../lang/languages';
// Only used inside event handlers: store.ts imports this module, so nothing
// from the store may run while this module is being evaluated.
import { loadSession } from '../store';

//===--- API ----------------------------------------------------------------===//

export interface DexMethod { name: string; proto: string; access: number; hasCode: boolean }
export interface DexClass { d: string; a: number; s: string; src: string; methods: DexMethod[]; fields: [string, string][] }
export interface DecryptedMark { line: number; col: number; len: number; method: string }
export interface DexView { text: string; error: string; stats: string; seconds: number; decrypted?: DecryptedMark[] }
export interface DexRef { method: string; pc: number; kind: string }

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url);
  const data = await r.json();
  if (!r.ok) throw new Error(data?.error ?? r.statusText);
  return data as T;
}

export const dexApi = {
  classes: async () => {
    const rows = await get<{ d: string; a: number; s: string; src: string; m: [string, string, number, boolean][]; f: [string, string][] }[]>('/api/dex/classes');
    return rows.map((c) => ({ d: c.d, a: c.a, s: c.s, src: c.src, fields: c.f,
      methods: c.m.map(([name, proto, access, hasCode]) => ({ name, proto, access, hasCode })) }) as DexClass);
  },
  view: (sym: string, view: string, deobf: boolean) =>
    get<DexView>(`/api/dex/view?sym=${encodeURIComponent(sym)}&view=${view}&deobf=${deobf ? 1 : 0}`),
  xrefs: (ref: string) => get<{ refs: DexRef[]; callees: string[] }>(`/api/dex/xrefs?ref=${encodeURIComponent(ref)}`),
  strings: () => get<[string, string, number][]>('/api/dex/strings'),
  annotations: () => get<{ names: Record<string, string>; comments: Record<string, string> }>('/api/dex/annotations'),
  annotate: async (sym: string, p: { name?: string; comment?: string }) => {
    const r = await fetch('/api/dex/annotate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ sym, ...p }) });
    const data = await r.json();
    if (!r.ok) throw new Error(data?.error ?? r.statusText);
  },
};

//===--- State --------------------------------------------------------------===//

type Tab = 'java' | 'smali' | 'jir' | 'jni' | 'llvm' | 'llvm-opt' | 'dex';
interface DexState {
  classes: DexClass[];
  sym: string | null;
  tab: Tab;
  deobf: boolean;
  history: string[];
  status: string;
  /** Project database: user names and comments by symbol. */
  names: Record<string, string>;
  comments: Record<string, string>;
  /** Bumped when names or comments change (views print them). */
  rev: number;
  dialog: { kind: 'rename' | 'comment'; sym: string } | null;
}

let ds: DexState = {
  classes: [], sym: null, tab: 'java',
  deobf: (() => { try { return localStorage.getItem('kw.dex.deobf') === '1'; } catch { return false; } })(),
  history: [], status: '', names: {}, comments: {}, rev: 0, dialog: null,
};
const listeners = new Set<() => void>();
function setDex(p: Partial<DexState>) { ds = { ...ds, ...p }; listeners.forEach((l) => l()); }
function useDex<T>(sel: (s: DexState) => T): T {
  return useSyncExternalStore((cb) => { listeners.add(cb); return () => listeners.delete(cb); }, () => sel(ds));
}

export async function refreshDexAnnotations() {
  try {
    const a = await dexApi.annotations();
    setDex({ names: a.names, comments: a.comments, rev: ds.rev + 1 });
  } catch { /* no DEX session */ }
}

/** "Cls.method" with user names where there are any. */
export function symLabel(sym: string) {
  const [cls, member = ''] = sym.split('->');
  const c = ds.names[cls] ?? className(cls);
  if (!member) return c;
  const m = ds.names[sym] ?? member.split('(')[0].split(':')[0];
  return `${c}.${m}`;
}

export async function loadDexSession(name: string) {
  setDex({ classes: [], sym: null, history: [], names: {}, comments: {}, status: `Loading ${name}…` });
  refreshDexAnnotations();
  const classes = await dexApi.classes();
  const methods = classes.reduce((n, c) => n + c.methods.length, 0);
  setDex({ classes, status: `${name}: ${classes.length} classes, ${methods} methods` });
  // Deep links: ?sym=LCls;->m(...)R opens a method, dexview= picks the tab
  // (java, smali, jir, jni, llvm, llvm-opt, dex), deobf=1|0.
  const q = new URLSearchParams(location.search);
  if (q.has('deobf')) setDex({ deobf: q.get('deobf') === '1' });
  const tab = q.get('dexview');
  if (tab) setDex({ tab: tab as Tab });
  const sym = q.get('sym');
  if (sym) openMethod(sym);
}

/** Where the user is in the DEX view (agent context). */
export function dexContext() { return { method: ds.sym ?? undefined, view: ds.tab }; }

export function openMethod(sym: string, push = true) {
  if (push && ds.sym && ds.sym !== sym) setDex({ history: [...ds.history, ds.sym].slice(-100) });
  setDex({ sym });
}

/** "La/b/C$D;" -> "a.b.C$D" */
export function className(d: string) {
  return d.startsWith('L') && d.endsWith(';') ? d.slice(1, -1).replace(/\//g, '.') : d;
}

function modifiers(a: number) {
  const m: string[] = [];
  if (a & 0x1) m.push('public');
  if (a & 0x2) m.push('private');
  if (a & 0x4) m.push('protected');
  if (a & 0x8) m.push('static');
  if (a & 0x10) m.push('final');
  if (a & 0x100) m.push('native');
  if (a & 0x400) m.push('abstract');
  if (a & 0x1000) m.push('synthetic');
  return m.join(' ');
}

//===--- Panes --------------------------------------------------------------===//

/** Packages, classes and their methods; filter matches classes or methods. */
function ClassesPane() {
  const classes = useDex((s) => s.classes);
  const sym = useDex((s) => s.sym);
  const names = useDex((s) => s.names);
  const comments = useDex((s) => s.comments);
  const [filter, setFilter] = useState('');
  const [open, setOpen] = useState<Set<string>>(new Set());

  const rows = useMemo(() => {
    const f = filter.toLowerCase();
    const out: { kind: 'class' | 'method'; cls: DexClass; m?: DexMethod; sym?: string }[] = [];
    for (const c of classes) {
      const cn = (className(c.d) + ' ' + (names[c.d] ?? '')).toLowerCase();
      const ms = f && !cn.includes(f)
        ? c.methods.filter((m) => (m.name + ' ' + (names[`${c.d}->${m.name}${m.proto}`] ?? '')).toLowerCase().includes(f))
        : c.methods;
      if (f && !cn.includes(f) && ms.length === 0) continue;
      out.push({ kind: 'class', cls: c });
      if (open.has(c.d) || (f && !cn.includes(f)))
        for (const m of ms) out.push({ kind: 'method', cls: c, m, sym: `${c.d}->${m.name}${m.proto}` });
    }
    return out;
  }, [classes, filter, open, names]);

  const toggle = (d: string) => setOpen((o) => { const n = new Set(o); n.has(d) ? n.delete(d) : n.add(d); return n; });

  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="Filter classes and methods…" value={filter} onChange={(e) => setFilter(e.target.value)}
               title="Right-click a class or method to rename it; n renames and ; comments the current method" />
      </div>
      <div className="pane-body mono">
        {classes.length === 0 ? <div className="empty">No classes</div> : (
          <VirtualList count={rows.length} render={(i, style) => {
            const r = rows[i];
            if (r.kind === 'class') {
              const isOpen = open.has(r.cls.d);
              return (
                <div key={r.cls.d} style={style} className="vrow frow" onClick={() => toggle(r.cls.d)}
                     onContextMenu={(e) => { e.preventDefault(); setDex({ dialog: { kind: 'rename', sym: r.cls.d } }); }}
                     title={`${modifiers(r.cls.a)} ${className(r.cls.d)}\nextends ${className(r.cls.s)}\n${r.cls.methods.length} methods, ${r.cls.fields.length} fields${r.cls.src ? '\nsource: ' + r.cls.src : ''}${comments[r.cls.d] ? '\n// ' + comments[r.cls.d] : ''}\nright-click: rename`}>
                  <span style={{ width: 14, display: 'inline-block' }}>{isOpen ? '▾' : '▸'}</span>
                  {names[r.cls.d]
                    ? <span className="fname">{names[r.cls.d]} <span style={{ color: 'var(--fg-dim)' }}>{className(r.cls.d)}</span></span>
                    : <span className="fname">{className(r.cls.d)}</span>}
                </div>
              );
            }
            const current = r.sym === sym;
            return (
              <div key={r.sym} style={style} className={'vrow frow' + (current ? ' cursor current' : '')}
                   onClick={() => openMethod(r.sym!)}
                   onContextMenu={(e) => { e.preventDefault(); setDex({ dialog: { kind: 'rename', sym: r.sym! } }); }}
                   title={`${modifiers(r.m!.access)} ${r.m!.name}${r.m!.proto}${r.m!.hasCode ? '' : '\n(no code)'}${comments[r.sym!] ? '\n// ' + comments[r.sym!] : ''}\nright-click: rename`}>
                <span style={{ width: 28, display: 'inline-block' }} />
                <span className="fname" style={{ opacity: r.m!.hasCode ? 1 : 0.55 }}>{names[r.sym!] ?? r.m!.name}<span style={{ color: 'var(--fg-dim)' }}>{names[r.sym!] ? ` ${r.m!.name}` : ''}{r.m!.proto}</span></span>
              </div>
            );
          }} />
        )}
      </div>
    </div>
  );
}

const TABS: { id: Tab; label: string }[] = [
  { id: 'java', label: 'Java' }, { id: 'smali', label: 'Smali' }, { id: 'jir', label: 'jir' },
  { id: 'jni', label: 'JNI C' }, { id: 'llvm', label: 'LLVM IR' }, { id: 'llvm-opt', label: 'LLVM IR -O2' },
  { id: 'dex', label: 'dex' },
];

function CodePane() {
  const sym = useDex((s) => s.sym);
  const tab = useDex((s) => s.tab);
  const deobf = useDex((s) => s.deobf);
  const rev = useDex((s) => s.rev);
  useDex((s) => s.names);
  const [view, setView] = useState<DexView | null>(null);
  const [busy, setBusy] = useState(false);
  const req = useRef(0);

  useEffect(() => {
    if (!sym) { setView(null); return; }
    const id = ++req.current;
    setBusy(true);
    dexApi.view(sym, tab, deobf && tab !== 'smali' && tab !== 'dex')
      .then((v) => { if (id === req.current) setView(v); })
      .catch((e) => { if (id === req.current) setView({ text: '', error: String(e.message ?? e), stats: '', seconds: 0 }); })
      .finally(() => { if (id === req.current) setBusy(false); });
  }, [sym, tab, deobf, rev]);

  // Strings that were encrypted in the DEX (decrypted by the deobfuscator).
  const marks = useMemo(() => (view?.decrypted ?? []).map((m) => ({
    line: m.line, col: m.col, len: m.len, className: 'cm-decrypted',
    title: `decrypted string: encrypted in the DEX, decrypted by ${m.method}`,
  })), [view]);
  const lang = tab === 'java' || tab === 'jni' ? cLanguage : tab === 'smali' ? asmLanguage : tab.startsWith('llvm') ? llvmLanguage : mlirLanguage;
  return (
    <div className="pane">
      <div className="pane-header tabs">
        {TABS.map((t) => (
          <button key={t.id} className={'tab' + (tab === t.id ? ' active' : '')} onClick={() => setDex({ tab: t.id })}>{t.label}</button>
        ))}
        <label style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 4 }}
               title="String decryption, control-flow unflattening, opaque predicates, MBA and reflection (Java, jir, JNI C)">
          <input type="checkbox" checked={deobf}
                 onChange={(e) => { try { localStorage.setItem('kw.dex.deobf', e.target.checked ? '1' : '0'); } catch { /* */ } setDex({ deobf: e.target.checked }); }} />
          deobfuscate
        </label>
      </div>
      <div className="pane-body">
        {!sym ? <div className="empty">Select a method</div>
          : view?.error ? <div className="empty">{view.error}</div>
          : view ? <CodeView text={view.text} language={lang} marks={marks} /> : <div className="empty">…</div>}
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {sym ? (ds.names[sym] ? `${symLabel(sym)} · ${sym}` : sym) : ''}{busy ? ' · working…' : view ? ` · ${view.seconds.toFixed(2)}s` : ''}{view?.stats ? ' · ' + view.stats : ''}{view?.decrypted?.length ? ` · ${view.decrypted.length} decrypted strings marked` : ''}
      </div>
    </div>
  );
}

function XrefsPane() {
  const sym = useDex((s) => s.sym);
  useDex((s) => s.names);
  const [data, setData] = useState<{ refs: DexRef[]; callees: string[] } | null>(null);
  useEffect(() => {
    if (!sym) { setData(null); return; }
    dexApi.xrefs(sym).then(setData).catch(() => setData(null));
  }, [sym]);
  const known = (s: string) => ds.classes.some((c) => s.startsWith(c.d + '->'));
  return (
    <div className="pane">
      <div className="pane-body mono">
        {!data ? <div className="empty">Select a method</div> : (<>
          <div className="xhead">Called from ({data.refs.length})</div>
          {data.refs.length === 0 && <div className="xrow dim"><span className="fname">no callers in this program</span></div>}
          {data.refs.map((r, i) => (
            <div key={i} className="xrow link" onClick={() => openMethod(r.method)} title={`${r.method}\npc ${r.pc.toString(16)}`}>
              <span className="faddr">{r.pc.toString(16).padStart(4, '0')}</span><span className="fname">{symLabel(r.method)}</span>
            </div>
          ))}
          <div className="xhead">Calls ({data.callees.length})</div>
          {data.callees.length === 0 && <div className="xrow dim"><span className="fname">no calls</span></div>}
          {data.callees.map((c) => (
            <div key={c} className={'xrow' + (known(c) ? ' link' : ' dim')} title={known(c) ? c : `${c}\n(not in this program)`}
                 onClick={() => known(c) && openMethod(c)}>
              <span className="fname">{known(c) ? symLabel(c) : c}</span>
            </div>
          ))}
        </>)}
      </div>
    </div>
  );
}

function StringsPane() {
  const [rows, setRows] = useState<[string, string, number][]>([]);
  const [filter, setFilter] = useState('');
  const classes = useDex((s) => s.classes);
  useEffect(() => { if (classes.length) dexApi.strings().then(setRows).catch(() => setRows([])); }, [classes]);
  const shown = useMemo(() => {
    const f = filter.toLowerCase();
    return f ? rows.filter((r) => r[0].toLowerCase().includes(f) || r[1].toLowerCase().includes(f)) : rows;
  }, [rows, filter]);
  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="Filter strings…" value={filter} onChange={(e) => setFilter(e.target.value)} />
      </div>
      <div className="pane-body mono">
        <VirtualList count={shown.length} render={(i, style) => {
          const [text, method] = shown[i];
          return (
            <div key={i} style={style} className="vrow frow" onClick={() => openMethod(method)} title={method}>
              <span className="fname">{JSON.stringify(text)}</span>
            </div>
          );
        }} />
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {shown.length} of {rows.length} literals (encrypted strings appear after deobfuscation in the views)
      </div>
    </div>
  );
}

//===--- Native libraries ---------------------------------------------------===//

interface NativeLib { entry: string; abi: string; size: number }

function NativeLibsPane() {
  const [libs, setLibs] = useState<NativeLib[] | null>(null);
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState('');
  useEffect(() => {
    get<NativeLib[]>('/api/dex/native-libs').then(setLibs).catch((e) => setErr(String(e.message ?? e)));
  }, []);
  const open = async (l: NativeLib) => {
    setBusy(l.entry);
    setErr('');
    try {
      const r = await fetch('/api/dex/open-native', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ entry: l.entry }),
      });
      const data = await r.json();
      if (!r.ok) throw new Error(data?.error ?? r.statusText);
      await loadSession(data);
    } catch (e: any) {
      setErr(String(e.message ?? e));
    } finally {
      setBusy('');
    }
  };
  return (
    <div className="pane">
      <div className="pane-body mono">
        {err && <div className="error-box">{err}</div>}
        {!libs ? <div className="empty">…</div>
          : libs.length === 0 ? <div className="empty">No native libraries (lib/&lt;abi&gt;/*.so) in this file</div>
          : libs.map((l) => (
            <div key={l.entry} className="xrow link" title={`Open ${l.entry} as a native session (Java_* exports get JNI prototypes from this app's native methods)`}
                 onClick={() => !busy && open(l)}>
              <span className="faddr">{l.abi}</span>
              <span className="fname">{l.entry.split('/').pop()}</span>
              <span style={{ color: 'var(--fg-dim)' }}> {(l.size / 1024).toFixed(0)} KB{busy === l.entry ? ' · opening…' : ''}</span>
            </div>
          ))}
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        Click a library to lift it (the APK stays in Recent).
      </div>
    </div>
  );
}

//===--- Layout -------------------------------------------------------------===//

const components: Record<string, React.FunctionComponent<IDockviewPanelProps>> = {
  classes: () => <ClassesPane />,
  dexstrings: () => <StringsPane />,
  code: () => <CodePane />,
  dexxrefs: () => <XrefsPane />,
  agent: () => <AgentPane />,
  nativelibs: () => <NativeLibsPane />,
};
const LAYOUT_KEY = 'kw.layout.dex.v3';

function defaultLayout(a: DockviewApi) {
  a.clear();
  a.addPanel({ id: 'code', component: 'code', title: 'Method' });
  a.addPanel({ id: 'classes', component: 'classes', title: 'Classes', position: { referencePanel: 'code', direction: 'left' } });
  a.addPanel({ id: 'dexstrings', component: 'dexstrings', title: 'Strings', position: { referencePanel: 'classes', direction: 'within' } });
  a.addPanel({ id: 'nativelibs', component: 'nativelibs', title: 'Native libs', position: { referencePanel: 'classes', direction: 'within' } });
  a.addPanel({ id: 'dexxrefs', component: 'dexxrefs', title: 'Xrefs', position: { referencePanel: 'code', direction: 'right' } });
  a.addPanel({ id: 'agent', component: 'agent', title: 'Agent', position: { referencePanel: 'dexxrefs', direction: 'within' } });
  a.getPanel('dexxrefs')?.api.setActive();
  const w = a.width || window.innerWidth;
  a.getPanel('classes')?.group.api.setSize({ width: Math.round(w * 0.25) });
  a.getPanel('dexxrefs')?.group.api.setSize({ width: Math.round(w * 0.22) });
  a.getPanel('classes')?.api.setActive();
}

export function DexDock() {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA')) return;
      if (ds.dialog) return;
      if ((e.key === 'n' || e.key === ';') && ds.sym && !e.ctrlKey && !e.metaKey && !e.altKey) {
        e.preventDefault();
        setDex({ dialog: { kind: e.key === 'n' ? 'rename' : 'comment', sym: ds.sym } });
        return;
      }
      if (e.key === 'Escape' || (e.altKey && e.key === 'ArrowLeft')) {
        const h = ds.history;
        if (h.length) { setDex({ history: h.slice(0, -1) }); openMethod(h[h.length - 1], false); }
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
    <DexTextDialog />
  </>);
}

/** Rename or comment a class, method or field (saved in the project database). */
function DexTextDialog() {
  const d = useDex((s) => s.dialog);
  const [v, setV] = useState('');
  const [err, setErr] = useState('');
  useEffect(() => {
    if (d) { setV((d.kind === 'rename' ? ds.names[d.sym] : ds.comments[d.sym]) ?? ''); setErr(''); }
  }, [d]);
  if (!d) return null;
  const close = () => setDex({ dialog: null });
  const ok = async () => {
    try {
      await dexApi.annotate(d.sym, d.kind === 'rename' ? { name: v.trim() } : { comment: v });
      close();
      await refreshDexAnnotations();
    } catch (e: any) { setErr(String(e.message ?? e)); }
  };
  return (
    <div className="modal-back" onMouseDown={(e) => { if (e.target === e.currentTarget) close(); }}
         onKeyDown={(e) => { if (e.key === 'Escape') close(); e.stopPropagation(); }}>
      <div className="modal">
        <h3>{d.kind === 'rename' ? 'Rename' : 'Comment'} {symLabel(d.sym)}</h3>
        <div className="hint" style={{ wordBreak: 'break-all' }}>{d.sym}</div>
        <input type="text" autoFocus value={v} placeholder={d.kind === 'rename' ? 'Java identifier' : 'comment'}
               onChange={(e) => setV(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter') ok(); }} />
        <div className="hint">Empty removes the {d.kind === 'rename' ? 'name' : 'comment'}.</div>
        {err && <div className="warn">{err}</div>}
        <div className="actions"><button className="btn" onClick={close}>Cancel</button><button className="btn primary" onClick={ok}>OK</button></div>
      </div>
    </div>
  );
}

export function useDexStatus() { return useDex((s) => s.status); }
