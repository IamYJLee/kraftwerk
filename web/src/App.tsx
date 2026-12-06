import { COPYRIGHT } from './components/Logo';
import { useEffect, useRef } from 'react';
import { DockviewReact, type DockviewApi, type DockviewReadyEvent, type IDockviewPanelProps } from 'dockview';
import { api, big, hex } from './api';
import {
  THEMES, type ThemeName, runCveCheck, applyTheme, getState, goBack, goForward, liftCurrent, loadSession, setPaneFocus, setState, useStore, displayName, pollAnalysis, openFunction, setLiftOptions,
} from './store';
import { Toolbar } from './components/Toolbar';
import { FunctionsPane } from './components/FunctionsPane';
import { DisasmPane, openXrefs } from './components/DisasmPane';
import { HexPane } from './components/HexPane';
import { OutputPane } from './components/OutputPane';
import { AgentPane } from './components/AgentPane';
import { StringsPane, XrefsPane } from './components/SmallPanes';
import { Dialogs } from './components/Dialogs';
import { PatchPane } from './components/PatchPane';
import { GraphPane } from './components/GraphPane';
import { ImportsPane, ExportsPane } from './components/ImportsPane';
import { DexDock } from './components/DexPanes';
import { JsDock, useJsStatus } from './components/JsPanes';
import { WasmDock, useWasmStatus } from './components/WasmPanes';
import { JobsPane } from './components/JobsPane';
import { CvePane } from './components/CvePane';
import { CveDiffPopup } from './components/CveBubble';

const components: Record<string, React.FunctionComponent<IDockviewPanelProps>> = {
  functions: () => <FunctionsPane />,
  strings: () => <StringsPane />,
  disasm: () => <DisasmPane />,
  hex: () => <HexPane />,
  xrefs: () => <XrefsPane />,
  output: () => <OutputPane />,
  agent: () => <AgentPane />,
  patch: () => <PatchPane />,
  graph: () => <GraphPane />,
  imports: () => <ImportsPane />,
  exports: () => <ExportsPane />,
  jobs: () => <JobsPane />,
  cve: () => <CvePane />,
};

const LAYOUT_KEY = 'kw.layout.v2'; // v2: the Jobs pane

export const PANES: { id: string; title: string; place: () => any }[] = [
  { id: 'disasm', title: 'Disassembly View', place: () => undefined },
  { id: 'graph', title: 'Graph', place: () => ({ referencePanel: 'disasm', direction: 'within' }) },
  { id: 'functions', title: 'Functions', place: () => ({ referencePanel: 'disasm', direction: 'left' }) },
  { id: 'strings', title: 'Strings', place: () => ({ referencePanel: 'functions', direction: 'within' }) },
  { id: 'imports', title: 'Imports', place: () => ({ referencePanel: 'functions', direction: 'within' }) },
  { id: 'exports', title: 'Exports', place: () => ({ referencePanel: 'functions', direction: 'within' }) },
  { id: 'output', title: 'Lifted', place: () => ({ referencePanel: 'disasm', direction: 'right' }) },
  { id: 'hex', title: 'Hex View', place: () => ({ referencePanel: 'disasm', direction: 'below' }) },
  { id: 'xrefs', title: 'Xrefs', place: () => ({ referencePanel: 'hex', direction: 'within' }) },
  { id: 'jobs', title: 'Jobs', place: () => ({ referencePanel: 'hex', direction: 'within' }) },
  { id: 'agent', title: 'Agent', place: () => ({ referencePanel: 'output', direction: 'below' }) },
  { id: 'patch', title: 'Patch', place: () => ({ referencePanel: 'agent', direction: 'within' }) },
  { id: 'cve', title: 'CVE', place: () => ({ referencePanel: 'agent', direction: 'within' }) },
];

let dockApi: DockviewApi | null = null;
setPaneFocus((id) => showPane(id));

/** Shows a pane, re-adding it next to its usual neighbour if it was closed. */
export function showPane(id: string) {
  const a = dockApi;
  if (!a) return;
  const existing = a.getPanel(id);
  if (existing) { existing.api.setActive(); return; }
  const p = PANES.find((x) => x.id === id)!;
  let position = p.place();
  if (position && !a.getPanel(position.referencePanel))
    position = a.panels.length ? { referencePanel: a.panels[0].id, direction: 'right' } : undefined;
  a.addPanel({ id, component: id, title: p.title, position });
}

export function resetLayout() {
  try { localStorage.removeItem(LAYOUT_KEY); } catch { /* ignore */ }
  if (dockApi) defaultLayout(dockApi);
}

function defaultLayout(a: DockviewApi) {
  a.clear();
  a.addPanel({ id: 'disasm', component: 'disasm', title: 'Disassembly View' });
  a.addPanel({ id: 'graph', component: 'graph', title: 'Graph', position: { referencePanel: 'disasm', direction: 'within' } });
  a.addPanel({ id: 'functions', component: 'functions', title: 'Functions', position: { referencePanel: 'disasm', direction: 'left' }, initialWidth: 280 });
  a.addPanel({ id: 'strings', component: 'strings', title: 'Strings', position: { referencePanel: 'functions', direction: 'within' } });
  a.addPanel({ id: 'imports', component: 'imports', title: 'Imports', position: { referencePanel: 'functions', direction: 'within' } });
  a.addPanel({ id: 'exports', component: 'exports', title: 'Exports', position: { referencePanel: 'functions', direction: 'within' } });
  a.addPanel({ id: 'output', component: 'output', title: 'Lifted', position: { referencePanel: 'disasm', direction: 'right' } });
  a.addPanel({ id: 'hex', component: 'hex', title: 'Hex View', position: { referencePanel: 'disasm', direction: 'below' }, initialHeight: 240 });
  a.addPanel({ id: 'xrefs', component: 'xrefs', title: 'Xrefs', position: { referencePanel: 'hex', direction: 'within' } });
  a.addPanel({ id: 'jobs', component: 'jobs', title: 'Jobs', position: { referencePanel: 'hex', direction: 'within' } });
  a.getPanel('hex')?.api.setActive();
  a.addPanel({ id: 'agent', component: 'agent', title: 'Agent', position: { referencePanel: 'output', direction: 'below' }, initialHeight: 380 });
  a.addPanel({ id: 'patch', component: 'patch', title: 'Patch', position: { referencePanel: 'agent', direction: 'within' } });
  a.getPanel('agent')?.api.setActive();
  const w = a.width || window.innerWidth;
  a.getPanel('functions')?.group.api.setSize({ width: Math.round(w * 0.22) });
  a.getPanel('output')?.group.api.setSize({ width: Math.round(w * 0.36) });
  a.getPanel('functions')?.api.setActive();
  a.getPanel('hex')?.api.setActive();
  a.getPanel('disasm')?.api.setActive();
}

/** Deep links: ?fn=ADDR opens a function (and lifts it); view=c|mach|llvm|
 *  llvmOpt|asm picks the output tab, graph=1 shows the graph, show=ID,ID
 *  brings panes to the front (patch, jobs, xrefs, ...); abi=, resolve=,
 *  mba= set the lift options first. theme=ID is applied at startup. */
function openDeepLink() {
  const q = new URLSearchParams(location.search);
  const opts: Record<string, unknown> = {};
  if (q.has('abi')) opts.abi = q.get('abi');
  if (q.has('resolve')) opts.resolve = q.get('resolve') === '1';
  if (q.has('mba')) opts.mba = q.get('mba') === '1';
  if (q.has('devirt')) opts.devirtualize = q.get('devirt') === '1';
  if (q.has('snapshot')) opts.snapshot = q.get('snapshot') === '1';
  if (Object.keys(opts).length) setLiftOptions(opts as any);
  const view = q.get('view');
  if (view) setState({ outputTab: view as any });
  if (q.get('graph') === '1') showPane('graph');
  for (const id of (q.get('show') ?? '').split(',').filter(Boolean))
    if (PANES.some((p) => p.id === id)) showPane(id);
  const fn = q.get('fn');
  if (fn) openFunction(big(fn));
  // ?cve=ID (or ?cve_advisory=FILE.json&cve_patch=FILE.patch): run a CVE
  // check and show its markers.
  if (q.has('cve') || q.has('cve_advisory')) {
    showPane('cve');
    runCveCheck({ id: q.get('cve') ?? undefined, advisory_file: q.get('cve_advisory') ?? undefined,
                  patch_file: q.get('cve_patch') ?? undefined });
  }
}

export function App() {
  const dock = useRef<DockviewApi | null>(null);
  const session = useStore((s) => s.session);
  const status = useStore((s) => s.status);
  const jsStatus = useJsStatus();
  const wasmStatus = useWasmStatus();
  const cursor = useStore((s) => s.cursor);
  const func = useStore((s) => s.func);
  const lift = useStore((s) => s.lift);
  const theme = useStore((s) => s.theme);

  useEffect(() => {
    // ?theme=ID picks a theme (and remembers it, like the toolbar does).
    const linked = new URLSearchParams(location.search).get('theme');
    applyTheme(THEMES.some((t) => t.id === linked) ? (linked as ThemeName) : theme);
    api.state().then(async (r) => {
      setState({ agent: r.agent, version: r.version ?? '' });
      if (r.session) { await loadSession(r.session); pollAnalysis(); openDeepLink(); }
      else setState({ dialog: { kind: 'open' } });
    }).catch((e) => setState({ status: 'server not reachable: ' + e.message }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.tagName === 'SELECT')) return;
      if (getState().dialog) return;
      const s = getState();
      if (e.key === 'F5') { e.preventDefault(); liftCurrent(true); }
      else if (e.key === 'Escape' || (e.altKey && e.key === 'ArrowLeft')) { e.preventDefault(); goBack(); }
      else if (e.altKey && e.key === 'ArrowRight') { e.preventDefault(); goForward(); }
      else if (e.ctrlKey || e.metaKey || e.altKey) return;
      else if (e.key === 'g') { e.preventDefault(); setState({ dialog: { kind: 'goto' } }); }
      else if (e.key === 'n' && s.cursor !== null) {
        e.preventDefault();
        setState({ dialog: { kind: 'rename', addr: s.func ? big(s.func.addr) : s.cursor } });
      } else if (e.key === 'N' && s.cursor !== null) { e.preventDefault(); setState({ dialog: { kind: 'rename', addr: s.cursor } }); }
      else if (e.key === ';' && s.cursor !== null) { e.preventDefault(); setState({ dialog: { kind: 'comment', addr: s.cursor } }); }
      else if (e.key === 'x') { e.preventDefault(); openXrefs(); dock.current?.getPanel('xrefs')?.api.setActive(); }
      else if (e.key === ' ') {
        // Space switches between the disassembly view and the graph.
        e.preventDefault();
        const d = dock.current;
        const graphActive = d?.getPanel('graph')?.api.isActive;
        if (!d?.getPanel('graph')) showPane('graph');
        else d.getPanel(graphActive ? 'disasm' : 'graph')?.api.setActive();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const onReady = (e: DockviewReadyEvent) => {
    dock.current = e.api;
    dockApi = e.api;
    let restored = false;
    try {
      const saved = localStorage.getItem(LAYOUT_KEY);
      if (saved) { e.api.fromJSON(JSON.parse(saved)); restored = e.api.panels.length > 0; }
    } catch { restored = false; }
    if (!restored) defaultLayout(e.api);
    else e.api.getPanel('disasm')?.api.setTitle('Disassembly View');
    e.api.onDidLayoutChange(() => {
      try { localStorage.setItem(LAYOUT_KEY, JSON.stringify(e.api.toJSON())); } catch { /* ignore */ }
    });
  };

  return (
    <div className="app">
      <Toolbar />
      <div className="dock">
        {session?.kind === 'wasm' ? <WasmDock key={session.path} /> : session?.kind === 'js' ? <JsDock key={session.path} /> : session?.kind === 'dex' ? <DexDock key={session.path} /> : (
          <DockviewReact components={components} onReady={onReady}
                         theme={{ name: 'kw', className: 'dockview-theme-kw' }} />
        )}
      </div>
      <div className="statusbar">
        <span className="grow">{session?.kind === 'wasm' ? wasmStatus : session?.kind === 'js' ? jsStatus : status}</span>
        {session && <span>{session.format} · {session.name}{session.loader ? ' · loader applied' : ''}</span>}
        {func && <span>{displayName(big(func.addr))}</span>}
        {cursor !== null && <span>{hex(cursor)}</span>}
        {lift?.running && <span>lifting… {lift.elapsed.toFixed(1)}s</span>}
        <span title="Keys">{session?.kind === 'wasm' ? 'n rename function · Esc back' : session?.kind === 'js' ? 'n rename variable · Esc back' : 'F5 lift · Space graph · g goto · n rename · ; comment · x xrefs · Esc back'}</span>
        <a className="addr-link" style={{ fontFamily: 'inherit' }} onClick={resetLayout}>reset layout</a>
        <span className="copyright">{COPYRIGHT}</span>
      </div>
      <Dialogs />
      <CveDiffPopup />
    </div>
  );
}
