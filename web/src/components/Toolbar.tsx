import { useEffect, useRef, useState } from 'react';
import { COPYRIGHT, Logo } from './Logo';
import { api, type RecentFile } from '../api';
import { PANES, showPane, resetLayout } from '../App';
import { cancelAnalysis, clearLiftCache, loadSession, setStatus, startAnalysis } from '../store';
import { THEMES, applyTheme, cancelLift, goBack, goForward, liftCurrent, setLiftOptions, setState, useStore } from '../store';

export function Toolbar() {
  const session = useStore((s) => s.session);
  const o = useStore((s) => s.liftOptions);
  // AArch64 binaries come with aapcs64; their C functions return in x0.
  const a64 = session?.abi === 'aapcs64';
  const retReg = (o.abi || session?.abi) === 'aapcs64' ? 'x0' : 'rax';
  const theme = useStore((s) => s.theme);
  const version = useStore((s) => s.version);
  const lift = useStore((s) => s.lift);
  const history = useStore((s) => s.history.length);
  const future = useStore((s) => s.future.length);
  const analysis = useStore((s) => s.analysis);
  const [recent, setRecent] = useState<RecentFile[]>([]);
  const [deobfOpen, setDeobfOpen] = useState(false);
  const deobfRef = useRef<HTMLDivElement>(null);
  useEffect(() => { api.recent().then(setRecent).catch(() => {}); }, [session?.path]);
  useEffect(() => {
    if (!deobfOpen) return;
    const onDown = (e: MouseEvent) => {
      if (deobfRef.current && !deobfRef.current.contains(e.target as Node))
        setDeobfOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setDeobfOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      document.removeEventListener('keydown', onKey);
    };
  }, [deobfOpen]);

  const activeDeobf: string[] = [];
  if (o.resolve) activeDeobf.push('resolve');
  if (o.mba) activeDeobf.push('MBA');
  if (o.snapshot) activeDeobf.push('snapshot');
  if (o.devirtualize) activeDeobf.push('devirt');
  if (o.optimize) activeDeobf.push('simplify');

  return (
    <div className="toolbar">
      <span className="brand" title={`Kraftwerk ${version} · ${COPYRIGHT}`}><Logo size={18} />Kraftwerk <span className="brand-sub">Studio</span><sup>™</sup>{version && <span className="brand-version">{version}</span>}</span>
      <button className="btn" onClick={() => setState({ dialog: { kind: 'open' } })}>Open…</button>
      <select value="" title="Recently opened binaries" disabled={!recent.length}
              onChange={async (e) => {
                const p = e.target.value;
                if (!p) return;
                try { const s = await api.open(p); clearLiftCache(); await loadSession(s); }
                catch (err: any) { setStatus(String(err.message ?? err)); }
              }}>
        <option value="">Recent…</option>
        {recent.map((r) => (
          <option key={r.path} value={r.path} disabled={!r.exists} title={r.path}>
            {r.name} ({r.format}){r.exists ? '' : ' — missing'}
          </option>
        ))}
      </select>
      <button className="btn" disabled={!session || session.format !== 'PE'} title="Run the PE loader stub in the emulator and lift from its state"
              onClick={() => setState({ dialog: { kind: 'loader' } })}>Emulate loader…</button>
      <div className="sep" />
      <button className="btn ghost" disabled={!history} onClick={goBack} title="Back (Esc)">◀</button>
      <button className="btn ghost" disabled={!future} onClick={goForward} title="Forward (Alt+→)">▶</button>
      <button className="btn" disabled={!session} onClick={() => setState({ dialog: { kind: 'goto' } })} title="Go to address or name (g)">Go to…</button>
      <div className="sep" />
      <label title="Calling convention: prunes dead state and promotes the stack">
        ABI
        <select value={o.abi} onChange={(e) => setLiftOptions({ abi: e.target.value })}>
          <option value="">none</option>
          {!a64 && <option value="win64">win64</option>}
          {!a64 && <option value="sysv">sysv</option>}
          {(a64 || !session) && <option value="aapcs64">aapcs64</option>}
        </select>
      </label>
      <label title={`Signature of the LLVM views: the full machine state, or a C function taking the convention's argument registers and returning ${retReg} (void if no return path sets ${retReg}). Needs an ABI.`}>
        returns
        <select value={o.returns ?? 'state'} onChange={(e) => setLiftOptions({ returns: e.target.value as 'state' | 'rax' })}>
          <option value="rax">{retReg} (C)</option>
          <option value="state">state</option>
        </select>
      </label>
      <label title="Lift called functions (2 levels) to give calls their real argument count (with returns: rax)"><input type="checkbox" checked={o.calleeArity ?? true} disabled={o.returns !== 'rax'} onChange={(e) => setLiftOptions({ calleeArity: e.target.checked })} />callee arity</label>
      <div className="menu-wrap" ref={deobfRef}>
        <button
          className={`btn${deobfOpen ? ' active' : ''}`}
          aria-expanded={deobfOpen}
          title={activeDeobf.length ? `Deobfuscation options (active: ${activeDeobf.join(', ')})` : 'Deobfuscation options (none active)'}
          onClick={() => setDeobfOpen((v) => !v)}
        >
          Deobfuscation{activeDeobf.length > 0 && <span className="menu-badge">{activeDeobf.length}</span>} ▾
        </button>
        {deobfOpen && (
          <div className="menu-panel" role="menu">
            <div className="menu-title">Deobfuscation</div>
            <label className="menu-item" title="Iteratively resolve indirect jumps, jump tables, constant targets, and opaque or constant conditional branches">
              <input type="checkbox" checked={o.resolve} onChange={(e) => setLiftOptions({ resolve: e.target.checked })} />
              <span>Resolve control flow</span>
            </label>
            <label className="menu-item" title="Simplify mixed boolean-arithmetic (MBA) expressions with SiMBA, prove opaque predicates, and fold constant-returning MBA helper functions with Z3">
              <input type="checkbox" checked={o.mba} onChange={(e) => setLiftOptions({ mba: e.target.checked })} />
              <span>Simplify MBA</span>
            </label>
            <label className="menu-item" title="Treat the binary as a memory snapshot: fold loads from writable data sections (.data) using their initial image bytes when the function does not overwrite them (useful for obfuscated keys, jump bases, and decoy tables)">
              <input type="checkbox" checked={!!o.snapshot} onChange={(e) => setLiftOptions({ snapshot: e.target.checked })} />
              <span>Memory snapshot</span>
            </label>
            <label className="menu-item" title="Devirtualize: evaluate the function through an interpreter it calls with constant bytecode; recovered virtual instructions show as vm.insn in the mach view">
              <input type="checkbox" checked={!!o.devirtualize} onChange={(e) => setLiftOptions({ devirtualize: e.target.checked })} />
              <span>Devirtualize VM</span>
            </label>
            <div className="menu-sep" />
            <label className="menu-item" title="Run MLIR canonicalization, CSE, read-only image constant folding, and SIMD vectorization passes">
              <input type="checkbox" checked={o.optimize} onChange={(e) => setLiftOptions({ optimize: e.target.checked })} />
              <span>Simplify IR</span>
            </label>
          </div>
        )}
      </div>
      <label title="LLVM optimization level for the -O tab and the assembly">
        LLVM
        <select value={o.optLevel} onChange={(e) => setLiftOptions({ optLevel: Number(e.target.value) })}>
          <option value={0}>-O0</option><option value={1}>-O1</option><option value={2}>-O2</option><option value={3}>-O3</option>
        </select>
      </label>
      {lift?.running
        ? <button className="btn" onClick={cancelLift}>Cancel lift</button>
        : <button className="btn primary" disabled={!session} onClick={() => liftCurrent(true)} title="Lift the current function (F5)">Lift (F5)</button>}
      {analysis?.running
        ? <button className="btn" onClick={cancelAnalysis} title="Cancel the analysis">Analyzing {analysis.done}/{analysis.total}…</button>
        : <button className="btn" disabled={!session} onClick={(e) => startAnalysis(e.shiftKey)}
                  title="Lift every function bottom-up over the call graph, in parallel, and record argument counts and return values (Shift: redo all)">Analyze all</button>}
      <span style={{ flex: 1 }} />
      <select value="" title="Show a window (reopens closed ones)"
              onChange={(e) => { const v = e.target.value; if (v === '__reset') resetLayout(); else if (v) showPane(v); }}>
        <option value="">Windows…</option>
        {PANES.map((p) => <option key={p.id} value={p.id}>{p.title}</option>)}
        <option value="__reset">Reset layout</option>
      </select>
      <label>
        Theme
        <select value={theme} onChange={(e) => applyTheme(e.target.value as any)}>
          {THEMES.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
        </select>
      </label>
    </div>
  );
}
