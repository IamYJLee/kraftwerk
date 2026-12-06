// Lift output: pseudo C, mach MLIR, LLVM IR, LLVM IR -O2, recompiled
// assembly and diagnostics, with addresses linked to the disassembly cursor.

import { useMemo } from 'react';
import { big, hex, type LiftOptions } from '../api';
import { asmLanguage, cLanguage, llvmLanguage, mlirLanguage } from '../lang/languages';
import { cancelLift, liftCurrent, navigate, openFunction, setLiftOptions, setState, setStatus, useStore, displayName, type State } from '../store';
import { CodeView, type LineBadge } from './CodeView';
import { bubbleKind, bubbleTitle, openCveDiff } from './CveBubble';

const TABS: { id: State['outputTab']; label: string }[] = [
  { id: 'c', label: 'Pseudo C' },
  { id: 'mach', label: 'mach (MLIR)' },
  { id: 'llvm', label: 'LLVM IR' },
  { id: 'llvmOpt', label: 'LLVM IR (optimized)' },
  { id: 'asm', label: 'Assembly' },
  { id: 'diag', label: 'Diagnostics' },
];

/** The options a result was lifted with: "win64 · resolve · MBA · -O2". */
function optionsText(o: LiftOptions) {
  const parts = [o.abi || 'no ABI'];
  if (o.returns === 'rax') parts.push('C signature');
  if (o.resolve) parts.push('resolve');
  if (o.mba) parts.push('MBA');
  if (o.snapshot) parts.push('snapshot');
  if (o.devirtualize) parts.push('devirt');
  parts.push(o.optimize ? `-O${o.optLevel}` : 'unoptimized');
  return parts.join(' · ');
}

/** Why the Pseudo C view is empty, with a one-click fix: it is printed from
 *  the optimized C view, which needs an ABI, the C signature (returns rax)
 *  and LLVM -O. */
function PseudoCMissing() {
  const lift = useStore((s) => s.lift);
  const session = useStore((s) => s.session);
  const o = lift?.options;
  const missing: string[] = [];
  if (!o?.abi) missing.push('an ABI');
  if (o?.returns !== 'rax')
    missing.push(`returns: ${(o?.abi || session?.abi) === 'aapcs64' ? 'x0' : 'rax'} (the C signature)`);
  if (!o?.optimize) missing.push('-O (LLVM optimization)');
  const abi = o?.abi || session?.abi || 'sysv';
  const fix = () => {
    setLiftOptions({ abi, returns: 'rax', optimize: true });
    liftCurrent(true);
  };
  return (
    <div className="empty">
      {missing.length
        ? <>Pseudo C is printed from the optimized C view, which needs {missing.join(', ')}.{' '}</>
        : <>No Pseudo C for this lift (the C function was not produced).{' '}</>}
      {missing.length > 0 && <button className="btn small" onClick={fix}>Lift with {abi} · C signature · -O</button>}
    </div>
  );
}

export function OutputPane() {
  const lift = useStore((s) => s.lift);
  const tab = useStore((s) => s.outputTab);
  const cursor = useStore((s) => s.cursor);
  const func = useStore((s) => s.func);
  const session = useStore((s) => s.session);
  const functions = useStore((s) => s.functions);
  const names = useStore((s) => s.names);
  const cveMarks = useStore((s) => s.cveMarks);
  const cveId = useStore((s) => s.cve?.id ?? 'CVE');
  const funcLinks = useMemo(() => {
    const m = new Map<string, bigint>();
    const addName = (raw: string, addr: bigint) => {
      if (!raw) return;
      m.set(raw, addr);
      const short = raw.includes('!') ? raw.slice(raw.lastIndexOf('!') + 1) : raw;
      const clean = short.replace(/[^A-Za-z0-9_]/g, '_');
      if (clean) {
        if (!m.has(clean)) m.set(clean, addr);
        if (!m.has('__imp_' + clean)) m.set('__imp_' + clean, addr);
        if (clean.startsWith('_') && !m.has(clean.slice(1))) m.set(clean.slice(1), addr);
      }
    };
    for (const f of functions) addName(f.name, big(f.addr));
    for (const [addr, name] of names) addName(name, addr);
    return m;
  }, [functions, names]);
  const viewAddrs = (() => {
    const rr = lift?.result;
    if (!rr) return undefined;
    const v = tab === 'c' ? rr.pseudoC : tab === 'mach' ? rr.mach : tab === 'llvm' ? rr.llvm : tab === 'llvmOpt' ? rr.llvmOpt : rr.asm;
    return v?.addrs;
  })();
  // CVE evidence as bubbles in a gutter column. A line carries the address
  // of the instruction it came from (often the branch or call after the
  // compare or load the evidence is on): a marker goes to its own address,
  // else to the nearest line address after it in the same few instructions
  // (32 bytes; the function-entry marker 64). Markers on one line merge.
  const cveBadges = useMemo(() => {
    const m = new Map<string, LineBadge>();
    if (!cveMarks.size || !viewAddrs) return m;
    const lines = [...new Set(viewAddrs.filter(Boolean).map((a) => big(a)))].sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
    const grouped = new Map<bigint, typeof cveMarks extends Map<bigint, infer V> ? V : never>();
    for (const [a, marks] of cveMarks) {
      const reach = marks.every((x) => x.side === 'site') ? 64n : 32n;
      const at = lines.find((l) => l >= a && l - a <= reach);
      if (at === undefined) continue;
      grouped.set(at, [...(grouped.get(at) ?? []), ...marks]);
    }
    for (const [at, marks] of grouped) {
      const key = '0x' + at.toString(16);
      m.set(key, {
        label: 'CVE', className: 'cve-bubble ' + bubbleKind(marks), title: bubbleTitle(cveId, marks),
        onClick: (x, y) => openCveDiff(key, marks, x, y),
      });
    }
    return m;
  }, [cveMarks, cveId, viewAddrs]);
  const r = lift?.result;
  // The optimization level of the result on screen (else the toolbar's).
  const toolbarLevel = useStore((s) => s.liftOptions.optLevel);
  const optLevel = lift?.options?.optLevel ?? toolbarLevel;
  const problems = r ? r.diagnostics.filter((d) => d.kind === 'unresolved' || d.kind === 'error').length : 0;

  let body: React.ReactNode;
  if (!session) body = <div className="empty">No binary</div>;
  else if (!lift)
    body = (
      <div className="empty">
        Press <span className="kbd">F5</span> or <button className="btn small" onClick={() => liftCurrent()}>Lift</button> to lift{' '}
        {func ? displayName(big(func.addr)) : 'the function at the cursor'}.
      </div>
    );
  else if (lift.running)
    body = (
      <div className="progress">
        <div className="spinner" /> Lifting {displayName(lift.addr)}… {lift.elapsed.toFixed(1)}s {lift.phase && <span>({lift.phase})</span>}
        <button className="btn small" onClick={cancelLift}>Cancel</button>
      </div>
    );
  else if (lift.error) body = <div className="error-box">{lift.error}</div>;
  else if (r && !r.ok && tab !== 'diag') body = <div className="error-box">{r.error}</div>;
  else if (r) {
    if (tab === 'diag') {
      body = (
        <div className="diag mono">
          {!r.ok && <div className="error-box">{r.error}</div>}
          <div className="stats">
            {r.instructions} instructions → {r.ops} ops · {r.seconds.toFixed(2)}s · resolution: {r.stats.iterations} iterations,{' '}
            {r.stats.tables} tables, {r.stats.constantTargets} constant targets, {r.stats.foldedBranches} constant branches
            ({r.stats.revoked} revoked)
          </div>
          {r.mba && (
            <div className="stats">
              MBA: {r.mba.ran
                ? <>{r.mba.simplified + r.mba.llvmSimplified} simplified ({r.mba.simplified} of {r.mba.candidates} MLIR slices,{' '}
                    {r.mba.rejected} rejected; {r.mba.llvmSimplified} at the LLVM level) · opaque predicates proven:{' '}
                    {(r.stats.provenBranches ?? 0) + r.mba.llvmOpaque} ({r.stats.provenBranches ?? 0} in resolution, {r.mba.llvmOpaque} at the LLVM level)</>
                : <>off (enable MBA in the toolbar)</>}
              {r.mba.small > 0 && <> · {r.mba.small} small expressions (≤16 input bits) simplified by the cleanup</>}
            </div>
          )}
          {r.diagnostics.length === 0 ? <div className="empty">Nothing left: no unresolved jumps or stubs.</div> : (
            <table>
              <tbody>
                {r.diagnostics.map((d, i) => (
                  <tr key={i}>
                    <td>{d.addr ? <a className="addr-link" onClick={() => navigate(big(d.addr))}>{d.addr}</a> : '–'}</td>
                    <td className={'k-' + d.kind}>{d.kind}</td>
                    <td>{d.message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      );
    } else {
      const v = tab === 'c' ? (r.pseudoC ?? { text: '', addrs: [] }) : tab === 'mach' ? r.mach : tab === 'llvm' ? r.llvm : tab === 'llvmOpt' ? r.llvmOpt : r.asm;
      const lang = tab === 'c' ? cLanguage : tab === 'mach' ? mlirLanguage : tab === 'asm' ? asmLanguage : llvmLanguage;
      body = tab === 'c' && !v.text ? (
        <PseudoCMissing />
      ) : (
        <CodeView text={v.text} addrs={v.addrs} language={lang}
                  highlight={cursor !== null ? hex(cursor) : null}
                  onAddrClick={(a) => navigate(big(a), false)}
                  funcLinks={tab === 'c' ? funcLinks : undefined}
                  currentFuncAddr={lift?.addr}
                  localVars={tab === 'c' ? r.pseudoC?.variables : undefined}
                  onFuncClick={tab === 'c' ? (a) => openFunction(a) : undefined}
                  lineBadges={cveBadges}
                  onRenameWord={tab === 'c' && lift ? (word) => {
                    // Only parameters and locals: not keywords, types,
                    // functions or globals.
                    if (r.pseudoC?.variables?.includes(word)) setState({ dialog: { kind: 'renameVar', addr: lift.addr, word } });
                    else setStatus(`${word} is not a parameter or local variable of this function (n renames those here)`);
                  } : undefined} />
      );
    }
  }

  return (
    <div className="pane">
      <div className="pane-header">
        <div className="tabs">
          {TABS.map((t) => (
            <div key={t.id} className={'tab' + (tab === t.id ? ' active' : '')} onClick={() => setState({ outputTab: t.id })}>
              {t.id === 'llvmOpt' ? `LLVM IR -O${optLevel}` : t.label}
              {t.id === 'diag' && problems > 0 && <span className="badge">{problems}</span>}
            </div>
          ))}
        </div>
        <span style={{ flex: 1 }} />
        {r && r.ok && <span style={{ color: 'var(--fg-dim)', fontSize: 12 }}>{displayName(lift!.addr)} · {r.instructions} insns · {r.seconds.toFixed(2)}s</span>}
        {r && r.ok && lift?.options && <span className="lift-opts" title="The options this result was lifted with">{optionsText(lift.options)}</span>}
      </div>
      <div className="pane-body">{body}</div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 11.5 }}>
        Click a function to jump · Double-click or Alt+click a line (or click its address) to sync disassembly · Ctrl+F searches
      </div>
    </div>
  );
}
