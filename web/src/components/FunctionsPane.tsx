import { useMemo, useState } from 'react';
import { big } from '../api';
import { argText, openFunction, setState, useStore } from '../store';
import { VirtualList } from './VirtualList';

type Sort = 'addr' | 'name' | 'size' | 'args';

export function FunctionsPane() {
  const functions = useStore((s) => s.functions);
  const func = useStore((s) => s.func);
  const summaries = useStore((s) => s.summaries);
  const [filter, setFilter] = useState('');
  const [sort, setSort] = useState<Sort>('addr');
  // Show C++ names demangled (remembered per browser).
  const [demangle, setDemangle] = useState(() => {
    try { return localStorage.getItem('kw.functions.demangle') === '1'; } catch { return false; }
  });
  const toggleDemangle = (on: boolean) => {
    setDemangle(on);
    try { localStorage.setItem('kw.functions.demangle', on ? '1' : '0'); } catch { /* private mode */ }
  };
  const shown = (f: { name: string; demangled?: string }) => (demangle && f.demangled) || f.name;

  const rows = useMemo(() => {
    const f = filter.toLowerCase();
    let r = f ? functions.filter((x) => x.name.toLowerCase().includes(f) || x.addr.includes(f) ||
                                       (x.demangled ?? '').toLowerCase().includes(f)) : functions.slice();
    if (sort === 'name') r.sort((a, b) => shown(a).localeCompare(shown(b)));
    else if (sort === 'size') r.sort((a, b) => b.size - a.size);
    else if (sort === 'args') {
      const n = (a: string) => { const s = summaries.get(a); return s ? s.intArgs + s.fpArgs + s.stackArgs : -1; };
      r.sort((a, b) => n(b.addr) - n(a.addr));
    }
    return r;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [functions, filter, sort, summaries, demangle]);

  const rename = (addr: string) => setState({ dialog: { kind: 'rename', addr: big(addr) } });

  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="Filter functions…" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <select value={sort} onChange={(e) => setSort(e.target.value as Sort)} title="Sort">
          <option value="addr">by address</option>
          <option value="name">by name</option>
          <option value="size">by size</option>
          <option value="args">by arguments</option>
        </select>
        <label style={{ color: 'var(--fg-dim)' }} title="Show C++ names demangled">
          <input type="checkbox" checked={demangle} onChange={(e) => toggleDemangle(e.target.checked)} /> demangle
        </label>
      </div>
      <div className="frow fhead mono">
        <span className="faddr">address</span>
        <span className="fname">name</span>
        <span className="fargs" title="Arguments the function reads (registers + stack slots); ? = not reliable. Run Analyze all, or lift with callee arity.">args</span>
        <span className="fret">ret</span>
        <span className="fsize">size</span>
      </div>
      <div className="pane-body mono">
        {functions.length === 0 ? <div className="empty">No functions</div> : (
          <VirtualList
            count={rows.length}
            render={(i, style) => {
              const f = rows[i];
              const current = func?.addr === f.addr;
              const s = summaries.get(f.addr);
              const tip = `${f.name}${f.demangled ? `\n${f.demangled}` : ''}\n${f.addr}, ${f.size} bytes, ${f.insns} instructions` +
                (s ? `\n${s.proto}${s.complete ? '' : `\nnot reliable: ${s.source}`}` : '') +
                '\nDouble-click or right-click to rename';
              return (
                <div key={f.addr} style={style} className={'vrow frow' + (current ? ' cursor current' : '')}
                     onClick={() => openFunction(big(f.addr))}
                     onDoubleClick={() => rename(f.addr)}
                     onContextMenu={(e) => { e.preventDefault(); rename(f.addr); }}
                     title={tip}>
                  <span className="faddr">{f.addr.replace(/^0x/, '')}</span>
                  <span className="fname">{shown(f)}</span>
                  <span className={'fargs' + (s && !s.complete ? ' unsure' : '')}>{argText(s)}</span>
                  <span className="fret">{s ? (s.returnsRax ? 'i64' : s.returnsFP === 64 ? 'f64' : s.returnsFP === 32 ? 'f32' : 'void') : ''}</span>
                  <span className="fsize">{f.size}</span>
                </div>
              );
            }}
          />
        )}
      </div>
      <div className="pane-header" style={{ borderTop: '1px solid var(--border)', borderBottom: 'none', color: 'var(--fg-dim)', fontSize: 12 }}>
        {rows.length} of {functions.length}{summaries.size ? ` · ${summaries.size} signatures` : ''}
      </div>
    </div>
  );
}
