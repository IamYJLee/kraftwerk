import { useMemo, useState } from 'react';
import { big } from '../api';
import { argText, openFunction, setState, useStore } from '../store';
import { VirtualList } from './VirtualList';

type Sort = 'addr' | 'name' | 'size' | 'args';

const CRYPTO_TAGS = new Set([
  'aes', 'sha256', 'sha512', 'sha1', 'sha3', 'md5', 'chacha', 'rc4', 'tea', 'crc32', 'crypto',
]);

const TAG_META: Record<string, { label?: string; cls: string; desc: string }> = {
  aes:      { cls: 'crypto', desc: 'AES cipher (AES-NI / ARMv8 AES instructions, S-box/T-tables, or AES API)' },
  sha256:   { cls: 'crypto', desc: 'SHA-256 hash (SHA instructions, IV/K constants, or SHA-256 API)' },
  sha512:   { cls: 'crypto', desc: 'SHA-512 hash (SHA-512 instructions, IV/K constants, or SHA-512 API)' },
  sha1:     { cls: 'crypto', desc: 'SHA-1 hash (SHA-1 instructions, constants, or SHA-1 API)' },
  sha3:     { cls: 'crypto', desc: 'SHA-3 / Keccak (ARMv8.2 SHA3 instructions or Keccak round constants)' },
  md5:      { cls: 'crypto', desc: 'MD5 hash (MD5 IV/T-table constants or MD5 API)' },
  chacha:   { cls: 'crypto', desc: 'ChaCha20 / Salsa20 stream cipher constants or API' },
  rc4:      { cls: 'crypto', desc: 'RC4 stream cipher (S-box KSA/PRGA loop or RC4 API)' },
  tea:      { cls: 'crypto', desc: 'TEA / XTEA cipher constants' },
  crc32:    { cls: 'crypto', desc: 'CRC32 checksum (CRC32 instructions, polynomial, or lookup table)' },
  crypto:   { cls: 'crypto', desc: 'Cryptographic primitive or crypto API call (GHASH/PMULL/RNG/SM3/SM4/CommonCrypto/OpenSSL)' },
  vm:       { label: 'VM', cls: 'vm', desc: 'Virtual machine interpreter or bytecode dispatch loop' },
  obf:      { cls: 'obf', desc: 'Obfuscated control flow, encrypted indirect thunk, or dense MBA' },
  simd:     { cls: 'simd', desc: 'Vectorized SIMD arithmetic (AVX/SSE/NEON)' },
  syscall:  { cls: 'sys', desc: 'Direct system call instruction (syscall / svc / int 0x80)' },
  'anti-dbg': { cls: 'obf', desc: 'Timing or anti-debugging check (rdtsc / cntvct / ptrace / IsDebuggerPresent)' },
};

function tagMatches(tags: string[] | undefined, query: string): boolean {
  if (!tags || tags.length === 0) return false;
  for (const t of tags) {
    if (t.includes(query)) return true;
    if (query === 'crypto' && CRYPTO_TAGS.has(t)) return true;
  }
  return false;
}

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

  const taggedCount = useMemo(
    () => functions.reduce((acc, x) => acc + (x.tags && x.tags.length ? 1 : 0), 0),
    [functions],
  );

  const rows = useMemo(() => {
    const f = filter.trim().toLowerCase();
    let r = f ? functions.filter((x) => x.name.toLowerCase().includes(f) || x.addr.includes(f) ||
                                       (x.demangled ?? '').toLowerCase().includes(f) ||
                                       tagMatches(x.tags, f)) : functions.slice();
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
  const toggleTagFilter = (tag: string) => setFilter((cur) => cur.trim().toLowerCase() === tag ? '' : tag);

  return (
    <div className="pane">
      <div className="pane-header">
        <input type="text" placeholder="Filter functions or tags…" value={filter} onChange={(e) => setFilter(e.target.value)} />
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
              const tagsLine = f.tags && f.tags.length
                ? '\nTags: ' + f.tags.map((t) => TAG_META[t]?.label ?? t).join(', ')
                : '';
              const tip = `${f.name}${f.demangled ? `\n${f.demangled}` : ''}\n${f.addr}, ${f.size} bytes, ${f.insns} instructions` +
                tagsLine +
                (s ? `\n${s.proto}${s.complete ? '' : `\nnot reliable: ${s.source}`}` : '') +
                '\nDouble-click or right-click to rename';
              return (
                <div key={f.addr} style={style} className={'vrow frow' + (current ? ' cursor current' : '')}
                     onClick={() => openFunction(big(f.addr))}
                     onDoubleClick={() => rename(f.addr)}
                     onContextMenu={(e) => { e.preventDefault(); rename(f.addr); }}
                     title={tip}>
                  <span className="faddr">{f.addr.replace(/^0x/, '')}</span>
                  <span className="fname-wrap">
                    <span className="fname">{shown(f)}</span>
                    {f.tags && f.tags.length > 0 && (
                      <span className="ftags">
                        {f.tags.map((t) => {
                          const m = TAG_META[t];
                          return (
                            <span
                              key={t}
                              className={'ftag ftag-' + (m?.cls ?? 'crypto')}
                              title={(m?.desc ?? t) + '\nClick to filter by ' + t}
                              onClick={(e) => { e.stopPropagation(); toggleTagFilter(t); }}
                            >
                              {m?.label ?? t}
                            </span>
                          );
                        })}
                      </span>
                    )}
                  </span>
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
        {rows.length} of {functions.length}
        {taggedCount ? ` · ${taggedCount} tagged` : ''}
        {summaries.size ? ` · ${summaries.size} signatures` : ''}
      </div>
    </div>
  );
}
