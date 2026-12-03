// CVE pane: does the open binary contain the fix for a CVE? The server
// fetches the advisory (OSV) and the fix commit, finds the changed functions
// and looks for the fix's fingerprints in their lifted code
// (lib/Service/CVE.cpp). Addresses open the function; the agent can take it
// from there (it has the same tools: cve_lookup, cve_match).
import { useRef, useState } from 'react';
import { api, big } from '../api';
import { navigate, openFunction, setCveResult, useStore } from '../store';

const verdictColor = (v: string) =>
  /^(likely )?patched/.test(v) ? 'var(--ok)'
  : v.includes('vulnerable') ? 'var(--danger)'
  : 'var(--warn)';

export function CvePane() {
  const session = useStore((s) => s.session);
  const [id, setId] = useState('');
  // Local files: picked in a file dialog (their content is sent), or a
  // path on the server's machine (deep links: ?cve_advisory=…).
  const [advisory, setAdvisory] = useState('');
  const [patch, setPatch] = useState('');
  const [advisoryFile, setAdvisoryFile] = useState<{ name: string; text: string } | null>(null);
  const [patchFile, setPatchFile] = useState<{ name: string; text: string } | null>(null);
  const advisoryInput = useRef<HTMLInputElement>(null);
  const patchInput = useRef<HTMLInputElement>(null);
  const pick = async (f: File | undefined, set: (v: { name: string; text: string } | null) => void) => {
    if (!f) return;
    if (f.size > 4 << 20) { setError(f.name + ': over 4 MB'); return; }
    set({ name: f.name, text: await f.text() });
  };
  const [local, setLocal] = useState(false);
  const [busyLocal, setBusy] = useState(false);
  const [errorLocal, setError] = useState('');
  const linkError = useStore((s) => s.cveError);
  const result = useStore((s) => s.cve);
  const busy2 = useStore((s) => s.cveBusy);
  const [raw, setRaw] = useState(false);

  const busy = busyLocal || busy2;
  const error = errorLocal || linkError;
  if (!session || session.kind === 'dex')
    return <div className="pane"><div className="empty">Open a binary to check CVEs against it.</div></div>;

  const run = async () => {
    setBusy(true); setError(''); setCveResult(null);
    try {
      const r = await api.cve(local
        ? {
            id,
            ...(advisoryFile ? { advisory_text: advisoryFile.text } : { advisory_file: advisory }),
            ...(patchFile ? { patch_text: patchFile.text } : patch ? { patch_file: patch } : {}),
          }
        : { id: id.trim() });
      setCveResult(r); // shown here, and as markers in the listing, graph and code views
    } catch (e: any) {
      setError(String(e.message ?? e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="pane">
      <div className="pane-header" style={{ flexWrap: 'wrap', gap: 6 }}>
        <input type="text" placeholder="CVE-2024-12345" value={id} spellCheck={false}
               onChange={(e) => setId(e.target.value)}
               onKeyDown={(e) => { if (e.key === 'Enter' && !busy) run(); }} />
        <button className="btn primary" disabled={busy || (!id.trim() && !(local && (advisory || advisoryFile)))} onClick={run}>
          {busy ? 'Checking…' : 'Check'}
        </button>
        <label title="Use a local OSV advisory and patch instead of fetching them">
          <input type="checkbox" checked={local} onChange={(e) => setLocal(e.target.checked)} /> local files
        </label>
        {local && <>
          <input type="text" readOnly className="file-field" title="Click to choose the OSV advisory (.json)"
                 placeholder="advisory.json (OSV) — click to choose" value={advisoryFile?.name ?? advisory}
                 onClick={() => advisoryInput.current?.click()} />
          <input type="text" readOnly className="file-field" title="Click to choose the fix (.patch / .diff)"
                 placeholder="fix.patch (optional) — click to choose" value={patchFile?.name ?? patch}
                 onClick={() => patchInput.current?.click()} />
          {(advisoryFile || patchFile || advisory || patch) &&
            <button className="btn small" title="Forget the chosen files"
                    onClick={() => { setAdvisoryFile(null); setPatchFile(null); setAdvisory(''); setPatch(''); }}>×</button>}
          <input ref={advisoryInput} type="file" hidden accept=".json,application/json"
                 onChange={(e) => { void pick(e.target.files?.[0], (v) => { setAdvisoryFile(v); setAdvisory(''); }); e.target.value = ''; }} />
          <input ref={patchInput} type="file" hidden accept=".patch,.diff,text/x-patch,text/x-diff,text/plain"
                 onChange={(e) => { void pick(e.target.files?.[0], (v) => { setPatchFile(v); setPatch(''); }); e.target.value = ''; }} />
        </>}
      </div>
      <div className="pane-body" style={{ padding: 8 }}>
        {!result && !error && !busy &&
          <div className="empty" style={{ textAlign: 'left' }}>
            Enter a CVE id. Kraftwerk fetches the advisory from OSV (api.osv.dev) and the fix commit's patch
            (GitHub, GitLab, git.kernel.org; only the id and these public URLs leave this machine), finds the
            functions the fix changes and checks their lifted code for the fix.
          </div>}
        {busy && <div className="progress"><div className="spinner" /> fetching, locating and lifting…</div>}
        {error && <div className="error-box">{error}</div>}
        {result && <>
          <div style={{ marginBottom: 8 }}>
            <span style={{ fontWeight: 700 }}>{result.id}</span>{' '}
            <span style={{ color: verdictColor(result.verdict), fontWeight: 700 }}>{result.verdict}</span>
            <div style={{ color: 'var(--fg-dim)', marginTop: 2 }}>{result.summary}</div>
          </div>
          {result.package?.package && <>
            <div className="xhead">Package</div>
            <div className="xrow mono">
              <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis' }}>
                {result.package.package}{result.package.source && result.package.source !== result.package.package ? ` (source ${result.package.source})` : ''} {result.package.version} · {result.package.manager}{result.package.distro?.trim() ? ` · ${result.package.distro}` : ''}
              </span>
              {result.package.verdict && <span style={{ color: verdictColor(result.package.verdict) }}>{result.package.verdict} by the distribution</span>}
            </div>
          </>}
          {result.versions.length > 0 && <>
            <div className="xhead">Version strings</div>
            {result.versions.map((v) => (
              <div key={v.addr} className="xrow link mono" onClick={() => navigate(big(v.addr))}>
                <span className="faddr" style={{ width: 'auto' }}>{v.addr}</span>
                <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis' }}>"{v.text}"</span>
                {v.verdict && <span style={{ color: v.verdict.startsWith('below') ? 'var(--danger)' : 'var(--ok)' }}>{v.verdict}</span>}
              </div>
            ))}
          </>}
          {result.hunks.map((h, i) => (
            <div key={i} style={{ marginTop: 8 }}>
              <div className="xhead">{h.file}: {h.function || '?'} · <span style={{ color: verdictColor(h.verdict) }}>{h.verdict}</span></div>
              {h.candidates.length === 0 &&
                <div className="xrow dim">the changed function was not found in the binary: no location to show
                  {result.verdict.includes('by version') || result.verdict.includes('package data') ? ' (the verdict comes from the version)' : ''}</div>}
              {h.candidates.map((c) => {
                // Where it matches: each instruction with evidence (a proven
                // guard, a fingerprint constant, call or string), by address.
                const seen = new Set<string>();
                const where = (c.marks ?? [])
                  .filter((m) => m.side !== 'site' && !seen.has(m.addr + m.side) && seen.add(m.addr + m.side))
                  .sort((x, y) => (big(x.addr) < big(y.addr) ? -1 : 1));
                return (
                  <div key={c.addr} style={{ marginBottom: 6 }}>
                    <div className="xrow link mono" onClick={() => openFunction(big(c.addr))} title={c.found}>
                      <span className="faddr" style={{ width: 'auto' }}>{c.addr}</span>
                      <span className="fname">{c.name}</span>
                      <span style={{ color: verdictColor(c.verdict) }}>{c.verdict}</span>
                      <button className="btn small" onClick={(e) => { e.stopPropagation(); openFunction(big(c.addr)); }}>Open</button>
                    </div>
                    <div style={{ paddingLeft: 16, fontSize: 12, color: 'var(--fg-dim)' }}>
                      {c.found}
                      {c.fix.length > 0 && <div style={{ color: 'var(--ok)' }}>fix present: {c.fix.join(', ')}</div>}
                      {c.vulnerable.length > 0 && <div style={{ color: 'var(--danger)' }}>vulnerable code present: {c.vulnerable.join(', ')}</div>}
                    </div>
                    {where.length > 0 && <div style={{ paddingLeft: 16, marginTop: 2 }}>
                      <div style={{ fontSize: 12, color: 'var(--fg-dim)' }}>where it matches (click to go there):</div>
                      {where.map((m) => (
                        <div key={m.addr + m.side} className="xrow link mono" onClick={() => navigate(big(m.addr))} title={m.what}>
                          <span className={'cve-bubble ' + m.side}>CVE</span>
                          <span className="faddr" style={{ width: 'auto' }}>{m.addr}</span>
                          <span style={{ flex: 1, overflow: 'hidden', textOverflow: 'ellipsis', fontSize: 12 }}>{m.what}</span>
                        </div>
                      ))}
                    </div>}
                  </div>
                );
              })}
            </div>
          ))}
          <div style={{ marginTop: 10, display: 'flex', gap: 6, alignItems: 'center' }}>
            <button className="btn small" onClick={() => setRaw(!raw)}>{raw ? 'Hide' : 'Show'} the full report</button>
            <button className="btn small" onClick={() => setCveResult(null)} title="Remove the CVE markers from the listing and the code views">Clear markers</button>
            <span style={{ color: 'var(--fg-dim)', fontSize: 12 }}>
              <span className="cve-bubble fix">CVE</span> fix present · <span className="cve-bubble vulnerable">CVE</span> vulnerable code · <span className="cve-bubble site">CVE</span> changed by the fix
            </span>
          </div>
          {raw && <pre className="mono" style={{ whiteSpace: 'pre-wrap' }}>{result.text}</pre>}
        </>}
      </div>
    </div>
  );
}
