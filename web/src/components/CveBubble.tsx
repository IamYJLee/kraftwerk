// CVE markers: a small bubble next to an instruction (listing, graph) or a
// line of lifted code (pseudo C and the other views) where a CVE check found
// evidence; a click shows the fix's diff. The marks come from the CVE pane
// (store.setCveResult).
import { useEffect, useRef } from 'react';
import { setState, useStore, type CveMarkAt } from '../store';

/** The marker's look: vulnerable code beats the fix beats the site. */
export function bubbleKind(marks: CveMarkAt[]): 'vulnerable' | 'fix' | 'site' {
  return marks.some((m) => m.side === 'vulnerable') ? 'vulnerable'
    : marks.some((m) => m.side === 'fix') ? 'fix' : 'site';
}

export function bubbleTitle(id: string, marks: CveMarkAt[]): string {
  return `${id}: ${marks.map((m) => m.what).join('; ')} (click for the diff)`;
}

export function openCveDiff(addr: string, marks: CveMarkAt[], x: number, y: number) {
  const first = marks.find((m) => m.side !== 'site') ?? marks[0];
  setState({ cveDiff: { hunk: first.hunk, addr, x, y, marks } });
}

export function CveBubble({ addr, marks }: { addr: string; marks: CveMarkAt[] | undefined }) {
  const id = useStore((s) => s.cve?.id ?? 'CVE');
  if (!marks?.length) return null;
  const kind = bubbleKind(marks);
  return (
    <span className={'cve-bubble ' + kind} title={bubbleTitle(id, marks)}
          onMouseDown={(e) => e.stopPropagation()}
          onClick={(e) => { e.stopPropagation(); openCveDiff(addr, marks, e.clientX, e.clientY); }}>
      CVE
    </span>
  );
}

/** The diff of the hunk a marker belongs to, next to where it was clicked. */
export function CveDiffPopup() {
  const cve = useStore((s) => s.cve);
  const diff = useStore((s) => s.cveDiff);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!diff) return;
    const close = (e: MouseEvent | KeyboardEvent) => {
      if (e instanceof KeyboardEvent ? e.key === 'Escape' : !box.current?.contains(e.target as Node))
        setState({ cveDiff: null });
    };
    window.addEventListener('mousedown', close);
    window.addEventListener('keydown', close);
    return () => { window.removeEventListener('mousedown', close); window.removeEventListener('keydown', close); };
  }, [diff]);
  if (!cve || !diff) return null;
  const h = cve.hunks[diff.hunk];
  if (!h) return null;
  const here = diff.marks.filter((m) => m.hunk === diff.hunk);
  const left = Math.max(8, Math.min(diff.x + 12, window.innerWidth - 560));
  const top = Math.max(8, Math.min(diff.y + 12, window.innerHeight - 340));
  return (
    <div className="cve-popup" ref={box} style={{ left, top }}>
      <div className="cve-popup-head">
        <span className={'cve-bubble ' + bubbleKind(here.length ? here : [{ side: 'site', what: '', hunk: 0 }])}>CVE</span>
        <b>{cve.id}</b> <span style={{ color: 'var(--fg-dim)' }}>{h.file}: {h.function || '?'}</span>
        <span style={{ flex: 1 }} />
        <button className="btn ghost small" onClick={() => setState({ cveDiff: null })}>✕</button>
      </div>
      {here.length > 0 && (
        <div className="cve-popup-notes">
          {here.map((m, i) => <div key={i} className={'cve-note ' + m.side}>{m.side === 'fix' ? 'fix present: ' : m.side === 'vulnerable' ? 'vulnerable code: ' : ''}{m.what}</div>)}
        </div>
      )}
      <pre className="cve-diff mono">
        {(h.lines ?? []).map((l, i) => (
          <div key={i} className={l.startsWith('+') ? 'cve-add' : l.startsWith('-') ? 'cve-del' : 'cve-ctx'}>
            {l.slice(0, 1) + ' ' + l.slice(1)}
          </div>
        ))}
      </pre>
    </div>
  );
}
