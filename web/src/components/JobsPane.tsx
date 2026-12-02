// Lift jobs running in the background (and recent ones): click to open the
// function, cancel a running one.

import { useEffect, useState } from 'react';
import { api, big, type JobInfo } from '../api';
import { cancelJob, openFunction, useStore } from '../store';

export function JobsPane() {
  const session = useStore((s) => s.session);
  const [jobs, setJobs] = useState<JobInfo[]>([]);
  useEffect(() => {
    if (!session) return;
    let live = true;
    const tick = () => api.jobs().then((j) => { if (live) setJobs(j); }).catch(() => {});
    tick();
    const t = setInterval(tick, 1000);
    return () => { live = false; clearInterval(t); };
  }, [session]);

  const running = jobs.filter((j) => !j.done && !j.cancelled).length;
  const status = (j: JobInfo) =>
    j.cancelled ? 'cancelled'
    : !j.done ? `running ${j.elapsed.toFixed(0)} s${j.phase ? ` · ${j.phase}` : ''}`
    : j.stored ? 'from the database'
    : j.ok === false ? 'failed'
    : `done in ${j.elapsed.toFixed(1)} s`;
  return (
    <div className="pane">
      <div className="pane-header" style={{ color: 'var(--fg-dim)' }}>
        {running ? `${running} running` : 'No lift running'} · {jobs.length} jobs
      </div>
      <div className="pane-body mono">
        {jobs.length === 0 ? <div className="empty">Lifts run here in the background.</div> :
          [...jobs].reverse().map((j) => (
            <div key={j.id} className="vrow" style={{ display: 'flex', gap: 8, padding: '0 6px', cursor: 'pointer' }}
                 onClick={() => openFunction(big(j.addr))} title="Open the function">
              <span style={{ color: 'var(--func)', flex: 1, overflow: 'hidden', textOverflow: 'ellipsis' }}>{j.name}</span>
              <span style={{ color: 'var(--fg-dim)' }}>{j.addr}</span>
              <span style={{ color: !j.done && !j.cancelled ? 'var(--accent)' : j.ok === false ? 'var(--danger)' : 'var(--fg-dim)', minWidth: 150 }}>{status(j)}</span>
              {!j.done && !j.cancelled &&
                <button className="btn small" onClick={(e) => { e.stopPropagation(); cancelJob(j.id); }}>Cancel</button>}
            </div>
          ))}
      </div>
    </div>
  );
}
