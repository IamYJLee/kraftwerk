// Chat with the local LLM. The server runs the agent loop and streams
// tokens, tool calls and tool results; the chat history (OpenAI messages)
// lives here and is saved per binary.

import { Fragment, useEffect, useRef, useState, type ReactNode } from 'react';
import { api, big, hex, streamAgent } from '../api';
import {
  getState, navigate, refreshAnnotations, refreshFunctions, setState, useStore,
  type AgentItem, type ChatMessage, clearLiftCache, displayName, refreshSummaries, pollNaming, reloadLift,
} from '../store';
import { dexContext, openMethod, refreshDexAnnotations, symLabel } from './DexPanes';
import { gotoLine, jsContext, refreshJsView } from './JsPanes';
import { refreshWasmFunctions, wasmContext } from './WasmPanes';

// Addresses (native binaries) and DEX method symbols Lpkg/Cls;->name(args)Ret.
const ADDR = /\b(0x[0-9a-fA-F]{3,16})\b|(L[\w/$]+;->[\w$<>-]+\([\w/$;\[]*\)[\w/$;\[]+)/g;

function Linkified({ text }: { text: string }) {
  const parts: ReactNode[] = [];
  let last = 0, k = 0;
  for (const m of text.matchAll(ADDR)) {
    if (m.index! > last) parts.push(text.slice(last, m.index));
    const a = m[0];
    if (m[2]) parts.push(<a key={k++} className="addr-link" onClick={() => openMethod(a)}>{a}</a>);
    else parts.push(<a key={k++} className="addr-link" onClick={() => navigate(big(a))}>{a}</a>);
    last = m.index! + a.length;
  }
  parts.push(text.slice(last));
  return <>{parts}</>;
}

/** Minimal markdown: code fences, inline code, bold, headings, lists. */
function Markdown({ text }: { text: string }) {
  const blocks: ReactNode[] = [];
  const lines = text.split('\n');
  let i = 0, k = 0;
  const inline = (s: string): ReactNode[] => {
    const out: ReactNode[] = [];
    const re = /(`[^`]+`|\*\*[^*]+\*\*)/g;
    let last = 0;
    for (const m of s.matchAll(re)) {
      if (m.index! > last) out.push(<Linkified key={k++} text={s.slice(last, m.index)} />);
      const t = m[0];
      if (t.startsWith('`')) out.push(<code key={k++}><Linkified text={t.slice(1, -1)} /></code>);
      else out.push(<b key={k++}><Linkified text={t.slice(2, -2)} /></b>);
      last = m.index! + t.length;
    }
    out.push(<Linkified key={k++} text={s.slice(last)} />);
    return out;
  };
  while (i < lines.length) {
    const l = lines[i];
    if (l.startsWith('```')) {
      const code: string[] = [];
      ++i;
      while (i < lines.length && !lines[i].startsWith('```')) code.push(lines[i++]);
      ++i;
      blocks.push(<pre key={k++}><code><Linkified text={code.join('\n')} /></code></pre>);
      continue;
    }
    if (/^#{1,3} /.test(l)) {
      const lvl = l.match(/^#+/)![0].length;
      const H = (`h${lvl}`) as 'h1' | 'h2' | 'h3';
      blocks.push(<H key={k++}>{inline(l.replace(/^#+ /, ''))}</H>);
      ++i;
      continue;
    }
    if (/^\s*([-*]|\d+\.) /.test(l)) {
      const items: string[] = [];
      const ordered = /^\s*\d+\. /.test(l);
      while (i < lines.length && /^\s*([-*]|\d+\.) /.test(lines[i])) items.push(lines[i++].replace(/^\s*([-*]|\d+\.) /, ''));
      const L = ordered ? 'ol' : 'ul';
      blocks.push(<L key={k++}>{items.map((it, j) => <li key={j}>{inline(it)}</li>)}</L>);
      continue;
    }
    if (l.trim() === '') { ++i; continue; }
    const para: string[] = [];
    while (i < lines.length && lines[i].trim() !== '' && !lines[i].startsWith('```') && !/^#{1,3} /.test(lines[i]) && !/^\s*([-*]|\d+\.) /.test(lines[i]))
      para.push(lines[i++]);
    blocks.push(<p key={k++}>{inline(para.join('\n'))}</p>);
  }
  return <>{blocks}</>;
}

function ToolCard({ item }: { item: AgentItem }) {
  const t = item.tool!;
  let args = t.args;
  try { args = Object.entries(JSON.parse(t.args)).map(([k, v]) => `${k}=${typeof v === 'string' ? v : JSON.stringify(v)}`).join(' '); } catch { /* raw */ }
  const err = t.result?.startsWith('error:');
  return (
    <details className={'toolcard' + (err ? ' err' : '')}>
      <summary>
        <span>{t.result === undefined ? <span className="spinner" style={{ display: 'inline-block', width: 10, height: 10 }} /> : err ? '✗' : '✓'}</span>
        <span className="tname">{t.name}</span>
        <span className="targs">{args}</span>
        {t.seconds !== undefined && <span className="tmeta">{t.seconds.toFixed(2)}s · {t.chars} chars</span>}
      </summary>
      <pre><Linkified text={t.result ?? '…'} /></pre>
    </details>
  );
}

let abort: AbortController | null = null;

function saveConversation() {
  const s = getState();
  api.setExtra('agent', { chat: s.chat.slice(-200), items: s.agentItems.slice(-300) }).catch(() => {});
}

export async function askAgent(question: string, selection = '') {
  const s = getState();
  if (s.agentBusy || !question.trim()) return;
  const userMsg: ChatMessage = { role: 'user', content: question };
  setState({ chat: [...s.chat, userMsg], agentItems: [...s.agentItems, { kind: 'user', text: question }], agentBusy: true });
  const context = s.session?.kind === 'wasm' ? { ...wasmContext(), selection } : s.session?.kind === 'js' ? { ...jsContext(), selection } : s.session?.kind === 'dex' ? { ...dexContext(), selection } : {
    function: s.func?.addr,
    cursor: s.cursor !== null ? hex(s.cursor) : undefined,
    abi: s.liftOptions.abi,
    selection,
  };
  abort = new AbortController();
  let live: AgentItem | null = null;
  let reasoning: AgentItem | null = null;
  const pushItem = (it: AgentItem) => setState((st) => ({ agentItems: [...st.agentItems, it] }));
  const touch = () => setState((st) => ({ agentItems: [...st.agentItems] }));
  try {
    await streamAgent({ messages: getState().chat, context }, (e) => {
      switch (e.type) {
        case 'token':
          if (!live) { live = { kind: 'assistant', text: '' }; pushItem(live); }
          live.text += e.data.text;
          touch();
          break;
        case 'reasoning':
          if (!reasoning) { reasoning = { kind: 'reasoning', text: '' }; pushItem(reasoning); }
          reasoning.text += e.data.text;
          touch();
          break;
        case 'message':
          setState((st) => ({ chat: [...st.chat, e.data as ChatMessage] }));
          live = null;
          reasoning = null;
          break;
        case 'tool_call':
          pushItem({ kind: 'tool', text: '', tool: { id: e.data.id, name: e.data.name, args: e.data.arguments } });
          break;
        case 'tool_result':
          setState((st) => ({
            agentItems: st.agentItems.map((it) => it.kind === 'tool' && it.tool!.id === e.data.id && it.tool!.result === undefined
              ? { ...it, tool: { ...it.tool!, result: e.data.content, chars: e.data.chars, seconds: e.data.seconds } } : it),
          }));
          break;
        case 'navigate':
          navigate(big(e.data.addr));
          break;
        case 'open_method':
          openMethod(e.data.sym);
          break;
        case 'goto_line':
          gotoLine(Number(e.data.line));
          break;
        case 'annotate':
          if (getState().session?.kind === 'wasm') refreshWasmFunctions();
          else if (getState().session?.kind === 'js') refreshJsView();
          else if (getState().session?.kind === 'dex') refreshDexAnnotations();
          else if (e.data.vars) reloadLift();
          else refreshAnnotations().then(refreshFunctions);
          break;
        case 'summaries':
          refreshSummaries();
          break;
        case 'reload':
          api.state().then((r) => { clearLiftCache(); setState({ session: r.session }); refreshFunctions(); });
          break;
        case 'error':
          pushItem({ kind: 'error', text: e.data.message });
          break;
      }
    }, abort.signal);
  } catch (e: any) {
    if (e.name !== 'AbortError') pushItem({ kind: 'error', text: String(e.message ?? e) });
  } finally {
    abort = null;
    setState({ agentBusy: false });
    saveConversation();
  }
}

export function stopAgent() {
  api.agentStop().catch(() => {});
  abort?.abort();
}

export function AgentPane() {
  const items = useStore((s) => s.agentItems);
  const busy = useStore((s) => s.agentBusy);
  const agent = useStore((s) => s.agent);
  const func = useStore((s) => s.func);
  const session = useStore((s) => s.session);
  const naming = useStore((s) => s.naming);
  const [text, setText] = useState('');
  const [reach, setReach] = useState<{ reachable: boolean; local: boolean; models?: string[] } | null>(null);
  const log = useRef<HTMLDivElement>(null);
  const stick = useRef(true);

  useEffect(() => {
    const el = log.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [items]);

  useEffect(() => {
    api.agentModels().then(setReach).catch(() => setReach(null));
  }, [agent?.endpoint]);

  const isDex = session?.kind === 'dex';
  const isJs = session?.kind === 'js';
  const isWasm = session?.kind === 'wasm';
  useEffect(() => { if (session) pollNaming(); }, [session?.path]);

  const send = () => {
    const q = text;
    setText('');
    stick.current = true;
    askAgent(q);
  };

  const suggestions = isWasm ? [
    'What does the selected WebAssembly function do?',
    'Lift and deobfuscate this function, then rename it cleanly.',
    'Check libraries/crypto fingerprints and strings in this module.',
    'Emulate this function on sample inputs and describe its output.',
  ] : isJs ? [
    'What does the function at the cursor do?',
    'Give the variables of this function meaningful names.',
    'Which functions decode strings, and how?',
    'Give an overview of this file: what does it do?',
  ] : isDex ? [
    'What does this method do?',
    'Deobfuscate this method and explain the result.',
    'Which strings does the app decrypt, and where are they used?',
    'Who calls this method, and with what?',
  ] : [
    'What does this function do?',
    'Lift this function and explain the result; rename it if you understand it.',
    'Are there unresolved jumps here? Why?',
    'Emulate this function with a few inputs and describe what it returns.',
  ];

  return (
    <div className="pane">
      <div className="pane-header">
        <span style={{ color: reach?.reachable ? 'var(--ok)' : 'var(--danger)' }} title={reach?.reachable ? 'endpoint reachable' : 'endpoint not reachable'}>●</span>
        <span style={{ color: 'var(--fg-dim)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', flex: 1 }}>
          {agent?.model || reach?.models?.[0] || 'default model'} @ {agent?.endpoint}
          {reach && !reach.local && <span style={{ color: 'var(--warn)' }}> (not local)</span>}
        </span>
        {!isDex && !isWasm && <button className="btn small" disabled={!session || naming?.running}
                title={isJs ? 'Let the model name functions and their variables (innermost first) from the formatted code'
                            : 'Let the model name every function (bottom-up, callees first) from its lifted code, strings and imports'}
                onClick={() => setState({ dialog: { kind: 'nameAll' } })}>Name functions…</button>}
        {isDex && <button className="btn small" disabled={!session || naming?.running}
                title="Let the model find names for obfuscated classes and methods: methods callees first from their deobfuscated pseudo-Java, then classes from their methods, fields and strings"
                onClick={() => setState({ dialog: { kind: 'nameAllDex' } })}>Name classes &amp; methods…</button>}
        <button className="btn small" onClick={() => setState({ dialog: { kind: 'agentSettings' } })}>Settings</button>
        <button className="btn small" disabled={busy} onClick={() => { setState({ chat: [], agentItems: [] }); saveConversation(); }}>Clear</button>
      </div>
      {naming && (naming.running || (naming.log?.length ?? 0) > 0 || !!naming.error) && <NamingPanel dex={isDex} />}
      <div className="agent-log" ref={log}
           onScroll={(e) => { const t = e.currentTarget; stick.current = t.scrollTop + t.clientHeight > t.scrollHeight - 40; }}>
        {items.length === 0 && (
          <div className="empty" style={{ textAlign: 'left' }}>
            <p>{isJs ? 'Ask about the file. The agent can list functions, read the formatted code and give variables and functions meaningful names (checked so the program keeps its meaning).' : isDex ? 'Ask about the app. The agent can list classes, read methods (pseudo-Java, smali, IR), deobfuscate, and follow cross references on its own.'
                      : 'Ask about the code. The agent can disassemble, lift, compile, emulate, search, and rename on its own.'}</p>
            {reach && !reach.reachable && (
              <p style={{ color: 'var(--warn)' }}>
                The LLM endpoint is not reachable. Start llama.cpp, e.g.<br />
                <code>llama-server -m model.gguf --jinja -c 32768 --port 8080</code>
              </p>
            )}
            {session && suggestions.map((s) => (
              <div key={s}><a className="addr-link" style={{ fontFamily: 'inherit' }} onClick={() => askAgent(s)}>{s}</a></div>
            ))}
          </div>
        )}
        {items.map((it, i) => {
          if (it.kind === 'tool') return <ToolCard key={i} item={it} />;
          if (it.kind === 'assistant')
            return <div key={i} className={'msg assistant' + (busy && i === items.length - 1 ? ' typing' : '')}><Markdown text={it.text} /></div>;
          if (it.kind === 'reasoning') return <div key={i} className="msg reasoning">{it.text}</div>;
          if (it.kind === 'error') return <div key={i} className="msg error">{it.text}</div>;
          return <div key={i} className="msg user">{it.text}</div>;
        })}
        {busy && items[items.length - 1]?.kind !== 'assistant' && (
          <div className="progress" style={{ justifyContent: 'flex-start', padding: 4 }}><div className="spinner" /> working…</div>
        )}
      </div>
      <div className="agent-input">
        <textarea
          placeholder={session ? 'Ask about the code… (Enter sends, Shift+Enter for a new line)' : 'Open a binary first'}
          value={text}
          disabled={!session}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); if (!busy) send(); }
            e.stopPropagation();
          }}
        />
        <div className="row">
          <span className="grow">Context: {func ? <Fragment>{displayName(big(func.addr))} ({func.addr})</Fragment> : 'none'}</span>
          {busy ? <button className="btn" onClick={stopAgent}>Stop</button>
                : <button className="btn primary" disabled={!text.trim() || !session} onClick={send}>Send</button>}
        </div>
      </div>
    </div>
  );
}

/** The obfuscated name in a DEX symbol: "Lcom/a/b;" -> "b", "...->c(I)V" -> "b.c". */
function dexOriginal(sym: string): string {
  const [cls, member] = sym.split('->');
  const simple = cls.replace(/^L/, '').replace(/;$/, '').split('/').pop() ?? cls;
  return member ? `${simple}.${member.split('(')[0]}` : simple;
}

function NamingPanel({ dex }: { dex: boolean }) {
  const n = useStore((s) => s.naming)!;
  const [open, setOpen] = useState(true);
  const pct = n.total ? Math.round(100 * (n.done ?? 0) / n.total) : 0;
  return (
    <div className="naming">
      <div className="naming-head">
        <b>{dex ? 'Naming classes and methods' : 'Naming functions'}</b>
        <span style={{ color: 'var(--fg-dim)' }}>
          {n.phase}{n.total ? ` · ${n.done}/${n.total} · ${n.renamed} renamed` : ''}{n.variables ? ` · ${n.variables} variables` : ''}{n.failed ? ` · ${n.failed} failed` : ''}
          {n.running && n.current ? ` · ${dex ? symLabel(n.current) : n.current}` : ''} · {(n.seconds ?? 0).toFixed(0)}s
        </span>
        <span style={{ flex: 1 }} />
        {n.running
          ? <button className="btn small" onClick={() => api.stopNaming().then(pollNaming)}>Stop</button>
          : <button className="btn small" onClick={() => setState({ naming: null })}>Close</button>}
        <button className="btn small ghost" onClick={() => setOpen(!open)}>{open ? '▾' : '▸'}</button>
      </div>
      <div className="naming-bar"><div style={{ width: pct + '%' }} /></div>
      {n.error && <div style={{ color: 'var(--danger)', fontSize: 12 }}>{n.error}</div>}
      {open && (
        <div className="naming-log mono">
          {(n.log ?? []).slice().reverse().map((e, i) => (
            <div key={i} title={e.comment ?? e.error ?? ''}>
              {e.sym
                ? <a className="addr-link" title={e.sym} onClick={() => e.sym!.includes('->') && openMethod(e.sym!)}>{dexOriginal(e.sym)}</a>
                : e.line !== undefined
                  ? <a className="addr-link" onClick={() => gotoLine(e.line!)}>line {e.line}</a>
                  : <a className="addr-link" onClick={() => navigate(big(e.addr ?? '0'))}>{(e.addr ?? '').replace(/^0x/, '')}</a>}{' '}
              {e.error ? <span style={{ color: 'var(--danger)' }}>{e.error.slice(0, 80)}</span>
                : <><span style={{ color: e.skipped || e.kept ? 'var(--fg-dim)' : 'var(--func)' }}>{e.name}{e.kept ? ' (kept)' : ''}</span>
                    {e.variables ? <span style={{ color: 'var(--ok)' }}> +{e.variables} variable{e.variables > 1 ? 's' : ''}</span> : null}
                    <span style={{ color: 'var(--fg-dim)' }}> {e.confidence !== undefined ? `(${e.confidence.toFixed(2)})` : ''} {e.comment && e.comment !== 'thunk' ? '— ' + e.comment : e.comment === 'thunk' ? '— thunk' : ''}</span></>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
