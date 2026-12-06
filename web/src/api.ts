// Client for kraftwerk-server's JSON API (docs/webui.md). Addresses are hex
// strings ("0x401000") on the wire and BigInt in the UI.

export type Hex = string;

export interface Segment { addr: Hex; name: string; size: number; exec: boolean; write: boolean }
export interface SessionInfo {
  /** 'dex' for a DEX/APK (then only path, name, format, dexFiles, classes, methods);
   *  'js' for a JavaScript file (path, name, format, module, functions, lines);
   *  'wasm' for a WebAssembly module. */
  kind?: 'dex' | 'js' | 'wasm';
  module?: boolean; lines?: number;
  dexFiles?: number; classes?: number; methods?: number;
  path: string; name: string; format: 'PE' | 'ELF' | 'Mach-O' | 'DEX' | 'APK' | 'JavaScript' | 'WebAssembly'; abi: string;
  /** What the loader wants the user to know (fat slice taken, encrypted text). */
  notes?: string[];
  entry: Hex; base: Hex; functions: number; imports: number;
  snapshot?: boolean;
  segments: Segment[];
  loader: null | { stopReason: string; stoppedAt: Hex; apiCalls: number; slots: number };
}
export interface AgentConfig {
  endpoint: string; model: string; temperature: number; maxSteps: number;
  maxToolChars: number; hasApiKey: boolean;
}
export interface JobInfo {
  id: string; addr: Hex; name: string; done: boolean; cancelled: boolean;
  stored: boolean; elapsed: number; ok?: boolean; phase?: string;
}
export interface FunctionRow { addr: Hex; name: string; size: number; insns: number; demangled?: string; tags?: string[] }
export interface Insn {
  addr: Hex; len: number; bytes: string; text: string; mnemonic: string;
  kind: 'other' | 'jump' | 'cjump' | 'call' | 'ret' | 'ijump' | 'icall' | 'invalid' | 'trap' | 'data';
  target?: Hex; targetName?: string; ref?: Hex; refName?: string;
  label?: string; comment?: string;
}
export interface TextView { text: string; addrs: string[] }
export interface Diagnostic { addr: Hex; kind: string; message: string }
export interface LiftResult {
  done: true; ok: boolean; error: string; addr: Hex;
  mach: TextView; llvm: TextView; llvmOpt: TextView; asm: TextView;
  /** Pseudo C of the C view (empty without an ABI). */
  /** `variables`: its parameters and locals as shown (the ones n renames). */
  pseudoC?: TextView & { variables?: string[] };
  diagnostics: Diagnostic[];
  stats: { iterations: number; tables: number; constantTargets: number; foldedBranches: number; revoked: number; provenBranches?: number; unresolved?: number };
  resolution?: Resolution | null;
  /** MBA simplification in this lift (see LiftPipeline.h, MBAStats). */
  mba?: { ran: boolean; candidates: number; simplified: number; rejected: number; llvmSimplified: number; llvmOpaque: number; small: number };
  instructions: number; ops: number; seconds: number;
}
export interface ImportInfo { slot: Hex; dll: string; name: string; refs: number; demangled?: string; prototype?: string; source?: string }
export interface ExportInfo { name: string; addr: Hex; ordinal: number; forwarder?: string; demangled?: string; prototype?: string; source?: string }

/** Decisions of a resolved lift: decided branches and indirect targets. */
export interface Resolution {
  branches: { at: Hex; taken: Hex; proven: boolean }[];
  indirect: { at: Hex; targets: Hex[] }[];
}
export interface LiftOptions {
  abi: string; resolve: boolean; mba: boolean; optimize: boolean; optLevel: number;
  returns?: 'state' | 'rax';
  calleeArity?: boolean;
  /** Evaluate the function through an interpreter it runs over constant
   *  bytecode (VM devirtualization). */
  devirtualize?: boolean;
  /** Treat the binary as a memory snapshot: fold loads from writable data
   *  sections when unwritten by the function. */
  snapshot?: boolean;
  /** Lift again instead of using the result stored in the project database. */
  fresh?: boolean;
}
export interface Summary { addr: Hex; intArgs: number; fpArgs: number; stackArgs: number; returnsRax: boolean; complete: boolean; source: string; proto: string; returnsFP?: number }
export interface AnalysisStatus { running: boolean; phase?: string; total?: number; done?: number; incomplete?: number; failed?: number; seconds?: number }
export interface NamingStatus {
  running: boolean; phase?: string; current?: string; error?: string;
  total?: number; done?: number; renamed?: number; skipped?: number; failed?: number; seconds?: number;
  /** Parameters and locals named (native). */
  variables?: number;
  /** Native sessions log `addr`, DEX sessions `sym` (class or method). */
  log?: { addr?: Hex; sym?: string; name?: string; comment?: string; confidence?: number; error?: string; skipped?: boolean;
          variables?: number; kept?: boolean; line?: number }[];
}
export interface NamingOptions {
  onlyUnnamed: boolean; comments: boolean; maxFunctions: number; parallel: number; minConfidence: number;
  /** Also name parameters and local variables in the pseudo C. */
  variables?: boolean;
  /** DEX and JavaScript: only names that look obfuscated; DEX: which kinds to name. */
  onlyObfuscated?: boolean; classes?: boolean; methods?: boolean;
}
export interface PatchFunction { addr: Hex; name: string; status: string; patched: boolean; wiped: boolean; trampoline: string; verification: string; verified: boolean }
export interface PatchResult { ok: boolean; error: string; output: string; section: string; sectionSize: number; functions: PatchFunction[]; notes: string[]; seconds: number }
export interface PatchRequest { functions: Hex[]; wipe: boolean; verify: boolean; gapKB: number }
export interface CveCandidate {
  addr: Hex; name: string; found: string; verdict: string; fix: string[]; vulnerable: string[];
  /** Where the evidence is: instructions with a fingerprint, the function entry. */
  marks?: { addr: Hex; side: string; what: string }[];
}
export interface CveResult {
  id: string; summary: string; verdict: string; text: string;
  versions: { addr: Hex; text: string; verdict: string }[];
  /** The binary's package from the local package database (or given). */
  package?: { manager?: string; package?: string; source?: string; version?: string; distro?: string; verdict?: string };
  hunks: {
    file: string; function: string; verdict: string; candidates: CveCandidate[];
    added: string[]; removed: string[]; context: string[];
    /** The hunk as in the diff: lines starting with '+', '-' or ' '. */
    lines: string[];
  }[];
}
export interface RecentFile { path: string; name: string; format: string; opened: number; exists: boolean }
export interface Xref { from: Hex; function: Hex; functionName: string; kind: string }
export interface FunctionExtent { addr: Hex; end: Hex; name: string; instructions: Hex[] }

export const hex = (a: bigint) => '0x' + a.toString(16);
export const big = (h: string) => BigInt(h.startsWith('0x') ? h : '0x' + h);

async function req<T>(method: string, url: string, body?: unknown): Promise<T> {
  const r = await fetch(url, {
    method,
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await r.text();
  let data: any = null;
  try { data = text ? JSON.parse(text) : null; } catch { throw new Error(text || r.statusText); }
  if (!r.ok) throw new Error(data?.error ?? r.statusText);
  return data as T;
}

export const api = {
  state: () => req<{ session: SessionInfo | null; agent: AgentConfig; version?: string }>('GET', '/api/state'),
  summaries: async (abi: string) => {
    const rows = await req<[Hex, number, number, number, boolean, boolean, string, string, number?][]>('GET', `/api/summaries?abi=${abi}`);
    return rows.map(([addr, intArgs, fpArgs, stackArgs, returnsRax, complete, source, proto, returnsFP]) =>
      ({ addr, intArgs, fpArgs, stackArgs, returnsRax, complete, source, proto, returnsFP }) as Summary);
  },
  analyze: (abi: string, redo = false, snapshot = false) => req<{ ok: boolean }>('POST', '/api/analyze', { abi, redo, snapshot }),
  analysis: () => req<AnalysisStatus>('GET', '/api/analyze'),
  cancelAnalysis: () => req<{ ok: boolean }>('DELETE', '/api/analyze'),
  recent: () => req<RecentFile[]>('GET', '/api/recent'),
  open: (path: string) => req<SessionInfo>('POST', '/api/open', { path }),
  /** Define or undefine data: 1, 2, 4, 8 bytes (db/dw/dd/dq), 0 undefines. */
  setDataType: (addr: Hex, size: number) => req<{ ok: boolean }>('POST', '/api/data-type', { addr, size }),
  /** Define a function at addr (its end from walking its code). */
  createFunction: (addr: Hex) =>
    req<{ addr: Hex; end: Hex; size: number; instructions: number; name: string }>('POST', '/api/function/create', { addr }),
  /** Define a string (C string, or UTF-16 if it looks like one) at addr. */
  makeString: (addr: Hex) => req<{ ok: boolean }>('POST', '/api/data-type', { addr, type: 'string' }),
  upload: async (file: File) => {
    const fd = new FormData();
    fd.append('file', file);
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const data = await r.json();
    if (!r.ok) throw new Error(data?.error ?? r.statusText);
    return data as SessionInfo;
  },
  /** CVE matching: {id} fetched (OSV and the fix commit), or local files. */
  cve: (body: { id?: string; advisory_file?: string; patch_file?: string; advisory_text?: string; patch_text?: string }) =>
    req<CveResult>('POST', '/api/cve', body),
  loader: (args: string, stopAt: string, anyway: boolean) =>
    req<any>('POST', '/api/loader', { args, stopAt, anyway }),
  functions: async () => {
    const rows = await req<[Hex, string, number, number, string?, string[]?][]>('GET', '/api/functions');
    return rows.map(([addr, name, size, insns, demangled, tags]) => ({
      addr, name, size, insns,
      demangled: demangled || undefined,
      tags: tags && tags.length ? tags : undefined,
    }));
  },
  bytes: (addr: bigint, len: number) =>
    req<{ addr: Hex; hex: string }>('GET', `/api/bytes?addr=${hex(addr)}&len=${len}`),
  disasm: (addr: bigint, count: number) =>
    req<Insn[]>('GET', `/api/disasm?addr=${hex(addr)}&count=${count}`),
  /** Up to `count` items that end at `addr` (scrolling up; at a segment
   *  start, the end of the previous segment). */
  disasmBefore: (addr: bigint, count: number) =>
    req<Insn[]>('GET', `/api/disasm?addr=${hex(addr)}&count=${count}&before=1`),
  imports: () => req<{ imports: ImportInfo[] }>('GET', '/api/imports').then((r) => r.imports),
  exports: () => req<{ exports: ExportInfo[] }>('GET', '/api/exports').then((r) => r.exports),
  cfg: (addr: Hex, resolution?: Resolution) =>
    resolution ? req<any>('POST', '/api/cfg', { addr, resolution }) : req<any>('GET', `/api/cfg?addr=${addr}`),
  functionAt: (addr: bigint) => req<FunctionExtent | null>('GET', `/api/function?addr=${hex(addr)}`),
  xrefs: (addr: bigint) => req<Xref[]>('GET', `/api/xrefs?addr=${hex(addr)}`),
  strings: (filter: string) =>
    req<[Hex, string, boolean][]>('GET', `/api/strings?filter=${encodeURIComponent(filter)}`),
  annotations: () => req<{ names: Record<Hex, string>; comments: Record<Hex, string> }>('GET', '/api/annotations'),
  annotate: (addr: bigint, a: { name?: string; comment?: string }) =>
    req<{ ok: boolean }>('POST', '/api/annotate', { addr: hex(addr), ...a }),
  /** Runs one agent tool directly; its text output. */
  tool: (name: string, args: Record<string, unknown>) =>
    req<{ output: string }>('POST', '/api/agent/tool', { name, arguments: args }).then((r) => r.output),
  lift: (addr: bigint, o: LiftOptions) => req<{ job: string }>('POST', '/api/lift', { addr: hex(addr), ...o }),
  job: (id: string) => req<LiftResult | { done: false; elapsed: number; phase?: string }>('GET', `/api/jobs/${id}`),
  cancelJob: (id: string) => req<{ ok: boolean }>('DELETE', `/api/jobs/${id}`),
  /** Lift jobs that ran or run in the background (newest last). */
  jobs: () => req<JobInfo[]>('GET', '/api/jobs'),
  getExtra: (key: string) => req<any>('GET', `/api/extra?key=${encodeURIComponent(key)}`),
  setExtra: (key: string, value: unknown) => req<any>('POST', `/api/extra?key=${encodeURIComponent(key)}`, value),
  agentConfig: () => req<AgentConfig>('GET', '/api/agent/config'),
  setAgentConfig: (c: Partial<AgentConfig> & { apiKey?: string }) => req<AgentConfig>('POST', '/api/agent/config', c),
  agentModels: () => req<{ reachable: boolean; local: boolean; models?: string[]; error?: string }>('GET', '/api/agent/models'),
  nameAll: (o: NamingOptions) => req<{ ok: boolean }>('POST', '/api/agent/name-all', o),
  naming: () => req<NamingStatus>('GET', '/api/agent/name-all'),
  stopNaming: () => req<{ ok: boolean }>('DELETE', '/api/agent/name-all'),
  patchBuild: (r: PatchRequest) => req<{ ok: boolean }>('POST', '/api/patch', r),
  patchStatus: () => req<{ running: boolean; elapsed?: number; result?: PatchResult }>('GET', '/api/patch'),
  patchCancel: () => req<{ ok: boolean }>('DELETE', '/api/patch'),
  patchIR: async (r: PatchRequest) => {
    const res = await fetch('/api/patch/ir', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(r) });
    const text = await res.text();
    if (!res.ok) { let m = text; try { m = JSON.parse(text).error; } catch { /* raw */ } throw new Error(m); }
    return text;
  },
  agentStop: () => req<{ ok: boolean }>('POST', '/api/agent/stop', {}),
};

export interface AgentEvent { type: string; data: any }

/** POSTs one agent turn and calls `onEvent` for each server-sent event. */
export async function streamAgent(body: unknown, onEvent: (e: AgentEvent) => void,
                                  signal: AbortSignal) {
  const r = await fetch('/api/agent', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body), signal,
  });
  if (!r.ok || !r.body) throw new Error(`agent request failed: ${r.status}`);
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const chunk = buf.slice(0, i);
      buf = buf.slice(i + 2);
      let type = 'message', data = '';
      for (const line of chunk.split('\n')) {
        if (line.startsWith('event: ')) type = line.slice(7);
        else if (line.startsWith('data: ')) data += line.slice(6);
      }
      try { onEvent({ type, data: data ? JSON.parse(data) : null }); } catch { /* ignore */ }
    }
  }
}
