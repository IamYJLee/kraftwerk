// Read-only CodeMirror view for lifted code: an address gutter from the
// server's line map, highlighting of the lines that belong to the cursor's
// instruction, and click-to-navigate.

import { useEffect, useRef } from 'react';
import { EditorState, RangeSetBuilder, StateEffect, StateField, type Extension } from '@codemirror/state';
import {
  Decoration, type DecorationSet, EditorView, GutterMarker, gutter, keymap,
  lineNumbers, drawSelection, highlightActiveLine,
} from '@codemirror/view';
import { syntaxHighlighting, foldGutter } from '@codemirror/language';
import { search, searchKeymap, highlightSelectionMatches } from '@codemirror/search';
import { defaultKeymap } from '@codemirror/commands';
import { highlightStyle } from '../lang/languages';

class AddrMarker extends GutterMarker {
  constructor(readonly text: string) { super(); }
  eq(o: AddrMarker) { return o.text === this.text; }
  toDOM() { const s = document.createElement('span'); s.textContent = this.text; return s; }
}

const setHighlight = StateEffect.define<string | null>();

function highlightField(addrs: string[]) {
  return StateField.define<DecorationSet>({
    create: () => Decoration.none,
    update(deco, tr) {
      for (const e of tr.effects)
        if (e.is(setHighlight)) {
          const b = new RangeSetBuilder<Decoration>();
          if (e.value) {
            for (let i = 0; i < addrs.length && i < tr.state.doc.lines; ++i)
              if (addrs[i] === e.value) {
                const line = tr.state.doc.line(i + 1);
                b.add(line.from, line.from, Decoration.line({ class: 'cm-addr-line' }));
              }
          }
          return b.finish();
        }
      return deco.map(tr.changes);
    },
    provide: (f) => EditorView.decorations.from(f),
  });
}

/** A range to mark: 1-based line, byte column and length (UTF-8, as the
 *  server counts), with a tooltip. */
export interface TextMark { line: number; col: number; len: number; title: string; className?: string }

/** UTF-16 offset in `s` of UTF-8 byte offset `bytes`. */
function charOffset(s: string, bytes: number): number {
  let b = 0, i = 0;
  while (i < s.length && b < bytes) {
    const cp = s.codePointAt(i)!;
    b += cp < 0x80 ? 1 : cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    i += cp >= 0x10000 ? 2 : 1;
  }
  return i;
}

function markDecorations(marks: TextMark[]): Extension {
  return EditorView.decorations.compute([], (state) => {
    const b = new RangeSetBuilder<Decoration>();
    const sorted = [...marks].sort((x, y) => x.line - y.line || x.col - y.col);
    for (const m of sorted) {
      if (m.line < 1 || m.line > state.doc.lines) continue;
      const line = state.doc.line(m.line);
      const from = line.from + charOffset(line.text, m.col);
      const to = line.from + charOffset(line.text, m.col + m.len);
      if (to <= from) continue;
      b.add(from, to, Decoration.mark({ class: m.className ?? 'cm-text-mark', attributes: { title: m.title } }));
    }
    return b.finish();
  });
}

/** A bubble in the gutter at the lines of one address (CVE evidence). */
export interface LineBadge { label: string; className: string; title: string; onClick: (x: number, y: number) => void }

class BadgeMarker extends GutterMarker {
  constructor(readonly badge: LineBadge) { super(); }
  eq(o: GutterMarker) { return o instanceof BadgeMarker && o.badge === this.badge; }
  toDOM() {
    const el = document.createElement('span');
    el.className = this.badge.className;
    el.textContent = this.badge.label;
    el.title = this.badge.title;
    el.onmousedown = (e) => { e.stopPropagation(); e.preventDefault(); };
    el.onclick = (e) => { e.stopPropagation(); this.badge.onClick(e.clientX, e.clientY); };
    return el;
  }
}

/** Normalized hex for matching line addresses ("0x0201230" -> "0x201230"). */
const normHex = (a: string) => { try { return '0x' + BigInt(a).toString(16); } catch { return a; } };

/** A gutter column with the bubbles (always visible, unlike line ends of
 *  wide code): on the first line of each address that has one. */
function badgeGutter(lineAddrs: string[], badges: Map<string, LineBadge>): Extension {
  const firstLine = new Map<number, LineBadge>();
  const seen = new Set<string>();
  lineAddrs.forEach((a, i) => {
    if (!a) return;
    const key = normHex(a);
    const badge = badges.get(key);
    if (!badge || seen.has(key)) return;
    seen.add(key);
    firstLine.set(i + 1, badge);
  });
  return gutter({
    class: 'cm-cve-gutter',
    lineMarker(v, line) {
      const b = firstLine.get(v.state.doc.lineAt(line.from).number);
      return b ? new BadgeMarker(b) : null;
    },
  });
}

function funcLinkDecorations(
  funcLinks: Map<string, bigint>,
  currentFuncAddr?: bigint,
  localVars?: Set<string>,
): Extension {
  return EditorView.decorations.compute([], (state) => {
    const b = new RangeSetBuilder<Decoration>();
    for (let ln = 1; ln <= state.doc.lines; ++ln) {
      const line = state.doc.line(ln);
      const t = line.text;
      if (t.startsWith('#')) continue;
      // Scan code portion of the line, skipping // comments and string/char literals.
      let i = 0;
      const n = t.length;
      while (i < n) {
        const ch = t[i];
        if (ch === '/' && t[i + 1] === '/') break;
        if (ch === '"' || ch === "'") {
          const q = ch;
          ++i;
          while (i < n && t[i] !== q) {
            if (t[i] === '\\') ++i;
            ++i;
          }
          ++i;
          continue;
        }
        if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || ch === '_') {
          const start = i;
          while (i < n && ((t[i] >= 'A' && t[i] <= 'Z') || (t[i] >= 'a' && t[i] <= 'z') ||
                           (t[i] >= '0' && t[i] <= '9') || t[i] === '_'))
            ++i;
          const id = t.slice(start, i);
          if (localVars?.has(id)) continue;
          let addr = funcLinks.get(id);
          if (addr === undefined) {
            const sub = /^sub_([0-9a-fA-F]+)$/.exec(id);
            if (sub) {
              try { addr = BigInt('0x' + sub[1]); } catch { /* ignore */ }
            }
          }
          if (addr === undefined) continue;
          // Skip the function's own top-level definition header (unindented line).
          if (currentFuncAddr !== undefined && addr === currentFuncAddr && !/^\s/.test(t))
            continue;
          // Require call syntax `id(` or an unambiguous symbol (`sub_...`, `__imp_...`, or non-indented-less ref).
          let j = i;
          while (j < n && (t[j] === ' ' || t[j] === '\t')) ++j;
          const isCall = t[j] === '(';
          const isExplicitFunc = /^sub_[0-9a-fA-F]+$/.test(id) || id.startsWith('__imp_');
          if (!isCall && !isExplicitFunc) continue;
          const hexAddr = '0x' + addr.toString(16);
          b.add(
            line.from + start,
            line.from + i,
            Decoration.mark({
              class: 'cm-func-link',
              attributes: {
                'data-func-addr': hexAddr,
                title: `${id} (${hexAddr}) — click to jump`,
              },
            }),
          );
          continue;
        }
        ++i;
      }
    }
    return b.finish();
  });
}

export interface CodeViewProps {
  text: string;
  addrs?: string[];
  language: Extension;
  highlight?: string | null;     // hex address
  onAddrClick?: (hex: string) => void;
  /** Map of function identifier -> address; matching calls become clickable links. */
  funcLinks?: Map<string, bigint>;
  /** Address of the currently displayed function (skips its own header line). */
  currentFuncAddr?: bigint;
  /** Parameter / local variable names of the current function (never linked). */
  localVars?: string[];
  /** Jump to a clicked function link. */
  onFuncClick?: (addr: bigint) => void;
  showLineNumbers?: boolean;
  marks?: TextMark[];
  /** Bubbles in a gutter next to the lines, by normalized hex address. */
  lineBadges?: Map<string, LineBadge>;
  /** N on an identifier (the word at the cursor): rename it. `line` and
   *  `col` (1-based, UTF-16 units) are where the cursor is. */
  onRenameWord?: (word: string, line: number, col: number) => void;
  /** Scroll to this 1-based line (and select it) when it changes. */
  scrollToLine?: { line: number; seq: number };
  /** The cursor moved to this 1-based line. */
  onCursorLine?: (line: number) => void;
}

export function CodeView({ text, addrs, language, highlight, onAddrClick, funcLinks, currentFuncAddr, localVars, onFuncClick, showLineNumbers = true, marks, lineBadges, onRenameWord, scrollToLine, onCursorLine }: CodeViewProps) {
  const host = useRef<HTMLDivElement>(null);
  const view = useRef<EditorView | null>(null);
  const clickRef = useRef(onAddrClick);
  clickRef.current = onAddrClick;
  const funcClickRef = useRef(onFuncClick);
  funcClickRef.current = onFuncClick;
  const renameRef = useRef(onRenameWord);
  renameRef.current = onRenameWord;
  const cursorRef = useRef(onCursorLine);
  cursorRef.current = onCursorLine;
  const addrRef = useRef<string[]>(addrs ?? []);

  useEffect(() => {
    if (!host.current) return;
    const lineAddrs = addrs ?? [];
    addrRef.current = lineAddrs;
    const exts: Extension[] = [
      EditorState.readOnly.of(true),
      EditorView.editable.of(false),
      // Read-only content takes no keyboard focus by itself: without it a
      // key (n on a variable, Ctrl+F) goes to the page's shortcuts.
      EditorView.contentAttributes.of({ tabindex: '0' }),
      drawSelection(),
      highlightActiveLine(),
      language,
      syntaxHighlighting(highlightStyle),
      search({ top: true }),
      highlightSelectionMatches(),
      keymap.of([{
        key: 'n',
        run: (v) => {
          if (!renameRef.current) return false;
          const w = v.state.wordAt(v.state.selection.main.head);
          if (!w) return false;
          const word = v.state.sliceDoc(w.from, w.to);
          if (!/^[A-Za-z_$][A-Za-z0-9_$]*$/.test(word)) return false;
          const head = v.state.selection.main.head;
          const line = v.state.doc.lineAt(head);
          renameRef.current(word, line.number, head - line.from + 1);
          return true;
        },
      }, ...searchKeymap, ...defaultKeymap]),
      highlightField(lineAddrs),
      EditorView.updateListener.of((u) => {
        if (u.selectionSet && cursorRef.current)
          cursorRef.current(u.state.doc.lineAt(u.state.selection.main.head).number);
      }),
      EditorView.domEventHandlers({
        mousedown(e, v) {
          if (e.button !== 0 || e.detail < 1) return false;
          if ((e.target as HTMLElement | null)?.closest('.cm-func-link') && e.detail === 1 && !e.altKey)
            return false;
          const pos = v.posAtCoords({ x: e.clientX, y: e.clientY });
          if (pos == null) return false;
          const line = v.state.doc.lineAt(pos).number;
          const a = addrRef.current[line - 1];
          if (a && clickRef.current && (e.detail >= 2 || e.altKey)) clickRef.current(a);
          return false;
        },
        click(e, v) {
          if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return false;
          if (v.state.selection.main.from !== v.state.selection.main.to) return false;
          const el = (e.target as HTMLElement | null)?.closest('.cm-func-link') as HTMLElement | null;
          const a = el?.getAttribute('data-func-addr');
          if (!a || !funcClickRef.current) return false;
          e.preventDefault();
          e.stopPropagation();
          try { funcClickRef.current(BigInt(a)); } catch { /* ignore */ }
          return true;
        },
      }),
    ];
    // Line numbers first (leftmost), then the instruction addresses.
    if (showLineNumbers) exts.push(lineNumbers());
    if (lineAddrs.some((a) => a)) {
      exts.push(gutter({
        class: 'cm-addr-gutter',
        lineMarker(v, line) {
          const n = v.state.doc.lineAt(line.from).number;
          const a = lineAddrs[n - 1];
          return a ? new AddrMarker(a.replace(/^0x/, '')) : null;
        },
        initialSpacer: () => new AddrMarker('000000000'),
        domEventHandlers: {
          mousedown(v, line) {
            const n = v.state.doc.lineAt(line.from).number;
            const a = lineAddrs[n - 1];
            if (a && clickRef.current) clickRef.current(a);
            return true;
          },
        },
      }));
    }
    if (marks?.length) exts.push(markDecorations(marks));
    if (funcLinks?.size) exts.push(funcLinkDecorations(funcLinks, currentFuncAddr, localVars ? new Set(localVars) : undefined));
    if (lineBadges?.size && lineAddrs.length) exts.push(badgeGutter(lineAddrs, lineBadges));
    exts.push(foldGutter());
    const v = new EditorView({ state: EditorState.create({ doc: text, extensions: exts }), parent: host.current });
    view.current = v;
    if (highlight) v.dispatch({ effects: setHighlight.of(highlight) });
    return () => { v.destroy(); view.current = null; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [text, addrs, language, showLineNumbers, marks, lineBadges, funcLinks, currentFuncAddr, localVars]);

  useEffect(() => {
    const v = view.current;
    if (!v) return;
    v.dispatch({ effects: setHighlight.of(highlight ?? null) });
    if (!highlight) return;
    const idx = addrRef.current.indexOf(highlight);
    if (idx < 0 || idx >= v.state.doc.lines) return;
    const line = v.state.doc.line(idx + 1);
    // Scroll only if the line is not visible.
    const rect = v.scrollDOM.getBoundingClientRect();
    const c = v.coordsAtPos(line.from);
    const inView = !!c && c.top >= rect.top && c.bottom <= rect.bottom;
    if (!inView) v.dispatch({ effects: EditorView.scrollIntoView(line.from, { y: 'center' }) });
  }, [highlight, text]);

  useEffect(() => {
    const v = view.current;
    if (!v || !scrollToLine || scrollToLine.line < 1 || scrollToLine.line > v.state.doc.lines) return;
    const line = v.state.doc.line(scrollToLine.line);
    v.dispatch({ selection: { anchor: line.from }, effects: EditorView.scrollIntoView(line.from, { y: 'start', yMargin: 40 }) });
    v.focus();
  }, [scrollToLine, text]);

  return <div className="cm-host" ref={host} />;
}
