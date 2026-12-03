#!/usr/bin/env node
// The canonical tree of a JavaScript file as Babel parses it (ESTree mode),
// in the form kraftwerk-js --emit=canonical writes (lib/JS/AST.cpp,
// writeCanonical): one node per line, keys sorted, no positions, null /
// false / empty-list fields left out, numbers as String(n), strings with
// every unit outside printable ASCII as \uXXXX.
//   node utils/js-oracle.mjs FILE [--module|--script]
// @babel/parser comes from $KRAFTWERK_BABEL_PARSER or web/node_modules.
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const parserPath = process.env.KRAFTWERK_BABEL_PARSER || join(here, '..', 'web', 'node_modules', '@babel', 'parser');
const { parse } = require(parserPath);


const skip = new Set(['start', 'end', 'loc', 'range', 'extra', 'comments', 'leadingComments',
  'trailingComments', 'innerComments', 'interpreter', 'errors', 'tokens']);

function esc(s) {
  let out = '"';
  for (let i = 0; i < s.length; i++) {
    const u = s.charCodeAt(i);
    out += u >= 0x20 && u < 0x7f && u !== 34 && u !== 92 ? s[i] : '\\u' + u.toString(16).padStart(4, '0');
  }
  return out + '"';
}
const dropped = (v) => v === null || v === undefined || v === false || (Array.isArray(v) && v.length === 0);
const ind = (d) => '\n' + '  '.repeat(d);

function emit(v, d) {
  if (v === null) return 'null';
  if (Array.isArray(v)) return '[' + v.map((e) => ind(d + 1) + emit(e, d + 1)).join('') + ']';
  if (typeof v === 'string') return esc(v);
  if (typeof v === 'number') return String(v);
  if (typeof v === 'boolean') return String(v);
  if (typeof v === 'object') {
    const isNode = typeof v.type === 'string';
    let keys = Object.keys(v).filter((k) => !skip.has(k) && k !== 'type' && !dropped(v[k]));
    if (isNode && v.type === 'Literal' && (v.regex || v.bigint !== undefined)) keys = keys.filter((k) => k !== 'value');
    keys.sort();
    const body = keys.map((k) => ind(d + 1) + k + '=' + emit(v[k], d + 1)).join('');
    return isNode ? '(' + v.type + body + ')' : '{' + body + '}';
  }
  return String(v);
}
export function canonical(program) {
  return emit(program, 0);
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const file = process.argv[2];
  const src = readFileSync(file, 'utf8');
  const module = process.argv.includes('--module') ||
    (!process.argv.includes('--script') && /^\s*(import[\s{*'"]|export[\s{*])/m.test(src));
  const ast = parse(src, {
    sourceType: module ? 'module' : 'script',
    plugins: [['estree', { classFeatures: true }]],
  });
  process.stdout.write(canonical(ast.program) + '\n');
}
