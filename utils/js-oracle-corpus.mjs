#!/usr/bin/env node
// Babel's canonical trees for many files at once (see js-oracle.mjs):
//   node utils/js-oracle-corpus.mjs LIST OUTDIR
// For each file in LIST (one path per line) writes OUTDIR/N.babel (the
// tree) and OUTDIR/N.mode ("script" or "module": whichever Babel accepts,
// script first) and OUTDIR/N.path; files Babel rejects get N.skip.
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { canonical } from './js-oracle.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const { parse } = require(process.env.KRAFTWERK_BABEL_PARSER || join(here, '..', 'web', 'node_modules', '@babel', 'parser'));
const [list, out] = process.argv.slice(2);
const files = readFileSync(list, 'utf8').split('\n').filter(Boolean);
files.forEach((f, i) => {
  writeFileSync(join(out, i + '.path'), f);
  const src = readFileSync(f, 'utf8');
  for (const mode of ['script', 'module']) {
    try {
      const ast = parse(src, { sourceType: mode, plugins: [['estree', { classFeatures: true }]] });
      writeFileSync(join(out, i + '.babel'), canonical(ast.program) + '\n');
      writeFileSync(join(out, i + '.mode'), mode);
      return;
    } catch (e) {}
  }
  writeFileSync(join(out, i + '.skip'), '');
});
