// node utils/js-run.js FILE: runs FILE as a script in a fresh context and
// prints its console output and completion value (tests compare original,
// formatted and deobfuscated versions; only for trusted test inputs).
const fs = require('fs'), vm = require('vm');
const out = [];
const sandbox = { console: { log: (...a) => out.push(a.map(String).join(' ')) }, require, module: {}, exports: {}, atob, btoa, setInterval: () => 0, clearInterval: () => {} };
sandbox.globalThis = sandbox; sandbox.window = sandbox;
try {
  const v = vm.runInNewContext(fs.readFileSync(process.argv[2], 'utf8'), sandbox, { timeout: 20000 });
  out.push('=> ' + (typeof v === 'string' ? v.slice(0, 200) : typeof v));
} catch (e) { out.push('THROW ' + e.constructor.name + ': ' + e.message.slice(0, 100)); }
console.log(out.join('\n'));
