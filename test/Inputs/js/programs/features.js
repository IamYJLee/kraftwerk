// A deterministic program exercising many language features; prints one
// line per check (used to compare obfuscated, formatted and deobfuscated
// versions in node).
function checksum(s) {
  var h = 0x811c9dc5;
  for (var i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = (h * 0x01000193) >>> 0;
  }
  return h.toString(16);
}
class Counter {
  #count = 0;
  constructor(start) { this.#count = start; }
  inc(by = 1) { this.#count += by; return this; }
  get value() { return this.#count; }
  static from(n) { return new Counter(n); }
}
const words = ['alpha', 'beta', 'gamma', 'delta'];
const lengths = words.map((w) => w.length);
const { length, 0: first } = words;
const [a, , c, ...rest] = lengths;
function* range(n) { for (let i = 0; i < n; i++) yield i * i; }
const squares = [...range(6)];
const obj = { x: 1, y: 2, nested: { z: [3, 4] }, ['k' + 1]: 'v' };
let text = '';
for (const k in obj) text += k + ',';
const tpl = `${first}-${a + c}-${rest.join('|')}`;
const label = (n) => n % 15 === 0 ? 'FizzBuzz' : n % 3 === 0 ? 'Fizz' : n % 5 === 0 ? 'Buzz' : String(n);
let fizz = [];
for (let n = 1; n <= 15; n++) fizz.push(label(n));
const parsed = JSON.parse('{"a":[1,2,{"b":null}],"c":"\\u00e9"}');
const re = /(\d+)-(\w+)/g;
const matches = [];
let m;
while ((m = re.exec('12-ab 34-cd')) !== null) matches.push(m[2] + m[1]);
const bits = [(0xdeadbeef | 0), (0xdeadbeef >>> 0), (-1 >>> 28), (5 & 3) ^ (5 | 3), ~7, 1 << 31];
let caught = 'none';
try { null.x; } catch (e) { caught = e instanceof TypeError ? 'TypeError' : 'other'; } finally { caught += '!'; }
console.log(checksum('kraftwerk'));
console.log(Counter.from(40).inc().inc(1).value);
console.log(length, first, a, c, rest.join(','));
console.log(squares.join(' '));
console.log(text, JSON.stringify(obj));
console.log(tpl);
console.log(fizz.join(' '));
console.log(JSON.stringify(parsed), parsed.c.length);
console.log(matches.join(','));
console.log(bits.join(','));
console.log(caught, typeof undefined, typeof null, 0.1 + 0.2, 2 ** 10, 7 % -3);
