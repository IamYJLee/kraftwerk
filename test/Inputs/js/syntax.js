#!/usr/bin/env node
"use strict";
'another directive';
// Literals
var n = [0, 1.5, .5, 5., 1e21, 1e-7, 0x1F, 0o17, 0b101, 1_000_000, 0.1, 123456789012345680000, 2e308 - 1];
var s = ["dq", 'sq', "esc \n\t\\ \" \x41 B \u{1F600} \
continued", ' ', "é ü 中文 😀"];
var big = [10n, 0x1Fn, 1_0n];
var re = [/ab+c/gi, /[/\]]+/u, /a\/b/, /(?<name>x)\k<name>/v];
var tpl = `plain`, tpl2 = `a${1 + 1}b${`nested ${x}`}c`, tag = String.raw`\unicode${x}\n`;
var misc = [true, false, null, this, undefined, NaN, Infinity];
// Expressions
a = b ? c : d ? e : f;
a = b || c && d | e ^ f & g == h != i === j !== k < l > m <= n >= o << p >> q >>> r + s - t * u / v % w ** x ** y;
a = (b, c), d;
a ??= b; a ||= c; a &&= d; a += 1; a -= 1; a *= 2; a /= 2; a %= 2; a **= 2; a <<= 1; a >>= 1; a >>>= 1; a &= 1; a |= 1; a ^= 1;
a = !b, ~c, -d, +e, typeof f, void 0, delete g.h, ++i, --j, k++, l--;
a = (b ?? c) || d;
a = x in y, x instanceof Y;
a = obj?.prop?.[key]?.(arg).then?.x;
a = new Foo, new Foo(1, ...rest), new new Bar()(), new a.b.C(), new (f())();
a = f(...args, x), g(), h(a)(b)(c);
a = obj.class.if.new, obj["computed"], arr[0][1];
a = function () {}, function named(a, b = 1, ...c) { return a; };
a = function* gen() { yield; yield 1; yield* other(); };
a = async function () { await x; for await (const y of z); };
a = () => 1, x => x * 2, (x, y) => { return x + y; }, async x => await x, async (a, {b, c} = {}, [d, , e] = []) => {};
a = ({a, b: c, [d]: e, ...f} = g);
[a, b, ...c] = [1, 2, 3, 4];
({ x = 1, y: { z } } = o);
a = { a, b: 1, 'c': 2, 3: 4, [d]: 5, e() {}, get f() { return 1; }, set f(v) {}, async g() {}, *h() {}, async *i() {}, ...j, get: 1, set: 2, async: 3, new: 4 };
a = class {}, class B extends A { constructor() { super(); super.x(); } static s = 1; #p = 2; get #q() { return this.#p; } static { init(); } static async *m() {} 'quoted'() {} [computed] = 3; static #r; has(o) { return #p in o; } };
a = function () { return new.target; };
a = import("./mod.js");
// Statements
if (a) b(); else if (c) d(); else { e(); }
for (var i = 0; i < 10; i++) {}
for (let i = 0, j = 1; ; ) break;
for (const k in obj) continue;
for (const [k, v] of Object.entries(obj)) {}
for (x of y);
for (x.y in z);
for (;;) {}
while (a) a--;
do a++; while (a < 10)
outer: for (;;) { inner: while (1) { break outer; continue inner; } }
switch (x) { case 1: case 2: f(); break; default: g(); }
try { a(); } catch (e) { b(); } finally { c(); }
try { a(); } catch { b(); }
throw new Error("x");
label: { break label; }
debugger;
;
function decl(a, [b, c], {d, e: [f]}, g = h, ...i) { return; }
async function asyncDecl() {}
function* genDecl() {}
async function* asyncGenDecl() {}
class Decl { static async method() {} }
let l1 = 1, l2;
const c1 = 2;
var { a: va, ...vrest } = obj, [vb, ...vc] = arr;
// ASI
var asi = 1
asi
++asi
var r = function () {
  return
  1
}
x
/foo/g
let let1 = a
(b)
