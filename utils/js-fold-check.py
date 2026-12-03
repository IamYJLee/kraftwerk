#!/usr/bin/env python3
# Random constant JavaScript expressions over tricky primitive values (-0,
# NaN, numeric strings with whitespace, hex, binary, Infinity, empty
# strings, null, undefined, fresh objects) with every operator; each line
# prints the result's type and exact value. Folding must not change the
# output (test/JS/fold-semantics.test runs it in node before and after).
#   js-fold-check.py OUT.js [COUNT] [SEED]
import random, sys
out = sys.argv[1]
count = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
rng = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 5)
vals = ['0', '-0', '1', '-1', '0.5', '1e21', '1e-7', '2147483647', '2147483648', '-2147483649', '4294967296',
        '0x7fffffff', '1/0', '0/0', '-1/0', '""', '" "', '"0"', '"1"', '"-0"', '"0x10"', '"0b11"', '"0o17"',
        '" 12 "', '"1e3"', '"abc"', '"Infinity"', '"-Infinity"', '"1_0"', '".5"', '"5."', '"\\t7\\n"',
        '"\\u00e9"', '"a\\ud800"', 'true', 'false', 'null', 'undefined', '[]', '{}', '![]', 'void 0']
unops = ['-', '+', '!', '~', 'typeof ', 'void ']
binops = ['+', '-', '*', '/', '%', '**', '&', '|', '^', '<<', '>>', '>>>', '==', '!=', '===', '!==', '<', '>',
          '<=', '>=', '&&', '||', '??']
def gen(d):
    r = rng.random()
    if d == 0 or r < 0.3:
        return '(' + rng.choice(vals) + ')'
    if r < 0.45:
        return '(' + rng.choice(unops) + gen(d - 1) + ')'
    if r < 0.55:
        return '(' + gen(d - 1) + ' ? ' + gen(d - 1) + ' : ' + gen(d - 1) + ')'
    return '(' + gen(d - 1) + ' ' + rng.choice(binops) + ' ' + gen(d - 1) + ')'
lines = ['function show(v) { return typeof v + ":" + (Object.is(v, -0) ? "-0" : typeof v === "string" ? '
         'JSON.stringify(v) : String(v)); }']
for i in range(count):
    lines.append('try { console.log(%d, show(%s)); } catch (e) { console.log(%d, "throw", e.constructor.name); }'
                 % (i, gen(rng.randint(1, 4)), i))
open(out, 'w').write('\n'.join(lines) + '\n')
