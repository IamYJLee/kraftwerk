# Obfuscated samples

`../programs/features.js` obfuscated with the public javascript-obfuscator
5.11.0 (`--seed 1`), one file per option set:

| File | Options |
| --- | --- |
| features.default.js | (defaults) |
| features.b64.js | `--string-array true --string-array-encoding base64 --string-array-threshold 1 --string-array-rotate true --string-array-shuffle true --string-array-wrappers-count 2 --string-array-index-shift true` |
| features.rc4.js | `--string-array true --string-array-encoding rc4 --string-array-threshold 1 --string-array-wrappers-type function --string-array-wrappers-chained-calls true` |
| features.cff.js | `--control-flow-flattening true --control-flow-flattening-threshold 1` |
| features.dead.js | `--dead-code-injection true --dead-code-injection-threshold 1` |
| features.expr.js | `--numbers-to-expressions true --split-strings true --split-strings-chunk-length 3 --transform-object-keys true --unicode-escape-sequence true --simplify true` |

The presets with `selfDefending` (low, medium, high) are not here yet:
their code checks its own formatting and loops forever once reformatted
(J3 disarms it).
