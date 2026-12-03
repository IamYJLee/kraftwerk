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
| features.debug.js | `--debug-protection true --debug-protection-interval 100` |
| features.low.js | `--options-preset low-obfuscation --disable-console-output false` |
| features.medium.js | `--options-preset medium-obfuscation --disable-console-output false` |
| features.high.js | `--options-preset high-obfuscation --disable-console-output false` |

The `low`, `medium`, and `high` presets enable `selfDefending` (and `high`
adds `debugProtection` + `debugProtectionInterval`); `--disable-console-output
false` keeps `console.log` enabled so the difftest verifies all 11 output lines.
