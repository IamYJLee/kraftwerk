<p align="center">
  <img src="docs/images/logo.svg" width="96" alt="Kraftwerk logo">
</p>

<h1 align="center">Kraftwerk™</h1>

<p align="center">
  An MLIR-based lifter and deobfuscator for obfuscated code.<br>
  x86-64 · i386 · AArch64 · ARMv7 · Android DEX · JavaScript · WebAssembly<br>
  ELF · PE · Mach-O (macOS, iOS) · APK / DEX · JS / HTML · Wasm
</p>

---

Kraftwerk lifts machine code, Dalvik bytecode, JavaScript and WebAssembly into
MLIR, simplifies it there, and gives you LLVM IR, pseudo C, Java or deobfuscated
JavaScript back. It is built for code that does not want to be read:
computed jumps, opaque predicates, mixed boolean-arithmetic (MBA), encrypted
strings, flattened control flow and virtual-machine protection.

- **Exact lifting.** Registers are SSA values from the first instruction;
  flags are lazy; memory is an explicit token chain. Semantics are
  differentially tested against Unicorn, real hardware and Node/V8 WebAssembly.
- **Deobfuscation that proves what it does.** Jump tables and computed jumps
  are resolved exactly (unresolved edges stay visible), MBA expressions are
  simplified with [SiMBA++](https://github.com/pgarba/SiMBA-) and proven equivalent, DEX strings are decrypted
  and flattened methods un-flattened, JavaScript is deobfuscated in a
  sandboxed evaluator and MLIR pipeline (string arrays including base64/RC4,
  proxy objects, control-flow unflattening, `eval`/`Function`/JSFuck
  unpacking, anti-debug/self-defending guards, embedded `.wasm` extraction,
  and int32 MBA / Z3 opaque predicates), and WebAssembly modules are lifted
  through a `wasm` dialect with shadow-stack promotion, `br_table` unflattening,
  constant data-segment folding, sandboxed `start`/constructor execution and
  SiMBA++/Z3 simplification.
- **VM devirtualization**: a native, JavaScript or WebAssembly function that
  runs an interpreter over constant bytecode is evaluated through it; the
  recovered program is kept in the IR as a `vm` dialect.
- **CVE matching**: give a CVE id and Kraftwerk fetches the advisory and the
  fix commit, finds the changed functions in the binary (also stripped) and
  checks their lifted code for the fix. Guards the fix adds
  (`if (len > 260) return …`, `if (b->len >= b->cap) …` with struct
  layouts from DWARF, computed from the project's headers when there is
  no debug info, or inferred from the code's loads; sums, bitfields,
  `sizeof`) are proven present or missing with Z3 on the lifted
  CFG, so off-by-one fixes are decided too; for installed packages,
  the distribution's backported fixes count (dpkg / rpm version order).
- **Kraftwerk Studio**, a local web UI with a built-in LLM agent.

How it is built, and why on MLIR, is the subject of a blog series:
[reversing.software](https://reversing.software/).

![Kraftwerk Studio](docs/images/studio.png)
<sub>Kraftwerk Studio on an obfuscated AArch64 function from an Android
library (binary and function names hidden): functions, listing and graph,
hex view, and the resolved, MBA-simplified pseudo C.</sub>

## Contents

- [Quick start](#quick-start)
- [Examples](#examples)
- [Kraftwerk Studio](#kraftwerk-studio)
- [Building from source](#building-from-source)
- [How it works](#how-it-works)
- [Documentation](#documentation)

## Quick start

Download a release (Linux x64, Windows x64 or macOS arm64), unpack it, and run:

```sh
# Kraftwerk Studio: open http://127.0.0.1:8765
kraftwerk-server path/to/binary

# Lift one function to the C view from the command line
kraftwerk-server path/to/binary --tool=lift \
  --tool-args='{"addr":"main","view":"c","abi":"sysv"}'

# Lift an Android app's classes to Java, deobfuscated
kraftwerk-dex --emit=java --deobfuscate app.apk

# Deobfuscate JavaScript (or inline <script> blocks in HTML)
kraftwerk-js --deobfuscate obfuscated.js

# Lift and deobfuscate a WebAssembly module to pseudo C
kraftwerk-wasm --deobfuscate --emit=c module.wasm
```

Every tool prints its options with `--help`.

## Examples

All output below is real, produced by the tools from the test inputs in
`test/Inputs`.

### Mixed boolean-arithmetic

`mba_mul` hides a multiplication behind ands, ors and nots:

```asm
mov  rax, rdi
and  rax, rsi
mov  rcx, rdi
or   rcx, rsi
imul rax, rcx
mov  rcx, rsi
not  rcx
and  rcx, rdi
mov  rdx, rdi
not  rdx
and  rdx, rsi
imul rcx, rdx
add  rax, rcx
ret
```

Lifted to the C view, as written:

```sh
kraftwerk-server mba --tool=lift --tool-args='{"addr":"mba_mul","view":"c","abi":"sysv"}'
```

```c
uint64_t mba_mul(uint64_t rdi, uint64_t rsi) {
    uint64_t t1 = (rsi & rdi) * (rsi | rdi) + (rdi & ~rsi) * (rsi & ~rdi);
    return t1;
}
```

With MBA simplification (`"mba":true`, or `--mba` for `kraftwerk-lift`),
the result is proven equal at 64 bits before it is used:

```c
uint64_t mba_mul(uint64_t rdi, uint64_t rsi) {
    return rsi * rdi;
}
```

### VM devirtualization

`vm_mix` calls a small bytecode interpreter (`vm_run`: fetch, decode,
dispatch through a jump table) with a constant program. With
`"devirtualize":true` it is evaluated through the interpreter:

```sh
kraftwerk-server vm --tool=lift \
  --tool-args='{"addr":"vm_mix","view":"c","abi":"sysv","devirtualize":true}'
```

```c
; devirtualized: 8 virtual instructions in 1 interpreter run(s), 1 callee(s) evaluated, 429 operations
uint64_t vm_mix(uint64_t rdi, uint64_t rsi) {
    return (rdi * 3 + rsi) ^ 0x55;
}
```

The `mach` view keeps the recovered bytecode program, each instruction
followed by what its handler computed:

```mlir
vm.enter {bytecode = …, interpreter = …}
vm.insn {opcode = 0, …}            // ARG 0
vm.insn {opcode = 1, …}            // IMM 3
vm.insn {opcode = 4, …}            // MUL
%0 = arith.muli %arg7, %c3_i64 : i64
vm.insn {opcode = 0, …}            // ARG 1
vm.insn {opcode = 2, …}            // ADD
%1 = arith.addi %0, %arg6 : i64
vm.insn {opcode = 1, …}            // IMM 0x55
vm.insn {opcode = 5, …}            // XOR
%2 = arith.xori %1, %c85_i64 : i64
vm.insn {opcode = 7, …}            // RET
vm.exit {insns = 8 : i64}
```

`vm_keyed` decrypts its bytecode in a run-once initializer behind a
writable flag and decodes each fetched byte with a rolling key. The exact
evaluation cannot decide the flag, so it is evaluated again under an
assumption that the output states (and the stores the initializer makes
stay):

```c
; devirtualized: 10 virtual instructions in 1 interpreter run(s), 1 callee(s) evaluated, 850 operations
; devirtualized assuming writable memory held its initial value at entry: [0x2025b0, 1 byte] = 0x00
uint64_t vm_keyed(uint64_t rdi, uint64_t rsi) {
    ...
    return (((rdi - rsi) << 4) ^ (rsi * rdi)) + 1;
}
```

![Devirtualization in Studio](docs/images/devirt.png)
<sub>The same in Studio: the listing still shows the call into the
interpreter, the pseudo C shows what it computes.</sub>

### Android DEX

`Obf.classify` is a flattened state machine whose strings are encrypted
byte arrays:

![Obf.classify before deobfuscation](docs/images/dex-before.png)

```sh
kraftwerk-dex --emit=java --deobfuscate --class='LObf;' --method=classify classes.dex
```

```java
// deobfuscation: 4 strings decrypted, 10 jumps threaded, 2 rounds
public static String classify(int p0) {
    String str0;
    if (p0 != 1) {
        if (p0 != 2) {
            if (p0 >= 0) {
                str0 = "many";
            } else {
                str0 = "neg";
            }
        } else {
            str0 = "two";
        }
    } else {
        str0 = "one";
    }
    return str0;
}
```

### JavaScript

`features.medium.js` (generated by `javascript-obfuscator`) hides an FNV-1a
checksum behind rotated/encoded string arrays, proxy objects, split numeric
constants, dead branches and self-defending wrappers:

```js
function checksum(_0x5bd287){function _0x3556b8(_0x5aef0d,_0x270184,_0x17686b,_0x2e34dd){return a0_0x1aa4(_0x270184-0x3b0,_0x5aef0d);}const _0x470392={};function _0x15348a(_0x51f6ad,_0x1f10c1,_0x32cf0e,_0x2ec72c){return a0_0x1aa4(_0x2ec72c- -0x1e1,_0x51f6ad);}_0x470392[_0x15348a(-0x6,-0x10,-0x9,-0x6)]=function(_0x4233a7,_0x532427){return _0x4233a7<_0x532427;},...
```

```sh
kraftwerk-js --deobfuscate --deobfuscate-stats test/Inputs/js/obfuscated/features.medium.js
```

```js
// 17 string-array functions, 80 calls decoded, machinery removed
// 18 proxy uses inlined, 3 proxy objects removed, 0 dispatch loops undone
// 1 protections disarmed, 0 unpacked, 0 MBA simplified, 0 opaque predicates proved
// 14 expressions, 47 folded, 2 literals printed plainly, 3 dead branches removed
function checksum(_0x5bd287) {
  var _0x32dd08 = 2166136261;
  for (var _0x56f302 = 0; _0x56f302 < _0x5bd287.length; _0x56f302++) {
    _0x32dd08 ^= _0x5bd287.charCodeAt(_0x56f302), _0x32dd08 = _0x32dd08 * 16777619 >>> 0;
  }
  return _0x32dd08.toString(16);
}
```

### WebAssembly

`test/Inputs/wasm/vm.c` compiles four bytecode VMs (a `br_table` stack VM, a
rolling-key XOR-encrypted VM, a branching register VM, and a `call_indirect`
handler-table VM) to `.wasm` with `clang --target=wasm32 -O2`. With
`--devirtualize`, each interpreter collapses directly to clean pseudo C and
difftests bit-for-bit against Node/V8:

```sh
kraftwerk-wasm vm.wasm --func=vm_abs_diff --devirtualize --emit=c
kraftwerk-wasm vm.wasm --func=vm_table --devirtualize --emit=c
```

```c
uint32_t vm_abs_diff(uint32_t a0, uint32_t a1) {
    return a0 < a1 ? a1 - a0 : a0 - a1;
}

uint32_t vm_table(uint32_t a0, uint32_t a1) {
    return (a1 ^ 3) * (a0 + 7);
}
```

### More from the command line

```sh
kraftwerk-lift app --list-functions                      # function starts
kraftwerk-lift app --func=0x401130 -O                    # the mach dialect, cleaned up
kraftwerk-lift app --func=main --resolve --abi=sysv --emit=llvm
kraftwerk-lift app --func=main --resolve --mba --abi=win64 --emit=llvm
kraftwerk-lift --hex "48 8d 04 37 c3" --abi=sysv         # raw bytes
kraftwerk-lift app --survey --resolve                    # what does not lift yet
kraftwerk-dex --emit=smali|jir|jni|llvm app.apk          # other DEX views
kraftwerk-js --deobfuscate --emit=jsir-ssa|vmir|libraries app.js
kraftwerk-js --deobfuscate --extract-wasm=out/ bundle.js # unpack embedded .wasm
kraftwerk-wasm --deobfuscate --run-start --emit=wat|ir|vmir|c|strings|libraries app.wasm
```

Does a binary contain the fix for a CVE?

```sh
kraftwerk-server libfoo.so --tool=cve_match --tool-args='{"id":"CVE-2024-12345"}'
```

`kraftwerk-server BINARY --tool=NAME --tool-args=JSON` runs any of the
agent's tools once and prints the result (`lift`, `disassemble`,
`xrefs_to`, `search_strings`, `function_signature`, …), which is handy in
scripts.

## Kraftwerk Studio

`kraftwerk-server BINARY` starts a local server on `127.0.0.1:8765` and
serves the UI; nothing leaves your machine.

- Functions, strings, imports and exports; linear disassembly, graph and hex
  views with rename (`n`, also variables and parameters in the pseudo C),
  comment (`;`), xrefs (`x`) and back/forward.
- Output tabs for pseudo C, `mach`, LLVM IR, optimized LLVM IR, recompiled
  assembly and diagnostics, synced to the listing.
- Lift options in the toolbar: ABI, resolve, MBA, devirtualize.
- Background lifts (Jobs), a project database next to the binary
  (`BINARY.kraftwerk.db`) with names, comments and stored lifts.
- APKs and DEX files with Java, smali, `jir` and JNI C views and a
  deobfuscate switch.
- JavaScript and HTML files (`.js`, `.mjs`, `.cjs`, `.html`) with formatted
  and deobfuscated views, `js` IR, functions and decoded strings panes,
  scope-checked renaming (`n`), comments (`;`), sandboxed expression
  evaluation and bundle/library fingerprinting.
- WebAssembly modules (`.wasm`) with functions, WAT disassembly, pseudo C /
  `wasm` IR / LLVM IR views, deobfuscation, MBA, `start`/constructor
  emulation, VM devirtualization, strings and toolchain/crypto fingerprints.
- An agent pane that talks to a local OpenAI-compatible endpoint (for
  example `llama-server` on `127.0.0.1:8080`) and uses the lifter's tools
  itself: it lifts, disassembles, searches and renames (functions, and the
  parameters and variables in the pseudo C) instead of guessing.

## Building from source

The build scripts do everything: the Studio frontend, LLVM/MLIR 23.1.6
(built once into `deps/`), [SiMBA++](https://github.com/pgarba/SiMBA-) and the tools.

**Linux / macOS**

```sh
# Ubuntu: apt install cmake ninja-build git clang lld nodejs npm \
#                     zlib1g-dev libsqlite3-dev libz3-dev pkg-config
# macOS (Xcode Command Line Tools + Homebrew): brew install cmake ninja node
scripts/build.sh                 # binaries in build-release/bin
scripts/build.sh --package       # kraftwerk-VERSION-{linux-x64,macos-arm64}.tar.gz
```

**Windows** (Visual Studio 2022 with the C++ workload and "C++ Clang
tools", Git, Node.js; dependencies come from vcpkg)

```powershell
scripts\build.ps1                # binaries in build-release\bin
scripts\build.ps1 -Package       # and kraftwerk-VERSION-windows-x64.zip
```

Options: `--llvm DIR` / `-Llvm DIR` reuses an existing LLVM/MLIR install,
`--no-simba` builds without MBA simplification, and `--unicorn` /
`-Unicorn` adds the emulation features (Studio's emulate tool, PE loader
emulation, `--emulate-loader`). Release builds leave Unicorn out because
it is GPL-2.0-only.

**Development build and tests** (Linux, with Unicorn):

```sh
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DMLIR_DIR=deps/llvm-install/lib/cmake/mlir \
  -DKRAFTWERK_SIMBA_DIR=deps/simba
ninja -C build && ninja -C build check-kraftwerk

# Check a lift against Unicorn on random inputs
build/bin/kraftwerk-difftest app --abi=sysv --resolve --func=foo:ptr,small
```

## How it works

```
  binary / APK / JS · HTML / Wasm
       │  decode / parse (Zydis, LLVM MC, own DEX / ES2024 / Wasm readers)
       ▼
  mach / dex / js / wasm   SSA values, lazy flags, explicit memory / environments
       │  resolve indirect jumps (iterate lift + simplify), stack promotion,
       │  calling conventions, string decoding, unflattening, MBA (SiMBA++),
       │  devirtualization (vm)
       ▼
  arith / cf / jir / js    plain MLIR, simplified by the standard passes
       │
       ▼
  LLVM IR / JS  ──►  pseudo C · Java · deobfuscated JS · recompiled assembly
```

Each step stays exact: what cannot be proven is left explicit (an
unresolved `mach.jump_indirect`, an MBA that is not replaced, a function
that is not devirtualized, with the reason) instead of being guessed.

## Documentation

- [reversing.software](https://reversing.software/): the blog series on
  Kraftwerk (MLIR for lifting, the `mach` dialect, differential testing,
  deobfuscation, VM devirtualization, Studio)
- [`docs/design.md`](docs/design.md): the design
- [`docs/vm-dialect.md`](docs/vm-dialect.md): VM devirtualization
- [`docs/dex-design.md`](docs/dex-design.md): the Android DEX front end
- [`docs/js-design.md`](docs/js-design.md): the JavaScript front end and deobfuscator
- [`docs/wasm-design.md`](docs/wasm-design.md): the WebAssembly front end and deobfuscator
- [`docs/webui.md`](docs/webui.md): Kraftwerk Studio
- [`docs/security.md`](docs/security.md): security review (hostile
  binaries, the local server, the agent)
- [`docs/HANDOVER.md`](docs/HANDOVER.md): current state and next steps

---

<sub>Kraftwerk™ © 2026 Peter Garba. MBA simplification uses
[SiMBA++](https://github.com/pgarba/SiMBA-). The optional emulation
features use [Unicorn](https://www.unicorn-engine.org/) (GPL-2.0).</sub>
