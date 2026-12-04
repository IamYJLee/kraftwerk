First pre-release of Kraftwerk™ — an MLIR-based lifter and deobfuscator for obfuscated code.

**Lifting**: x86-64, i386, AArch64 and ARMv7 machine code (ELF, PE, Mach-O) to the `mach` dialect, LLVM IR, pseudo C and recompiled assembly, differentially tested against Unicorn and real hardware; Android DEX/APK to typed Java SSA (`jir`) and Java; JavaScript and inline HTML `<script>` blocks to the `js` dialect and deobfuscated JavaScript.

**Deobfuscation**: exact resolution of jump tables and computed jumps, opaque predicates, MBA simplification (SiMBA++), DEX string decryption and control-flow un-flattening, JavaScript deobfuscation (string arrays/base64/RC4, proxy objects, control-flow unflattening, `eval`/`Function`/JSFuck unpacking, anti-debug guards, int32 MBA and Z3 opaque predicates), native and JavaScript VM devirtualization (`vm` dialect), and CVE fix matching with Z3.

**Kraftwerk Studio**: a local web UI (`kraftwerk-server BINARY`, then http://127.0.0.1:8765) with disassembly, graph, hex, xrefs, synced output views, DEX/APK and JavaScript sessions, background lifts, a project database and a local LLM agent.

Packages: `linux-x64` (glibc 2.35+, Ubuntu 22.04 or later), `windows-x64` (Windows 10+), and `macos-arm64` (Apple Silicon, macOS 14+). See README.txt inside. Checksums in SHA256SUMS.txt.

Release builds leave out the CPU emulator (Unicorn, GPL-2.0-only): the emulate tool and PE loader emulation are not available; build from source with `--unicorn` for them.

Build it yourself: `scripts/build.sh --package` (Linux / macOS) or `scripts\build.ps1 -Package` (Windows).

This is a pre-release: expect rough edges.
