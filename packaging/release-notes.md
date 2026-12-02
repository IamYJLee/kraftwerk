First pre-release of Kraftwerk™ — an MLIR-based binary lifter for obfuscated code.

**Lifting**: x86-64, i386, AArch64 and ARMv7 machine code to the `mach` dialect, LLVM IR, pseudo C and recompiled assembly, differentially tested against Unicorn and real hardware; Android DEX/APK to typed Java SSA (`jir`) and Java.

**Deobfuscation**: exact resolution of jump tables and computed jumps, opaque predicates, MBA simplification (SiMBA++), DEX string decryption and control-flow un-flattening, and a first cut of VM devirtualization (`vm` dialect).

**Kraftwerk Studio**: a local web UI (`kraftwerk-server BINARY`, then http://127.0.0.1:8765) with listing, graph, hex, xrefs, synced output views, background lifts, a project database and a local LLM agent.

Packages: `linux-x64` (glibc 2.35+, Ubuntu 22.04 or later) and `windows-x64` (Windows 10+). See README.txt inside. Checksums in SHA256SUMS.txt.

Release builds leave out the CPU emulator (Unicorn, GPL-2.0-only): the emulate tool and PE loader emulation are not available; build from source with `--unicorn` for them.

Build it yourself: `scripts/build.sh --package` (Linux) or `scripts\build.ps1 -Package` (Windows).

This is a pre-release: expect rough edges.
