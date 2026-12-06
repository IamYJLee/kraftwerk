Kraftwerk(TM) (c) 2026 Peter Garba
MLIR-based lifter and deobfuscator for x86-64, i386, AArch64, ARMv7, Android DEX,
JavaScript and WebAssembly, with deobfuscation (jump-table resolution, MBA
simplification with SiMBA++, VM devirtualization) and Kraftwerk Studio, a local
web UI.

Contents
  bin/kraftwerk-server   Kraftwerk Studio: kraftwerk-server BINARY, then open
                         http://127.0.0.1:8765 (the UI is in share/kraftwerk/web)
  bin/kraftwerk-lift     command-line lifter (--help)
  bin/kraftwerk-dex      Android DEX/APK lifter and deobfuscator (--help)
  bin/kraftwerk-js       JavaScript / HTML lifter and deobfuscator (--help)
  bin/kraftwerk-wasm     WebAssembly lifter and deobfuscator (--help)

Quick start
  kraftwerk-server path/to/binary
  kraftwerk-lift path/to/binary --func=main --resolve --abi=sysv --emit=llvm
  kraftwerk-dex --emit=java --deobfuscate app.apk
  kraftwerk-js --deobfuscate obfuscated.js
  kraftwerk-wasm --deobfuscate --emit=c module.wasm

Studio's agent pane talks to a local OpenAI-compatible LLM endpoint
(default http://127.0.0.1:8080/v1, e.g. llama-server); everything else runs
offline. The server listens on 127.0.0.1 only unless --host is given.

This build has no CPU emulator: Studio's and the agent's emulate tool and PE
loader emulation (--emulate-loader) report that they are not available.
They need Unicorn (GPL-2.0-only); build from source with
scripts/build.sh --unicorn (or scripts\build.ps1 -Unicorn) to get them.

Linux builds need glibc 2.35 or newer (Ubuntu 22.04 and later); bundled
libraries are in lib/. Windows builds need Windows 10 or later (x64).
macOS builds need Apple Silicon (arm64) on macOS 14 or later.
