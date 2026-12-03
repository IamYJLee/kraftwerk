# Kraftwerk handover (2026-12-03, session 11)

Start here in a new session, then read `docs/design.md`.

## Status in one paragraph

Kraftwerk (formerly Heber) is an MLIR-based x86-64 lifter for obfuscated code. Milestone 1 is done: compiled x86-64 functions (487 mnemonics with their own semantics, incl. SSE up to 4.2, AVX/AVX2, FMA, F16C, BMI1/2 and scalar/packed FP, plus 194 VEX mnemonics lifted through their legacy SSE semantics) lift to the `mach` dialect, export to LLVM IR and match Unicorn or, for VEX code, the host CPU on random state; 99.99% of the functions in the locally built LLVM tools and 99.95% in unprotected Windows binaries lift without gaps, and all four protected samples lift without gaps. Cleanup passes make the output readable: stack promotion, calling-convention pruning (`--abi=sysv|win64`), read-only image constants and lane vectorization (`clz32` matches Saturn exactly after LLVM -O2; `guarded` is 228 instructions against Saturn's 282). Milestone 2 is well under way: `--resolve` iterates lift and simplify to resolve jump tables (bounded, unbounded, two-level), constant computed jumps, merges of constant targets and constant conditional branches, always exactly (unresolved edges stay `mach.jump_indirect`). Milestone 3 has started: SiMBA (the user's own project) is linked as a library; `--mba` simplifies linear MBAs exactly and nonlinear ones at 64 bits through a 16-bit candidate plus an exact proof. For PE files, `--emulate-loader` runs the loader stub in Unicorn with a minimal Windows environment and lifts from the state it hands over; the difftest runs Windows functions in that environment, with callees bridged to Unicorn. Since then: front ends for AArch64, i386, ARMv7 and Android DEX (sessions 7-9), Kraftwerk Studio, a first cut of VM devirtualization as a `vm` dialect (session 10, docs/vm-dialect.md), and in session 11 Mach-O, a security review, CVE matching against a binary (guards proven with Z3, struct layouts from DWARF, source or the code itself) and names for parameters and variables in the pseudo C. 86 lit tests pass in `build-arm` (85 and 1 unsupported in `build`) (SiMBA tests need `-DKRAFTWERK_SIMBA_DIR`, one needs a host with AVX2 and FMA, the DEX tests need the Android SDK tools).

## Starting a new session

1. The checkout is at `/home/adam/github/kraftwerk` (moved from `heber` in session 4). A fresh build:
   ```
   cd /home/adam/github/kraftwerk
   cmake -G Ninja -S . -B build -DMLIR_DIR=/home/adam/llvm/23.1.6/install/lib/cmake/mlir \
     -DLLVM_EXTERNAL_LIT=/home/adam/llvm/23.1.6/build/bin/llvm-lit \
     -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DLLVM_USE_LINKER=lld \
     -DCMAKE_BUILD_TYPE=Release \
     -DKRAFTWERK_SIMBA_DIR=/home/adam/github/simba-core -DZ3_DIR=/usr/lib/cmake/z3
   ninja -C build && ninja -C build check-kraftwerk
   ```
   Without `-DKRAFTWERK_SIMBA_DIR` everything builds; `--mba` and the 2 SiMBA tests are then unavailable/unsupported.
2. The Kraftwerk repo is at https://github.com/pgarba/kraftwerk (private for now, `main`). SiMBA: `core-library` is pushed to the repo's `main` directly (no pull requests).

## Where things are

| What | Where |
| --- | --- |
| Kraftwerk repo | `/home/adam/github/kraftwerk`; remote `origin` = github.com/pgarba/kraftwerk (private). everything is on `main` (the `android-dex` branch is merged and gone). Check `git log` for later commits |
| Design (condensed) | `docs/design.md` in this repo |
| Design (full doc with architecture diagram) | https://claude.ai/artifact/HaHNcdfXtfwWDU4ZGqcJif (private Claude Doc; still says Heber) |
| SiMBA core library | worktree `/home/adam/github/simba-core`, branch `core-library` (commits 31ac437 SiMBACore + tree API, 18ab60c algebraic prover + import, 33f7768 Silence/ScopedSimplifierChoice, fc0528e thread safety), pushed to `github.com/pgarba/SiMBA-`; no pull request opened |
| SiMBA main checkout (colleague's uncommitted work inside) | `/home/adam/saturn_21_1/saturn/build_SiMBA++/Simba-`, branch `main` |
| Predecessor: Saturn (remill + LLVM 21 + SiMBA) | `/home/adam/saturn_21_1/saturn`, branch `fix-cfg-recovery-pointer-memory` |
| Saturn's LLVM build | `/home/adam/saturn_21_1/saturn/build_llvm` (21.1.8, **built without MLIR**) |
| Kraftwerk's LLVM+MLIR 23.1.6 | `/home/adam/llvm/23.1.6/{src,build,install}` (see Toolchain) |
| Blog (the user's) | `/home/adam/github/website_reversing_software_blog`; the 9-part Kraftwerk series is in `js/posts.js`, screenshots in `images/`, `node tools/build.mjs` regenerates `feed.xml` and the `p/<slug>/` share pages. NDA rules apply there too (protected binaries appear only with names hidden) |
| Test corpora | LLVM tools in `/home/adam/llvm/23.1.6/install/bin` (ELF, symbols); Windows binaries under `/home/adam/Games` (e.g. `ea-app/drive_c/Program Files/Electronic Arts/EA Desktop/EA Desktop/Qt5Core.dll`); the four protected samples (NDA) in Saturn's `tests/` folder (see "PE corpus") |

## Rules carried over

- Branding: every tool, the Studio UI and generated output carry "Kraftwerk™ © 2026 Peter Garba" (`include/kraftwerk/Support/Copyright.h`, `web/src/components/Logo.tsx`); the logo is `docs/images/logo.svg` (= `web/public/logo.svg`).

- **NDA:** the VM samples are under NDA. Never put the protector's name or sample names in commits, code, docs or test names in any public repo, Kraftwerk included. Use neutral names such as `sample-low`/`sample-high`. Private samples go in `corpus-private/`, which is gitignored.
- Commit only when the user asks. End messages with the attribution lines the session provides.
- The protected program prints its own name in a usage line; never write that name anywhere either.
- Deobfuscating the protected samples' obfuscated function (the context-sensitive cloning item from session 3) was stopped and not resumed; talk to the user before picking that line of work up again.
- The shell is zsh: use `${=VAR}` to word-split.
- Kill processes by PID or by port (`ss -ltnpH "sport = :PORT"`), never with `pkill -f PATTERN` (it matches your own shell) or by program name (the user's own browser runs on this machine).
- Downloads from the internet (CDN files, browser bundles) are blocked by the auto-mode classifier; do not retry them, ask the user.
- Studio screenshots: headless Firefox (`firefox --headless --no-remote --profile DIR --window-size=1600,900 --screenshot OUT URL`), a fresh profile dir per shot, deep links (`?fn=&view=&graph=1&show=&abi=&resolve=&mba=&devirt=`; DEX: `?sym=&dexview=&deobf=`) and `&hold=MS` (the page loads `/api/hold`, which keeps the load event open while the lift runs). For protected binaries, copy the file under a neutral name and rename its functions via `/api/annotate` first.
- SiMBA line endings are mixed: the top-level legacy sources (LLVMParser.cpp, README.md, ...) are CRLF, newer files (MBA/, SimplifierRouter.cpp, CMakeLists.txt) LF. Keep each file's convention (edit byte-wise).
- Saturn and SiMBA working trees hold a colleague's uncommitted work. Never commit or revert it; stage only your own hunks.

## Saturn state at handover (for comparison baselines)

- Latest Saturn commits:
  - 8ac9360: lane-shuffle and `(X&N)+~(X|N)` folds.
  - 30de95d: MBA chain folds; opt-in state forwarding via `SATURN_STATE_FWD=1`.
  - 2215690: dead remill state-store elimination.
- Latest SiMBA commit: 3796ce5, a reduced Z3 budget for shapes that came back unknown (`SIMBA_NO_UNKNOWN_DISCOUNT=1` disables it).
- Forwarding stays opt-in. It fixes precision, but on the main VM target (0x140836640) it makes each next-PC SiMBA call ~10x costlier: >900 s, against ~340 s without.
- Known issues the new folds expose:
  - 0x14035E770 now resolves its handler dispatch and times out following the VM.
  - 0x1417B06E0 lifts to `unreachable`: `mustprogress` deletes the exitless VM loop after an opaque predicate is proven.
- Baselines:
  - 50 core stubs: 234 s without forwarding.
  - 48 extra stubs: 4,446 s total.
  - Saturn test suite: 17/24. The known failures are aes, args, binsec0, buffer, gotos, vm, vm_linux.
- Stub harness: `run_stubs.py` in the old session's scratchpad (`/tmp/claude-1000/...`). It may be gone after a reboot; if so, rebuild it from the Saturn notes.

These numbers are the bar Kraftwerk's milestones 2–4 have to beat (see docs/design.md, Milestones).

## Toolchain (settled 2026-11-27)

- **Pinned: LLVM/MLIR 23.1.6**, the newest release on that date. Neither Arch nor CachyOS packages `mlir`, and the release tarballs have no assertions, so it is built from source:
  - Source: `/home/adam/llvm/23.1.6/src`. Build: `.../build`. Install prefix: `.../install`.
  - Flags: Release, `LLVM_ENABLE_ASSERTIONS=ON`, projects `mlir`, targets `X86;AArch64`, clang + lld, RTTI on, `LLVM_INSTALL_UTILS=ON` (installs FileCheck, not and count).
  - The full configure line is recorded in `build/CMakeCache.txt`.
  - A full build and install took about 15 min on 32 cores.
- Configure Kraftwerk with:
  `cmake -G Ninja -S . -B build -DMLIR_DIR=/home/adam/llvm/23.1.6/install/lib/cmake/mlir -DLLVM_EXTERNAL_LIT=/home/adam/llvm/23.1.6/build/bin/llvm-lit -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DLLVM_USE_LINKER=lld -DCMAKE_BUILD_TYPE=Release`
  Then run `ninja -C build check-kraftwerk`.
- System LLVM is 23.1.5; do not build Kraftwerk against it, since it has no MLIR.
- LLVM 23 lit no longer accepts `ShTest(execute_external=True)`; Kraftwerk uses the internal shell.
- Installed system-wide: **zydis 4.1.1**, capstone 5.0.9, unicorn 2.1.4 (C library and Python bindings), **z3 4.16** (`/usr/lib/cmake/z3`; SiMBACore is built against it).
- `cmake/Dependencies.cmake` uses the system Zydis and falls back to fetching v4.1.1 pinned by commit. Unicorn comes from pkg-config.
- Not available: bitwuzla (no Arch package).
- Saturn's own SiMBA build links the Z3 in `saturn/deps/tob_libraries/z3`; Kraftwerk's SiMBACore (ExternalProject, built against LLVM 23) uses the system Z3.

## What exists

### `mach` dialect (`include/kraftwerk/Dialect/Mach/MachOps.td`)

- Type `!mach.mem` (memory state token). Ops: `slice`, `insert`, `undef`, `flag`, `load`, `store` (all Pure, ordered only by the token), `call`, `opaque` (environment query, not pure), `concat` (bit fields, first in the low bits; the front end builds lane-wise results with it), `bitcast` (integer <-> vector of lanes, lane 0 low), and the terminators `jump_indirect` and `trap`.
- Plain computation uses `arith`, direct branches `cf`, functions `func`.
- Lazy flags, one SSA i1 per flag: `%zf = mach.flag zf, sub(%a, %b)`.
  - Operations: add, sub, adc, sbb, logic, inc, dec, neg, shl, shr, sar, rol, ror, umul, smul.
  - Flags an operation leaves undefined are verifier errors; the front end emits `mach.undef` instead.
  - `lib/Dialect/Mach/FlagSemantics.cpp` defines each flag twice: APInt evaluation (folder) and arith emission (export).
  - **`kraftwerk-flagcheck` checks both against Unicorn**: about 177k checks over every op, flag and width, including shift counts beyond the width. 0 failures. This found and fixed the 8/16-bit shift CF for counts beyond the width.
- Folders: slice/insert simplification, flags of constants, CF/OF of logic = 0.
- Canonicalization turns flag conditions into comparisons. Each rewrite is an identity of the checked flag definitions:
  - zf/cf of sub → `cmpi eq/ult`; zf of dec/inc → `a == 1` / `a == -1`; zf/sf of logic → `== 0` / `< 0`.
  - sf^of of sub → `slt`; `ult|eq` → `ule`, `slt|eq` → `sle`.
  - So `cmp; jl` becomes `cmpi slt`.

### Export (`lib/Conversion/MachToLLVM`)

- `-mach-vectorize` (`lib/Conversion/MachToLLVM/MachVectorize.cpp`): a `mach.concat` whose parts compute the same expression per lane becomes that expression on vectors (SLP over the lane trees). Leaves: lane-aligned slices of up to two values (a `mach.bitcast` view or a `vector.shuffle`), constants (dense vector), one shared value (`vector.broadcast`), `mach.undef`. Supported ops: arith and elementwise math. Runs in `kraftwerk-lift -O`/`--abi` (`--no-vectorize` keeps lanes scalar) and always in `kraftwerk-difftest` (forms and functions), so every SSE form is checked through it; a planted wrong shuffle mask failed 386 of 2150 encodings.
- `-mach-expand`: slice, insert, concat and flag become arith.
- `-convert-mach-to-llvm`:
  - `!mach.mem` becomes an unused i1; load/store become `inttoptr` + align-1 `llvm.load`/`llvm.store` in block order.
  - **The token-order check runs first.** It rejects IR where a use of a memory state can execute after a store replaced it (a load, a second store, or a call, branch or return passing it on), because export puts all states into one memory in block order. "Can execute after" is path-aware: the store comes first in the same block, or the use is reachable from the store's block without passing the block that defines the state. Uses in branches that exclude each other are fine (stack promotion and block-argument cleanup produce them).
  - undef → `freeze poison`; `trap` → `llvm.intr.trap`; `mach.bitcast` → `llvm.bitcast`; vector and ub ops through MLIR's VectorToLLVM/UBToLLVM patterns.
  - Calls go to `__kraftwerk_call.<results>.from.<args>`; `jump_indirect` goes to `__kraftwerk_jump_indirect(target, ...)`; `mach.opaque "k"` goes to `__kraftwerk_k(args)` (cpuid: `i128 (i32 leaf, i32 subleaf)`, eax in the low bits; xgetbv: `i64 (i32)`; rdtsc: `i64 ()`, edx:eax).
  - Never adds `mustprogress`.

### x86-64 front end

- **Semantics spec**:
  - `include/kraftwerk/Target/X86/SemanticsBase.td` holds the spec language, `lib/Target/X86/X86Semantics.td` the semantics.
  - 347 mnemonics:
  - Integer: ALU, shifts/rotates (incl. rcl/rcr), shld/shrd, mul/imul/div/idiv, bt*, bsf/bsr/tzcnt/lzcnt/popcnt, xadd/cmpxchg (`lock` ignored: single-threaded semantics), cmov/set/jcc, push/pop/leave/call/ret, movzx/movsx/lea/xchg/bswap, cbw..cqo, clc/stc/cmc/cld, rd/wr fs/gs base.
  - System: cpuid/xgetbv/rdtsc (`mach.opaque`), `int 0x29` (__fastfail, a trap; other vectors are refused), fences (no-ops), ldmxcsr (dropped, see MXCSR below), stmxcsr (stores 0x1F80), non-temporal stores (plain stores).
  - String instructions movs/stos/lods/cmps/scas, plain and rep/repe/repne (the lifter builds the rcx loop).
  - SSE/SSE2/SSSE3/SSE4.1 integer: moves, logic, add/sub (incl. saturating), compares, min/max, multiplies, pmaddwd, psadbw, pavg, pabs, shifts (incl. pslldq/psrldq), unpack/pack, pshufd/lw/hw/b, shufps/pd, palignr, blends, pinsr/pextr, pmovzx/sx, pmovmskb/movmskps/pd, ptest, partial moves (movss/sd/lps/hps/lhps/hlps).
  - SSE floating point (scalar and packed single/double): add/sub/mul/div/min/max/sqrt, cmpss-style predicates, ucomis/comis, cvtsi2s*, cvt(t)s*2si, cvtss2sd/cvtsd2ss, cvtdq2pd/ps, cvt(t)ps2dq, cvtps2pd/cvtpd2ps, cvt(t)pd2dq, movddup/movsldup/movshdup.
  - Added in session 4: SSE3/SSSE3 horizontal add/sub (haddps/pd, hsubps/pd, phadd/phsub w/d/sw), SSE4.1 round{ss,sd,ps,pd} and the variable blends pblendvb/blendvps/blendvpd (implicit xmm0), SSE4.2 crc32 (CRC-32C bit by bit), bt/bts/btr/btc with a register bit offset into memory (signed, addresses beyond the operand), rdrand/rdseed (`mach.opaque` returning value and CF), BMI1/BMI2 (andn, bextr, blsi, blsmsk, blsr, bzhi, pdep, pext, rorx, sarx, shlx, shrx, mulx), F16C (vcvtph2ps; vcvtps2ph with round-to-nearest only, other immediate modes are refused).
  - **AVX/AVX2/FMA** (session 4, see below): vzeroupper/vzeroall, broadcasts, vinsert/vextract{f,i}128, vperm2{f,i}128, vpermq/pd, vpermd/ps, vpermilps/pd (immediate and variable), vpblendd, vpblendvb/vblendvps/pd, vmaskmovps/pd and vpmaskmovd/q, vpsllv/vpsrlv/vpsrav, vtestps/pd, the 256-bit forms that cross halves (vpmovzx/sx, vcvtdq2pd, vcvtps2pd, vcvtpd2ps, vcvt(t)pd2dq, vshufpd), and all 48 FMA forms (vf{,n}m{add,sub}{132,213,231}{ps,pd,ss,sd}, one `math.fma` each; negation is exact).
- **VEX through legacy semantics** (`liftInstruction` in `SemBuilder.cpp`, used by the lifter instead of `liftSemantics`): a VEX mnemonic `vX` without a semantic of its own runs `X`'s semantic with
  - operands remapped when an operand is encoded in VEX.vvvv (NDS/NDD, decided from Zydis' operand encoding): what the legacy form reads from its destination is the vvvv operand, its other operands shift up by one, and narrow results merge into the vvvv source;
  - bits 128..255 of an XMM destination zeroed (VEX.128), while legacy SSE writes keep them;
  - 256-bit forms (a YMM or 256-bit memory operand) run once per 128-bit half (`setLegacyMode(remap, half)`: YMM operands read the half, 256-bit memory is two 128-bit accesses, XMM-class operands such as a shift count stay whole), except a short list run once on the full width (pmovmskb, movmskps/pd, ptest, blendps/pd: their semantics work at any width) and a list refused for 256 bits (cross-half operations with their own `v` semantics, and scalar-only forms). New 256-bit operations must be checked against that list (`wideMode`).
  - Explicit `v` semantics see YMM operands as 256-bit values; pattern letters `y` (YMM) and `w` (YMM or 256-bit memory). `fcmpMask` uses the 32 AVX predicates for VEX (imm & 31), legacy uses imm & 7.
  - `kraftwerk-lift --list-semantics` prints the fallback mnemonics after the own ones, marked `(legacy X)`.
- **`utils/kraftwerk-tblgen -gen-x86-semantics`** compiles the spec into C++ calls on `SemBuilder`. The grammar is in the file header. Besides `bind`/`set` it has `setif` (conditional register write that keeps the full old value, for cmpxchg/bsf) and `lanes` (a per-lane lambda with one to three inputs: `(lanes 16, $x, $y, (op 0), (op 1), (add $x, $y))`; lane results may change width, so packs and interleaves are lane maps too). Selector immediates may be computed in a semantic (`(lshr $imm, 2)`): `shuffle`/`blend`/`insertlane` evaluate constant arith trees (`evalConst`).
- **`SemBuilder`** (`include/kraftwerk/Target/X86/SemBuilder.h`) handles x86 operand rules:
  - 32-bit writes zero-extend; 8/16-bit writes and AH..BH become `mach.insert`.
  - Memory operands are base+index*scale+disp; RIP-relative is folded to a constant.
  - Shifts are safe for counts >= width, also for counts wider than the operand (psllq with an xmm count); division by zero uses a divisor of 1 (hardware raises #DE; LLVM would be UB).
  - Reads see instruction-start state. Writes commit at `finish()`. `call` emits `mach.call` after the push.
  - An XMM register operand always reads all 128 bits: Zydis' operand sizes do not say which part an instruction reads (`movhlps` reports 64 for the high half). Specs slice explicitly; writes narrower than 128 go to the low bits.
  - fs/gs-relative addresses add the segment base from the machine state.
  - Floating point goes through `arith` float ops on bitcast bit patterns (default MXCSR: round to nearest, no DAZ/FTZ, status bits not modelled). minss/maxss select on the original bits (x86 returns the second operand on NaN and ±0). cvtt*2si returns the integer indefinite value out of range, guarded so `fptosi` never sees an out-of-range input. Bit counts use the `math` dialect (lowered with MathToLLVM).
- **Machine state** (`MachineState.h`), as function args and block args: 16 GPRs (i64), 6 flags (i1), 16 XMM (i128), fs base and gs base (i64), the upper halves of the 16 YMM registers (i128, `ymmh`), mem: 57 values (`kXmmIdx0`, `kSegIdx0`, `kYmmhIdx0`, `kMemIdx` name the positions). The C struct layout for test wrappers is `StateLayout` (672 bytes). Memory moved from argument 40 to 56 in session 4; lit tests that name `%argN` were updated.
- **Lifter** (`lib/Target/X86/Lifter.cpp`):
  - Recursive descent over direct branches, then one block per leader, with the full state as block arguments; canonicalization removes the redundant ones.
  - Indirect jumps become `mach.jump_indirect`.
  - Noreturn analysis: a direct callee with no reachable `ret` (following branches and returning calls; indirect jumps count as returning) is noreturn, and a call to it ends the block with `mach.trap`. Without it, `call __stack_chk_fail` fell through into the next function.
  - rep string instructions get their own block (header tests rcx, body runs one iteration). DF is assumed clear; `std` has no semantics, so it cannot be lifted silently wrong. String instructions with 32-bit addresses or fs/gs overrides are errors.
  - Unsupported or undecodable code is a located error (`loc("0x...")`).
  - `LiftOptions::onUnsupported` turns those errors into callbacks (coverage surveys).
  - Optional `<name>.state(ptr)` wrapper for JIT tests.
- **Stack promotion** (`lib/Target/X86/PromoteStack.cpp`, pass `x86-promote-stack{convention=none|sysv|win64 stack-arg-bytes=64}`; `addPromoteStackPipeline` runs it twice with canonicalize/CSE):
  - Stack-pointer analysis classifies every i64 as entry rsp + constant, unrelated, or derived from rsp in an untracked way, meeting over block arguments (frame pointers, rsp after push/pop).
  - Accesses at known offsets form slots. A slot is promoted when it lies below the entry rsp, does not partially overlap another slot, and lies below every escaped address (an address rsp+c stored to memory or passed in an argument register makes the slots from c up stay in memory). An untracked rsp-derived address (`and rsp, -16`, alloca) makes the pass skip the function.
  - Promoted slots become SSA values carried in block arguments. A store stays only if code outside the function body can read it before it is overwritten: a callee (its return address and stack argument area), a return (slots above the returned rsp), an indirect jump (all slots without a convention; with one, the live stack, plus the SysV red zone unless the jump is a tail call through a fixed address).
  - A load of other memory that repeats an earlier load across stores to promoted slots reuses it (memory states are compared up to such stores, also through block arguments). Together with the removal of trivial block arguments (a register a loop passes along unchanged, which the canonicalizer keeps), this proves stack-protector checks: in `test/Inputs/more.c` every `__stack_chk_fail` call disappears except where an unknown store (atomics on `*p`) could hit the canary.
  - Without a convention, functions with calls are left alone. With one: a call returns with rsp + 8, slots below the call's rsp become `mach.undef` after it, the return address slot and the Win64 home space are reloaded, and other stack-argument slots are assumed unchanged (compiled callers never read their outgoing arguments back).
- **State pruning** (`lib/Target/X86/PruneState.cpp`, pass `x86-prune-state{convention=sysv|win64}`; `addAbiPipeline` = prune + the stack-promotion pipeline):
  - At `return`, only return registers (SysV rax, rdx, xmm0, xmm1 and the upper half of ymm0 for `__m256`; Win64 rax, xmm0), callee-saved registers (Win64 incl. rsi, rdi, xmm6-15; upper ymm halves are volatile in both conventions), rsp, fs/gs bases and memory stay; the rest becomes `mach.undef`.
  - At calls, operands other than argument registers (SysV also rax and the upper halves of ymm0-7) and callee-saved registers become `mach.undef`, and the callee-saved results are replaced by the operands. Tail calls through a fixed address get the call-operand treatment.
  - `ConventionInfo` (in `Passes.h`) holds the register sets. `kraftwerk-difftest` keeps its own copy of the conventions on purpose: with a shared table a planted mistake (rax missing from the SysV return registers) went unnoticed.
- **Image constants** (`lib/Target/X86/FoldImageLoads.cpp`, `createFoldImageLoadsPass(image)`): a load from a constant address in a segment that is not writable becomes the bytes there. Runs in `kraftwerk-lift -O`/`--abi`/`--promote-stack`/LLVM export and always in `kraftwerk-difftest`'s function mode.
- **Control-flow resolution** (`lib/Target/X86/Resolve.cpp`, `liftFunctionResolved`; `kraftwerk-lift/kraftwerk-difftest --resolve`):
  - Repeats: lift with what is known, simplify a copy (every canonicalization pattern except `cf`'s, so blocks keep their identity and the lifter's block addresses stay valid; CSE; read-only image loads; stack promotion; with a convention also state pruning), then inspect the reachable code. Stops when nothing new is learnt (FileCheck functions: 1-3 iterations).
  - A jcc whose condition became constant: the next lift decodes only the taken side; the untaken side becomes a stub block (`mach.jump_indirect` to its address), so the lift stays exact even if the proof were wrong. A decision whose stub becomes reachable again (more code was resolved, the condition no longer folds) is revoked.
  - A `mach.jump_indirect` with a constant target gets that target. A jump table (`target = K + ext(load(C + idx*s))` or `load(C + idx*s)`, entries in a read-only segment) gets every executable entry; the index range comes from `llvm::ConstantRange` over arith, refined by the conditions on the single-predecessor edges above the jump and on the edges into block arguments, also when the compare is on the low bits of the index (`cmp ebp, 6` bounding `rbp`) and the upper bits are known zero.
  - Since a case only says "if the target is X, continue at X", any target set is correct; so a table whose index has no bound in sight (checked by the caller, computed goto) is scanned from index 0 while entries point at code within 64 KB of the jump (`ResolveOptions::maxScannedEntries/scanDistance`). Values that are the same constant on every path through merges (an image base kept in a register across loops) count as constants (`uniqueConstant`); a load from a read-only table at a bounded index has the range of the values stored there (two-level MSVC tables); a value inserted into zero (`xor edx, edx; seta dl`) is zero-extended.
  - The lifter emits known targets as `cf.switch` whose default stays `mach.jump_indirect`: incomplete or over-approximated sets are never wrong. In resolution mode untranslatable code becomes exact stand-ins (`LiftOptions::stubUntranslatable`): undecodable bytes trap (#UD), unmapped code or an instruction without semantics becomes a jump to its address.
- **Import names**: `BinaryImage::importAt(slot)` from PE import address tables ("dll!name") and ELF `JUMP_SLOT`/`GLOB_DAT` relocations. Calls and jumps through such a slot carry `kraftwerk.import = "name"`.
- **MBA simplification** (`lib/MBA/SimplifyMBA.cpp`, pass `mba-simplify`; `kraftwerk-lift/kraftwerk-difftest --mba`; built only with `-DKRAFTWERK_SIMBA_DIR=/home/adam/github/simba-core -DZ3_DIR=/usr/lib/cmake/z3`):
  - SiMBA's `SiMBACore` library is built as an ExternalProject against Kraftwerk's LLVM 23 (its flags differ: exceptions, Z3) and imported as `SiMBA::Core`. `KRAFTWERK_HAVE_SIMBA` guards the code; lit feature `simba`.
  - Every scalar integer op of add/sub/mul/and/or/xor and constant shifts is a candidate, in program order, so inner slices are simplified before the slices containing them. Abstraction: arithmetic under a bitwise operator is a leaf, so each slice is a linear MBA over its leaves; `x ^ -1` is bitwise not.
  - A result is used only if exact (`Construction` for linear MBAs; `Sampled` results are re-run with Z3 and must come back `Proven`) and if its rebuild needs fewer non-constant arith ops than the slice. Slices wider than 16 bits that SiMBA cannot simplify (its general route stops at 16 bits) are simplified at 16 bits (`ExprBuilder::import`) and the candidate is used only if `simba::proveEquivalent` proves it at the full width: exact algebra over conjunctions of the variables (instant for identities like `(x&y)*(x|y) + (x&~y)*(~x&y) = x*y`), then Z3 on a direct bit-vector encoding (which times out on 16+-bit nonlinear identities, hence the algebra). Negated terms rebuild as `subi`. `lshr` only with a constant in-range amount; div/rem results are dropped.
  - sample-low: 77 candidates, 2 simplified (both `~x*1234 + 47282 -> 46048 - 1234*x` in the protected section); most candidates are ordinary compiled code that is already minimal.
- **SiMBA side (branch `core-library`, worktree above, commits 31ac437 and 18ab60c, pushed):** a `SiMBACore` static library target (core simplifiers without `LLVMParser`/`InvariantFold`/pass/CLI; links LLVMSupport/Core/IRReader and Z3), `-DSIMBA_CORE_ONLY=ON` to build only that, the tree API `include/simba/Core.h` (`ExprBuilder` incl. `import` to another width, `simplify`, `Result{status, guarantee, expr}`, `proveEquivalent` with exact algebra then Z3 on a direct bit-vector encoding; the simplifiers still exchange strings internally), `tests/core_api_test.cpp` (independent evaluator), a README section. The four `cl::opt`s the router needs moved from `LLVMParser.cpp` to `CoreOptions.cpp` (the only edit to a file the colleague has uncommitted changes in; their hunks do not touch those lines). Checked: full SiMBA build against LLVM 21 (SiMBA++, LSiMBA++, SiMBAPass, mba_cli) and the CLI; 6000 dataset MBAs (`data/e1_*`, `e2_3vars`, `e3_2vars`, `e4_2vars`) all valid; core-only build against LLVM 23. SiMBA's top-level legacy sources are CRLF, the newer ones LF; edits keep each file's convention.
- **Loader emulation** (`lib/Emu/LoaderEmulator.cpp`, `emulateLoader`/`applyLoaderRun`; `kraftwerk-lift --emulate-loader [--stop-at=ADDR] [--emulate-log] [--emulate-anyway]`):
  - Unicorn with the image's sections mapped RWX, a stack, a TEB/PEB through gs (BeingDebugged 0, ImageBaseAddress, no module list). Every import slot and every address `GetProcAddress` returns points at a one-byte `ret` thunk; a code hook implements the API before the `ret`: LoadLibrary*/GetModuleHandle*/GetProcAddress (fake module handles and per-name thunks), VirtualProtect (recorded per page), VirtualAlloc/VirtualFree, IsDebuggerPresent/CheckRemoteDebuggerPresent and trivial queries. Any other API, an unmapped access, the entry returning or the instruction limit stops it.
  - Stop (hand-over): `--stop-at`, or the first block in a section not executed before, after at least one API call. Without a hand-over the state is not used (unless `--emulate-anyway`).
  - Applied to the image: the memory snapshot, every 8-byte slot holding a thunk address as an import (`dll!name`), pages left writable by VirtualProtect marked writable.
  - Test: `test/Inputs/make-loader-pe.py` writes a small PE (stub resolving user32 functions into a read-only table after VirtualProtect, jump into a second section); `Lift/loader.test`.
- **Windows environment** (`lib/Emu/WinEnvironment.cpp`, shared by the loader emulator and the difftest): TEB/PEB through gs, API thunks with a code hook. Beyond the loader APIs it provides a heap (bump allocator), TLS/FLS, critical sections, file search that finds nothing, C runtime start-up (startup info, a configurable command line, empty environment, module file name, console handles, code page 1252 with Latin-1 conversions, GetStringTypeW/LCMapString), console/file output (logged) and a table of constant-result APIs. Loader runs also capture registers and all non-image memory (stack, heap, TEB/PEB) at the stop point (`LoaderRun::registers`, `otherMemory`).
- **Difftest call bridge and Windows mode**:
  - `convert-mach-to-llvm{call-bridge=true}` lowers `mach.call` to `__kraftwerk_call_state(target, buffer)` with the state in 16-byte slots. `--bridge-calls` implements it by running the callee in Unicorn until it returns; the harness now maps host memory into Unicorn (`uc_mem_map_ptr`), so both share memory, and memory is reset between the reference and the lifted run. `cpuid`/`xgetbv` are answered by running the instruction in the same Unicorn.
  - `--emulate-loader` (PE): runs the loader, then tests functions in the WinEnvironment (gs = TEB; callees and APIs bridged; writable image memory compared too; reference-run faults or unknown APIs skip the trial). `--emulate-stop-at=ADDR --emulate-args=...`: run the program to ADDR and start every trial from that state (registers, stack, heap). `--func=0x...` takes addresses. Reaching an unresolved jump ends a trial as *incomplete* (longjmp out of the JIT code), not as a crash; the PASS line reports compared/incomplete counts. `--show-skips=N` prints why trials were skipped.
- **Constant image data is now conservative**: `readOnlyBytes` never serves import slots, and a PE that imports VirtualProtect/VirtualProtectEx/NtProtectVirtualMemory/ZwProtectVirtualMemory has no constant sections at all until a loader run says what changed. (Before, slots in read-only sections were folded to their on-disk bytes.)
- **`BinaryImage`** (`lib/Support`): ELF/PE/Mach-O via `llvm::object`, plus `fromBytes` for raw code. Segment permissions come from `SHF_WRITE`/`SHF_EXECINSTR` (ELF) and `IMAGE_SCN_MEM_*` (PE); `readOnlyBytes` serves constant data. (Before, every ELF data section counted as writable, `.rodata` included.) `functions()` lists ELF function symbols (static and dynamic), and for PE the exports, the non-chained `.pdata` entries and the entry point.
  - PE sections are mapped at their full virtual size, with permissions from `IMAGE_SCN_MEM_EXECUTE/WRITE` (protected binaries put code in sections without `IMAGE_SCN_CNT_CODE`).
  - When `llvm::object` rejects a PE because a data directory points outside the image (one protected game binary claims a 128 MB import table), the loader retries on a copy with those directories cleared.

### Tools

- `kraftwerk-opt`: mlir-opt with Kraftwerk's dialects and passes.
- `kraftwerk-lift BINARY --func=SYM|0xADDR [-O] [--emit=mach|llvm] [--state-wrapper]`, or `--hex="48 01 d8 c3" [--base=0x1000]` for raw bytes. `--abi=sysv|win64` applies a calling convention (state pruning plus stack promotion, implies -O); `--promote-stack=none|sysv|win64 [--stack-arg-bytes=N]` adds stack promotion alone. `--resolve [--resolve-stats]` resolves control flow (with the convention of `--abi`/`--promote-stack`). `--list-semantics` prints the supported mnemonics, `--list-functions` the known function starts. `--survey-promote=CONV` also runs the `--abi` pipeline (or stack promotion alone for `none`) on every gap-free function and reports total ops and memory ops before/after and why stack promotion skipped functions. `--survey --resolve` lifts with resolution and counts tables, constant targets, constant branches and what is left (`--survey-unresolved` prints each unresolved jump with the shape of its target). `--survey` lifts every known function (or each `--func`), follows direct calls to further functions (`--survey-follow`, on by default), and prints the number of lifted instructions per executable segment and the unsupported mnemonics ranked by the number of functions they affect, with examples.
- `kraftwerk-difftest`:
  - **Host reference** (session 4): Unicorn 2.1.4 (QEMU 5) does not execute VEX code (256-bit and FMA forms are #UD, and even `vpaddd xmm` gave a wrong result). `--reference=host` runs the original bytes on this CPU instead: `kraftwerk_host_enter` (inline asm in the difftest) loads GPRs, flags, MXCSR = 0x1F80 and ymm0-15 from a struct and jumps to the code with the state's rsp; the return address slot holds `kReturnAddr` as in the other runs, and a page mapped there jumps to `kraftwerk_host_exit`, which saves the state. SIGSEGV/SIGBUS/SIGILL/SIGFPE/SIGTRAP during the run are caught (sigaltstack + siglongjmp, handlers only installed around the run) and make the trial *skipped*. VEX forms, and forms flagged `hostOnly` (Unicorn gets them wrong), always use it. Not available with the Windows environment or the call bridge. The upper ymm halves are random inputs and compared; Unicorn runs assume legacy code keeps them.
  - `BINARY --func=NAME[:argkinds]` lifts, JIT-compiles (MLIR ExecutionEngine) and compares registers, XMM, segment bases, stack and scratch memory against Unicorn over random states. Arg kinds: `any`, `small`, `ptr`; `nan32`/`nan64` make XMM lanes that are NaN on both sides compare equal (NaN payloads are not modelled). Calls out of the function resolve to an aborting stub. `--promote-stack=CONV` runs stack promotion first and then ignores the stack below the final rsp, which is dead. `--abi=CONV` runs the ABI pipeline and compares only the registers the convention defines at return (arguments go to rcx/rdx/r8/r9 for win64).
  - `--forms` tests about 1000 instruction forms, each followed by `ret`, and also compares the flags the instruction defines. Zydis's undefined-flags mask is used; OF of shifts and rotates is compared exactly when the count is an immediate 1 (Zydis marks it undefined for every count, so count-1 OF of rol/ror was not tested before this round), and excluded otherwise. Unicorn starts with MXCSR = 0x1F80, as a process does.
    - Encoding: Zydis' encoder with random registers, immediates and memory operands. String instructions use raw bytes.
    - VEX forms are derived from the legacy SSE forms (`vexForms`): the `v` mnemonic with an extra vvvv source after the destination, or with the same operands, whichever encodes; then the 256-bit form (x -> y for all operands, all but the last, or all but the first; memory twice as wide or as wide). 634 derived forms plus about 230 hand-written AVX/AVX2/FMA/F16C/BMI forms (`avxForms`). `--forms` now tests about 2000 forms (3 variants: about 6000 encodings).
    - Per-form input setup (`Form::Init`): sparse sources for bit scans; rAX equal to the destination for cmpxchg; small shift counts; float lanes with conversion boundaries, ±0, ±inf and NaN; string pointers with equal runs.
  - Unicorn runs as a Haswell (so tzcnt/lzcnt are not bsf/bsr), with fs/gs bases pointing into the scratch buffer.
  - Image segments, stack and scratch are mapped at the same addresses in the host and in Unicorn, because lifted code touches real addresses.
- `kraftwerk-flagcheck`: the flag differential test.

### Tests (`test/`; 30 lit tests at milestone 1, 78 in session 10)

- Dialect roundtrip, invalid IR, canonicalization (incl. flag conditions, concat/bitcast folds), flag folding, expansion, LLVM export (incl. vectors), token order, `mach-vectorize` (`Conversion/MachToLLVM/vectorize.mlir`).
- Lifting from hex: cmov, sub-registers, loop + indirect jump, error messages, fs/gs, rep loops, noreturn calls, environment queries / `int 0x29` / MXCSR (`Lift/environment.test`).
- `Lift/homespace.test`: Win64 functions that spill their register arguments into their own home space (assembly input); promoted under `--abi=win64`, left in memory under SysV and without a convention; difftest-checked.
- `Lift/abi.test`: callee-saved forwarding across a call; `more.c` under `--abi=sysv` (17 functions; `clz32` has no memory access left); `test/Inputs/msabi.c` (`ms_abi` functions: stack arguments above the home space, callee-saved xmm6-15, a protected buffer) under `--abi=win64`.
- `Lift/promote-stack.test`: push/pop forwarding, dead stores at return, stores kept for an indirect jump, escaped slots, calls without and with a convention.
- `Lift/resolve.test`: `test/Inputs/switch.c` (a jump table in a loop; a computed `jmp rax` that folds to a constant and a stack-based constant branch skipping junk bytes) with `--resolve`, against Unicorn.
- `Lift/imports.test`: GOT-slot calls and tail jumps in a `-fno-plt` shared object are named.
- `MBA/simplify.mlir`, `Lift/mba.test` (REQUIRES simba): nested linear MBAs, `~y` as xor, plain code untouched; inline-assembly MBAs in `test/Inputs/mba.c` reduce to add/sub/xor and match Unicorn.
- `Lift/loader.test`: loader emulation on a generated PE (API log, resolved slots, hand-over, named call, no folding without emulation, explicit stop), and the difftest in the Windows environment (bridged API call) and from a snapshot.
- `Lift/bridge.test`: functions with calls (`test/Inputs/calls.c`) compared through the call bridge.
- `Lift/pe.test`: a PE image built with yaml2obj from `test/Inputs/pe-small.yaml` (code in an executable section without `CNT_CODE`, a chained `.pdata` entry, a function found only through a call).
- `Lift/forms.test`: all forms vs Unicorn (VEX and `hostOnly` forms vs this CPU).
- `Lift/avx.test` (REQUIRES host-avx2, a lit feature from /proc/cpuinfo): `test/Inputs/avx.c` (AVX2/FMA intrinsics and auto-vectorized loops: compares + vpmovmskb, permutes, blends, masked moves, variable shifts, widening, conversions, FMA reductions) against the host, plain and with `--abi=sysv`; IR checks for upper-half zeroing, legacy preservation, a 256-bit add split into halves, vzeroupper.
- `Lift/functions.test`: compiles `test/Inputs/basic.c` (16 functions: loops, cmov, mul/div, 8/16-bit, SSE `paddq`/`pshufd`, memory) and checks each against Unicorn.
- `Lift/functions-more.test`: compiles `test/Inputs/more.c` with `-fstack-protector-all` (17 functions: canary, scalar/packed FP, conversions, bit scans, atomics, vectorized `psadbw` loop, `rep movsb`, `repne scasb`) and checks each, also after stack promotion (SysV); the promoted `clz32` has no `__stack_chk_fail` call left; `--survey` reports no gaps. `Lift/functions.test` also runs promoted.

### Coverage survey (2026-11-27)

The system packages on this machine are built for znver4 (AVX-512 everywhere), so they are not a baseline corpus. The locally built LLVM 23 tools are plain x86-64 with symbols: `kraftwerk-lift --survey ~/llvm/23.1.6/install/bin/{llc,lli,llvm-objdump,FileCheck}`.

| | functions | lifted without gaps |
| --- | --- | --- |
| before this round | 162649 | 86482 (53%) |
| now | 162649 | 162631 (99.99%) |

The remaining gaps: cpuid/xgetbv (9 functions, runtime CPU dispatch; supported since) and AVX/AVX-512 (4 functions, hand-written SIMD).

Session 4 (llc, lli, llvm-objdump, FileCheck): 163518 functions (more are now found through calls), 163509 without gaps; the 9 left are AVX-512 (EVEX: zmm, mask registers, vprord/vpxord) in BLAKE3's hand-written paths.

#### PE corpus (2026-11-28)

- **The four protected samples** in Saturn's tests folder (`sample-low/normal/high/maximum`): 405 functions each, 287 from `.pdata` and 118 found through calls. 404 lift without gaps; the last one is a runtime-library math routine on its AVX/FMA path. The samples are layered: an entry stub touches the image pages and jumps to a second stub, which runs a loader that fixes up an encrypted data section through `VirtualProtect`/`GetProcAddress` before the runtime library starts. The protected code sits in an executable, writable section (about 2.7k lifted instructions in it per sample). More of it is reached only through indirect jumps (milestone 2) or exists only after the loader ran.
- **Unprotected Windows binaries from ~/Games** (Qt5Core, an MSVC application exe, the Epic Online Services SDK, Wine's MinGW-built d3d11, mfc140u, d3d12SDKLayers): 139242 functions, 139016 (99.84%) without gaps before session 4, 139176 (99.95%) after (Qt5Core, the EOS SDK and mfc140u have no gaps left). What is left (66 functions): x87 (56 in the MinGW d3d11, 1 in d3d12SDKLayers), pcmpistri (4, d3d12SDKLayers), AES-NI (4, the MSVC exe), one EVEX instruction (vpmullq).
- **The four protected samples** after session 4: 405 of 405 functions each without gaps (the runtime math routine's AVX/FMA path was the last gap).
- **Two game binaries are encrypted on disk**: their `.pdata` points into ciphertext (the survey sees `iretd`, `in`/`out` and 25k undecodable functions). They need a memory dump before static lifting means anything.

#### Saturn comparison (2026-11-28)

Same functions from `test/Inputs/more.c`, LLVM IR after `opt -O2`, instructions in the function body excluding the state-struct return (`kraftwerk-lift --abi=sysv --emit=llvm`; Saturn: `saturn -i BIN -f ADDR -o out.ll -saturn-unfold-function=__unfold_function_sysv -function-name=NAME -saturn-keep-ram=false`, its test-suite flags):

| function | Kraftwerk | Saturn |
| --- | --- | --- |
| clz32 | 8 | 8 |
| guarded | 228 (433 before `mach-vectorize`) | 282 |
| dot | 93 | 1 (`ret i64 0`: the double result in xmm0 is lost by Saturn's integer-only SysV wrapper) |

Before `mach-vectorize`, Kraftwerk's lane-wise SSE code was scalar slices and LLVM could not vectorize it back (433 instructions); now `guarded` is smaller than Saturn's output. Kraftwerk lifts a function in about 4 ms, Saturn in 85-200 ms.

ABI pipeline over whole binaries (`--survey-promote`): FileCheck (sysv) all ops 399303 → 300629 (−25%), Qt5Core (win64) 2056996 → 1477335 (−28%); no invalid IR.

#### Resolution survey (2026-11-28)

`kraftwerk-lift --survey --resolve --survey-promote=CONV`:

| binary | jump tables | constant branches (revoked) | left: imports / stubs / unresolved |
| --- | --- | --- | --- |
| FileCheck (sysv) | 112 | 119 (21) | 392 / 81 / 116 |
| Qt5Core.dll (win64) | (counted differently since) | 1126 (57) | 321 / 882 / 157 (was 196; MSVC-style tables 38 -> 8) |
| sample-low (win64) | 2 | 50 (30) | 0 / 15 / 28 |

Most constant branches in compiled code are stack-protector checks (they fold once the canary slot is promoted); a decision is revoked when newly resolved code (often a jump table's cases with calls) makes the check stop folding. The unresolved rest in Qt5Core is mostly calls through loaded pointers (vtables, function pointers) and 38 MSVC-style tables whose index travels through non-trivial block arguments. In sample-low the unresolved jumps go through pointer slots that the sample's own loader stub fills with `GetProcAddress` results at run time (not an import table), plus a few AVX stubs in a runtime-library routine.

#### Protected samples after loader emulation (2026-11-28)

- The samples' entry stub saves all registers, calls a loader that VirtualProtects a section writable, loads kernel32 by name and fills 67 pointer slots with GetProcAddress results, then jumps to the C runtime entry. The emulator stops there in all four samples (70 API calls, 67 resolved slots).
- sample-low with `--emulate-loader --resolve --survey-promote=win64`: unresolved indirect jumps 28 -> 2 (26 are now named imports; left: a call through a pointer a call returned, and a function jumping to its argument). Its protected section holds ordinary compiled code (73 functions; the biggest is the runtime's log10).
- sample-maximum has one large protected function (0x14001b9f0, 4.7 KB): junk arithmetic, values moved through the stack, `pushfq`/`popfq`, and chains of computed jumps (`lea rcx, [rip+X]; ...; jmp rcx`). With resolution it reaches a fixpoint after 40 iterations (5.8 s): 164 computed jumps and 162 constant branches resolved, 13k lines of `mach`, 3 unresolved jumps left after simplification; the rest of its gaps are AVX in the runtime math routine it reaches. This is the first real target for the MBA and devirtualization work.
- The protected program needs a command-line argument (it prints a usage line and exits otherwise); with `--emulate-args` the emulated run reaches 0x14001b9f0 after 241 API calls. The difftest from that snapshot reports the lift *incomplete*, not wrong: execution reaches an unresolved jump. Diagnosis: the function uses shared code chunks entered from several places at different stack depths, with the continuation address in a register or on the stack. Context-insensitive analysis sees merges of different stack offsets (stack promotion gives up: 54 untracked-address accesses) and merges of continuations, so the computed jumps out of the chunks stay unresolved. Resolution through merges of constant targets (block arguments, selects) was added but does not apply until those values are not memory loads.
- Fixed on the way: `pushfq`/`popfq` (status flags, bit 1 and IF; difftest with raw forms pushing chosen flag images); resolution decisions that were revoked are never taken again (they cycled: 256 iterations without a fixpoint before); the iteration cap is 256 (`--resolve-iterations`), since computed-jump chains reveal one hop per iteration.

#### Stack promotion survey (2026-11-28)

`kraftwerk-lift --survey --survey-promote=CONV` over gap-free functions; no invalid IR anywhere. Most memory ops are real (heap, objects, globals), so the overall reduction is modest; the point is the frame traffic around the computation.

| binary | convention | functions promoted | memory ops |
| --- | --- | --- | --- |
| llc | sysv | about half changed (44819 of 88876) | 5661041 → 5334506 (−5.8%) |
| Qt5Core.dll | win64 | 9095 of 11847 | 379240 → 336872 (−11.2%) |
| EADesktop.exe | win64 | 44903 of 64023 | 2818696 → 2717901 (−3.6%) |
| sample-low | win64 | 223 changed of 404 | 7012 → 6562 (−6.4%) |

Why functions are skipped (EADesktop): a stack address stored to memory (14336; C++ objects on the stack whose address is stored), no promotable slot (3626; leaf code without a frame), untracked rsp arithmetic (661; aligned frames, alloca), a stack address passed in an argument register with no slot below it (496).

Cost: the pass is cheap; canonicalization of the 41-value state IR dominates (about 1 ms per function per round, and the pipeline runs three rounds). EADesktop: 45 s for the first canonicalization, 95 s for the promotion pipeline.

### Findings checked on hardware

The host CPU (x86-64) was used to settle cases where Unicorn (an older QEMU) and the manuals disagree:

- `cmpxchg r32`: on success rAX is untouched and the destination is zero-extended; on failure rAX is zero-extended and the destination is untouched. Unicorn zero-extends both always.
- `bsf/bsr r32` with a zero source leave the whole 64-bit destination unchanged. Unicorn zero-extends it.
- `kraftwerk-difftest` compares only the low 32 bits of GPRs for those 32-bit forms (`Form::low32`). With `--reference=host` they match fully.
- Session 4: Unicorn does not execute AVX: `vpaddd ymm` and FMA are #UD, and `vpaddd xmm0, xmm1, xmm2` returned a wrong value. VEX code is checked on the host only.
- Session 4: Unicorn's SSSE3 phaddw/d/sw and phsubw/d/sw are wrong when both operands are the same register (3 of 80 encodings each); the host agrees with the lift, so those forms are `hostOnly`.
- Session 4: the whole legacy form table also passes against the host (`--forms --reference=host`), an independent check of the Unicorn-based results.

### Decisions made this session (check with the user)

Session 4:

- **The upper YMM halves are separate state values** (16 x i128 after the segment bases), not a widening of the XMM values to i256: legacy SSE code and its lifts stay unchanged, and canonicalization drops the pass-through values.
- **VEX forms reuse the legacy SSE semantics** through operand remapping and per-half lifting instead of being written out again; only operations without a legacy form, or whose 256-bit form is not the legacy operation per half, have `v` semantics.
- **The host CPU is the reference for VEX code**, since Unicorn cannot run it. The difftest needs a host with AVX2/FMA/F16C/BMI2 for those forms (without them, trials fault and count as skipped).

Earlier sessions:

- **The `x86` dialect is deferred.** The design asks for one op per instruction form, generated from the spec. For now the spec compiles straight to `mach`/`arith` through `SemBuilder`. The `x86` dialect can be generated from the same `Sem` records once something needs instruction-level IR (VM handler matching in milestone 4).
- **Zydis is the decoder** (system package), as planned.
- **Lanes are recovered on `mach`, not in the front end**: XMM state stays i128; the semantics build lane-wise results as `mach.concat` of per-lane trees and `mach-vectorize` turns isomorphic trees into vector ops (decided with the user over lifting XMM as vector types). Milestone 3's MBA work can use the same lane structure.
- **fs/gs bases are machine state** (two i64 values after the XMM registers), not `mach` ops: they behave like registers (rd/wrfsbase) and difftest compares them.
- **Atomics have single-threaded semantics** (`lock` is ignored).
- **DF is assumed clear** for string instructions; `std` is refused rather than modelled.
- **Environment reads are `mach.opaque`** calls that the embedder answers, not constants: a deobfuscator can still specialise them (e.g. fold cpuid to one CPU) as a separate, explicit pass.
- **MXCSR is the default**: ldmxcsr is dropped and stmxcsr stores 0x1F80.
- **The `cfg` dialect is deferred** like the `x86` dialect: resolved edges are `cf.switch`/`cf.cond_br` with a `mach.jump_indirect` default, and the proof is the simplified IR itself (exact folding, or a bounded index over a read-only table). `cfg.unresolved` with candidate sets can come when VM dispatch needs it (milestone 4).
- **Resolution never guesses**: every learnt fact either comes from exact simplification or only adds switch cases; a wrong or incomplete fact leaves an unresolved edge, never a wrong one.
- **The ABI pipeline is opt-in** and makes the lifted function implement only the convention's contract (registers outside it are undefined at return). It is the mode for reading and comparing output; plain lifting stays exact for every register.
- **Stack promotion is opt-in and assumes**: memory below the final rsp is dead after a return; pointer arithmetic does not go from one stack object to a lower one; and, with a calling convention, callees return with rsp + 8, take pointers only from argument registers, read at most `stack-arg-bytes` of stack arguments, and write only their home space (Win64) and below their rsp. Under Win64 a function's own home space (entry rsp + 8 to + 40) is promoted like its frame: it starts with whatever the caller left there (loaded at entry) and is dead after a normal return, since callers never read their outgoing home space back; `kraftwerk-difftest` skips those 32 bytes after a return for the same reason. Previously every slot above the entry rsp was refused (474 slots in sample-low, 428 of them home space); now memory ops after `--abi=win64` drop from 6517 to 6182 (sample-low) and 15877 to 15554 (sample-maximum), with the same difftest results (278 of 289 pass in the emulated environment, the 11 failures unchanged). `KRAFTWERK_PROMOTE_DEBUG=1` prints each function's outcome and every refused slot with the reason. Register save slots (8-byte slots whose every store writes the entry value of a callee-saved register: `push rbx`, `mov [rsp+8], rsi`) are exempt from the escape floor and are not counted as stack arguments a callee reads: compiled code keeps saves outside every object and never passes the caller's register values on. That takes memory ops after `--abi=win64` further to 5477 (sample-low), 14849 (sample-maximum) and 284040 (Qt5Core, from 301230), with unchanged difftest results; `Lift/savearea.test`. It is an assumption of convention mode like the others: a hand-written stub that pushes registers and lets a callee read them as a context block breaks it (use `--promote-stack=none`). Overlapping accesses form regions: when the widest access covers the others (an 8-byte half of a 16-byte `movups` slot, a dword or byte field of a qword) the region is promoted as one value of that width, narrower loads extract (`shrui` + `trunci`) and narrower stores insert (`andi` + `ori`), and only a full-width store ends liveness for store elimination; other overlaps (misaligned qwords) stay in memory (`Lift/overlap.test`). In Qt5Core this promotes 485 of the 1712 slot offsets that were refused for overlapping (875 of the rest sit above an escaped address, which the overlap check used to hide); memory ops 284040 -> 283502, difftest unchanged. The biggest remaining refusal is slots above an escaped address (11965 in Qt5Core: C++ objects on the stack whose address is passed on). Tried and reverted: promoting those slots anyway and syncing them with memory at every point an escaped address could be used (store kept before calls, indirect jumps and loads through unknown addresses; reload after calls and stores through unknown addresses). It is correct but does not pay: in 600 sampled Qt5Core functions it saved 13 memory ops and, with eager reloads duplicated across paths that merge before the read, added 746. Lazy reloads would remove the cost, but the gain stays near those 13, because escaped objects are accessed around the calls they are passed to and there is almost nothing to forward between two sync points.

### Known limitations

- Not modelled yet:
  - x87, AVX-512/EVEX, SSE4.2 string compares (pcmpistri etc.), AES-NI, gathers (vpgather*), syscall, DF=1, MXCSR (rounding mode and status bits; ldmxcsr is dropped, so code that changes the rounding mode is lifted with the default mode).
  - vcvtps2ph with an immediate rounding mode other than to nearest is refused.
  - Masked moves (vmaskmov, vpmaskmov): the load reads the whole range and the store writes the old contents back into masked-off lanes, so fault suppression for masked-off lanes is not modelled (values are exact).
  - mach-vectorize works on 128-bit halves: a 256-bit operation becomes two vector ops on the low and high state values, not one 256-bit vector op.
  - Indirect jumps that resolution cannot bound stay `mach.jump_indirect` (calls through loaded pointers, continuations shared between contexts).
- `ret` does not read the return address; `call` assumes the callee returns to the next instruction unless the noreturn analysis says otherwise (`mach.call` returns the full state).
- Arithmetic NaN payloads follow LLVM, not x86's propagation rules.
- The cvtt*2si range guard cannot be observed by the JIT difftest: without it LLVM's `fptosi` is poison, but on x86 it lowers to `cvttsd2si`, which returns the indefinite value anyway. It matters once LLVM folds or optimizes.
- The memory token lowers to an extra i1 argument in LLVM signatures.
- Block arguments carry the full 57-value state until canonicalization prunes them, which makes canonicalization the most expensive step (about 1 ms per function). Going from 41 to 57 values cost about 18% on the ABI pipeline (Qt5Core `--survey --survey-promote=win64`: 21.8 s -> 25.8 s, first canonicalization 9.2 s -> 11.1 s; same results).

## Session 5 (2026-11-29): Kraftwerk Studio, open regression

- **Kraftwerk Studio** (design and API in `docs/webui.md`): `kraftwerk-server [BINARY]` serves a local web UI on `http://127.0.0.1:8765`: functions, strings, disassembly, hex, xrefs, lift output (`mach`, LLVM IR, LLVM IR -O2, recompiled assembly, diagnostics) with every line mapped to its instruction address, themes, and an agent pane that drives a local OpenAI-compatible LLM (`llama-server --jinja`) with Kraftwerk tools (lift, disassemble, emulate, run_loader, simplify_mba, compile_llvm, search, xrefs, rename/comment, rename_variables (parameters and locals in the pseudo C, `lib/Service/VarNames.cpp`, applied at display time, `test/Service/var-names.test`), navigate).
  - Code: `lib/Service` (`Session`, `Disassembler`, `LiftPipeline`, `FunctionEmulator`, `Tools`), `tools/kraftwerk-server` (cpp-httplib vendored in `third_party/httplib`, MIT), `web/` (Vite + React + dockview + CodeMirror; `npm install && npm run build` produces `web/dist`, which the server finds by itself).
  - Addresses through LLVM: NameLocs become debug lines (`addr - base + 1`) before translation, survive -O2 and come back as `.loc` in the assembly; the text views strip the debug info.
  - `ResolveOptions::cancel` lets a lift job be cancelled between resolution iterations.
  - C-signature lifts (`returns: rax`), callee summaries and the parallel whole-binary analysis, SQLite project database: see `docs/webui.md`.
  - Not yet: lit tests for the service (a replayed agent conversation against a fake endpoint was tested by hand), a CFG graph view, MCP export, `kraftwerk-lift` built on `LiftPipeline`.
- **Jump tables bounded, range analysis memoized** (`Resolve.cpp`): table entries are read only up to the first one that is not code and never past the next known function start (MSVC puts tables in `.text` before the next function; reading on pulled neighbouring code into functions). That exposed an exponential blow-up in `RangeAnalysis::rangeAt` (merges of merges and table loads feeding tables were re-evaluated per path; Qt5Core `0x1802AB480` went from 1.3 s to >300 s); `rangeAt` is now memoized per (value, block), which is sound because every range is an over-approximation. Qt5Core `--survey --resolve --survey-promote=win64`: 71 s (was about 2 min), unresolved 157 -> 151, stubs 882 -> 877.

## Session 6 (2026-11-30): the large protected function lifts completely

- **sample-maximum 0x14001b9f0 lifts without unresolved jumps** with `--resolve --mba` (with or without `--abi=win64`): 75 iterations, 134 constant targets, 259 decided branches (61 proven opaque predicates); the exported LLVM IR has no `__kraftwerk_jump_indirect`. Without `--mba` one jump is left behind an opaque predicate.
- The cause was a cycle: obfuscated code parks constants in stack slots addressed through a merged rsp (chunks entered at different depths); stack promotion cannot track such an rsp and gives up on the whole function, so the stored constants never reached the branch conditions that would have removed the infeasible paths causing the merge. Fix: **store-to-load forwarding as a `mach.load` canonicalization** (addresses compared as SSA base + constant offset; disjoint stores skipped, covering store forwarded with shift/trunc; the memory token stays linear). Exact, independent of stack-pointer analysis (`test/Dialect/Mach/canonicalize.mlir`).
- `ResolveStats::unresolved` (`--resolve-stats`, the server's lift stats, the agent's lift summary) now counts the jump_indirect still reachable after simplification, not every one in the raw lift (those include the default of each switch and the stubs of decided branches: 281 raw vs 0 here).
- Debugging: `KRAFTWERK_RESOLVE_DEBUG=1` lists the reachable jumps left after the last iteration with the leaves their target flows from; `KRAFTWERK_RESOLVE_DUMP=FILE` writes the simplified IR of the last iteration with addresses; `KRAFTWERK_PROMOTE_DEBUG=1` also prints each promotion run's outcome and the blocks where different rsp offsets meet.
- Patcher: zeroed upper YMM halves (VEX code or vzeroupper in a reached library routine) no longer refuse a function; the halves stay unchanged, with a note (`docs/webui.md`). Graph view: layout in a worker with `@dagrejs/dagre`, culling and outlines (1000+ block graphs).
- **Correctness of that lift (was open, see 'Root cause' below):** the normal sample's check (0x14001a210) calls nothing (it parses the digits and returns a value), but the maximum lift still inlines `main` (0x14001cde0: usage, the call through 0x140001160, the result messages) through one undecided opaque predicate, `jp 0x14001a950` at 0x14001c865 (PF of `sar(ecx + [rsp], 15)`, saved by `pushfq` at 0x14001c835 and restored by `popfq` four blocks later). Its cone (about 1000 ops) depends on every register and the stack top at the merge 0x140024577, also per incoming edge; it needs a loop or context invariant. The other predicate on that path (`jnb` at 0x140025419) is decided now. Calls in the lift: 10 -> 3 (all in the inlined `main`).
- Added for that: store-to-load forwarding also **across blocks with a single predecessor** and **through narrower stores inside the loaded bytes** (`push r15; ...; and dword ptr [rsp], r15d; pop r15`), with a dry run so a failing pattern changes nothing; **edge proofs** of opaque predicates (`EdgeProver` in Resolve.cpp): a condition that is open at a merge is copied into each live predecessor of the nearest merges on its dominator chain, simplified and proven there; plus **induction**: if a branch side is entered only from the branch, edges from code only that side reaches are ignored when proving it is never taken (loops whose back edge goes through the dead side). `KRAFTWERK_EDGE_TRACE=ADDR` traces one branch.
- **Per-context proofs (user asked for "lift per context", 2026-11-30):** the `jp` condition is *not* constant over all inputs: its cone (about 200-250 ops) reads input bytes (`mach.load i8` at 0x140020b51, 0x14002451a) and the digit loop's multiply, so it can only be constant on the paths that reach it. Added path-sensitive proofs: `EdgeProver` now walks backwards over the CFG, always substituting the latest block (reverse postorder) whose arguments the condition depends on, per incoming edge, and carries **path facts** (the condition of each branch the path took, `flag == case` for switch cases) that `mba::proveConditionUnder` (Z3, `ResolveOptions::proveConditionUnder`) assumes; contradictory facts make a path infeasible. This decides 3 more opaque predicates (72), but not the `jp`: 0x140024577 is inside a loop (the `jnz` at 0x140024571 either falls into it or goes round through 0x14002312f, 0x14001ad40, 0x140023e24), and every path stays open up to 12 substitution steps. Duplicating the code per context would not help either (the copy's condition is still a function of the input bytes); what is missing is a loop invariant (k-induction at the loop header), or a check that the semantics on that path are right (an emulated run with a real serial would show the value of the predicate). Debug: `KRAFTWERK_EDGE_TRACE=ADDR`, `KRAFTWERK_EDGE_TRACE_ALL=1`, `KRAFTWERK_EDGE_DEPTH`, `KRAFTWERK_EDGE_BUDGET`, `KRAFTWERK_PROVE_DEBUG=1`, `KRAFTWERK_PROVE_LEAVES_AT=ADDR`, `KRAFTWERK_PROVE_OPS`/`_LEAVES` (limits of the plain prover).
- **Induction over the branch's own executions (option 1, tried 2026-11-30):** `EdgeProver::decide` also tries "always c": on a backward path, an edge from code the branch's block dominates passed an earlier execution, so the condition's SSA value is added as the fact `cond == c` (1-induction along paths; the base case is the paths without an earlier execution). Sound, but it does not decide the `jp`: with the hypothesis Z3 still finds both values possible (2-4 facts, 400-650 ops, 18-26 leaves), so the loop body does not preserve the condition in a 1-inductive way. Next: an emulated run with a valid serial, to see whether the predicate is really constant and whether the lift's semantics on that path are right (a semantics bug there would explain everything).
- **Root cause found by an emulated run (2026-11-30): unsound proofs, now fixed.** `kraftwerk-difftest --emulate-loader --emulate-args=SERIAL --emulate-stop-at=0x14001b9f0 --func=0x14001b9f0 --resolve --mba` failed (lift returned 0, the original 0xceab79f7c7e72cb2). With the new `KRAFTWERK_DIFFTEST_TRACE=FILE` (every instruction address of the reference run) every decided branch was compared with the real path: two *proven* opaque predicates were wrong (0x140022a1c, 0x140022a2f). The `jns` had been proven in iteration 49, when the only edge into 0x140020be3 was a fall-through; a second entry (`jmp 0x140020be3` at 0x140024c8e, behind computed jumps resolved later) did not exist yet. Proven decisions were permanent (no stub, never checked again), so proofs made on an incomplete CFG survived. Fix: during iterations proven branches are lifted like folded ones (`LiftOptions::keepProvenStubs`: cond_br plus a stub; liveness follows the decision), every proof is checked again in every iteration and revoked if it no longer holds; only the final lift drops the other side. Sound by a first-deviation argument (a proof may assume the other proven decisions: before the first deviation they all held). Result: 4 proofs revoked, the lift **PASSes** the emulated difftest for the valid serial, a wrong one, `123`, leading zeros, `abc` and an overlong number; all 227 executed decisions agree with the real path; the win64 lift has no calls and no unresolved jumps and reads like the normal sample's check (the leftover is i65 arithmetic from rcl/rcr that SiMBA does not simplify yet). Lift time 8.7 s -> 17 s (re-proving). Also fixed: store-to-load forwarding across a block now requires exactly one incoming edge (`getSinglePredecessor` accepts `cond_br %c, ^b(%x), ^b(%y)`).
- **Readable result (2026-12-01):** rotates through CF by a constant are narrowed (dialect canonicalization `NarrowCarryRotate`/`NarrowCarryRotateSlice` in MachOps.cpp: `rcl a, n` = `(a << n) | (CF << n-1) | (a >> w+1-n)`, carry out = bit w-n of a; `rcr` by n is `rcl` by w+1-n; `kraftwerk-difftest --forms --filter=rcl|rcr`: 64 encodings each, 0 failed), and the LLVM-level MBA proof retries over `y = a*x` when every affine subterm a non-linear op uses has the same slope (`affineFrontier` in LLVMMBA.cpp; Z3 times out on `~x*1234` next to `x*-1234+46048`, over y the 65-bit average identity is proven in milliseconds). The maximum sample's check now prints like the normal one: the digit loop, `bswap64(t ^ 0xfffe7d72edcba48e) * -1234 + 46048`. Tests: `test/Lift/stale-proof.test` (a proof revoked once a computed jump reveals a second path; difftest), `carry_affine` in `test/Service/carry-mba.test`, `@rcl_const` in `test/Dialect/Mach/canonicalize.mlir`.
- **Import thunks** (`BinaryImage::addImportThunks`): code that is only `jmp [slot]` for an import, at a function start or a direct call/jmp target, becomes a function named after the import (a second thunk gets `_1`), at load and after a loader run. Names, the listing comment with the prototype, and typed calls in the lift follow from the symbol (`test/Service/imports.test`; Wine's MinGW d3d11: 75 thunks).
- Not done yet: a difftest of the complete lift (emulated, from the `--emulate-args` snapshot); patching the complete lift into the sample.

## Session 7 (2026-12-01): Android/DEX front end (D1-D4)

Plan and status: `docs/dex-design.md`. Committed on branch `android-dex` (no remote yet): `2ab787c` (D1-D4, Studio for DEX, parallel SiMBA), `24b6f93` (the follow-ups below). `main` does not have the DEX work yet; merging is the user's call.

- **Reader** (`lib/Dex`): `DexFile` (bounds-checked; malformed input gives errors), `Instruction` (decoder; table generated from `DexOps.td`), `Apk` (own zip reader + zlib inflate, multidex), `ClassPath` (class files from `android.jar`), `DexDump` (exact `dexdump -d` listing, including its quirks: octal escapes printed as decimal digits, positions cut at the end of the method for R8's shared debug streams, empty local ranges dropped only when replaced where they start).
- **Dialects**: `dex` (`include/kraftwerk/Dialect/Dex/DexOps.td`: the instruction set spec; registers as attributes printed `v3`, refs resolved to text, successors for branches, `dex.next` for fall-through) and `jir` (`include/kraftwerk/Dialect/JIR/JIROps.td`: `func`/`arith`/`cf` plus objects, calls, exceptions; `!jir.ref` is unparameterized so values of different classes can meet in block arguments, `jir::staticDescriptor` derives static types).
- **Lifting** (`lib/Target/Dalvik/LiftJIR.cpp`), cleanup `simplifyJIR` (canonicalize/CSE, single-predecessor and redundant block-argument forwarding, float-typed block arguments). Terminators are edited only through `rebuildBranch` (in-place edits of `cf.switch` nested operand segments corrupted it).
- **Outputs**: `lib/Conversion/JIRToC/{JNIC,PseudoJava}.cpp`. **Program model** for interpreter/deobfuscation/Studio: `lib/Target/Dalvik/Program.cpp`. **Deobfuscation**: `lib/Target/Dalvik/Deobfuscate.cpp`.
- **Tools**: `kraftwerk-dex` (`--dexdump`, `--emit=list|dex|smali|jir|jir-raw|java|jni|llvm`, `--class`, `--method`, `--deobfuscate`, `--difftest-dispatch`, `--threads`), `utils/kraftwerk-jvm-difftest`. Studio opens DEX/APK (`DexSession`, `/api/dex/{classes,view,xrefs,strings,annotations,annotate}`, `web/src/components/DexPanes.tsx`; see `docs/webui.md`). `kraftwerk-opt` knows `dex` and `jir`.
- **Tests**: `test/Dex/{dexdump,apk,smali,jir,jvm-difftest,deobfuscate,deobfuscate-crypto,names,indy,llvm,agent-tools}.test`, `test/Dialect/{Dex,JIR}/ops.mlir`; lit features `dex-tools` (javac, d8, dexdump from the SDK build tools), `jvm` (java, javac, clang) and `android-jar` (newest SDK platform). Inputs: `test/Inputs/dex/{Ops,Plain,Obf,Obf2,ObfAndroid,Indy}.java` (the Obf* files are our own protector-style samples, no NDA material; Obf2's ciphertexts were made with openssl). 57/57 lit tests pass at `24b6f93`.
- **Corpus results**: dexdump-identical on 201/201 DEX-bearing files; 1,080,653 methods imported, 1,038,324 lifted, 0 failures.
- **SiMBA stdout (fixed in SiMBA `33f7768`, pushed to `core-library`)**: `Silence` in `SiMBACore.cpp` saved and restored fd 1 per call; with simplify() running on several threads (MLIR runs the MBA pass on functions in parallel) a second call saved the already redirected fd and left stdout on /dev/null. It is now one process-wide silence with a reference count under a mutex. `RouteScope` no longer writes the global `SimplifierChoice` option either: the router reads a per-thread selection (`LSiMBA::ScopedSimplifierChoice` in `SimplifierRouter.h`) before the option, so library calls on several threads cannot race and the CLI is unchanged.
- **SiMBA runs in parallel** (SiMBA `fc0528e`, pushed to `core-library`): the remaining shared state on the simplify path was made per thread or atomic (found with `nm` on `libSiMBACore.a`'s writable data, then reading each): the prover's Z3 context and cached solver (`Z3Prover.cpp`, freed at thread exit), `LastProveVerdict`/`ProverRlimitDivisor` (also `extern thread_local` in `LLVMParser.cpp`), Z3 global parameters set once (`std::call_once`), the `TrySelectedSimplifier` memo, `trySimplifyXor`'s static result, the `__pow_unmodelled_` counter, the Python probe cache, two debug flags. New test `tests/core_parallel_test.cpp` (8 threads x 3 rounds, results must equal the single-threaded ones): the old library crashed in it every time, the new one passes, also under ThreadSanitizer (0 reports; Z3/LLVM not instrumented). Kraftwerk dropped `service::simbaMutex()` (mach pipeline, LLVM-level route, `simplify_mba` tool); `SimplifyMBA` merges its stats under its own mutex; the DEX deobfuscation runs the MBA pass on functions in parallel. Four concurrent `--resolve --mba` lifts of sample-maximum 0x14001b9f0: 25.5 s (one alone: 19.9 s), all identical to the solo result. Not thread-safe yet (debug only): the `MBASIMBA_PERF=1` counters in `MBA/Node.cpp`.
- **Strings with unpaired surrogates** (legal in Java, common in encrypted string blobs): kept losslessly as WTF-8 (`dex::wtf8ToUtf16`/`utf16ToWtf8` for JNI C and the interpreter); the server passes every DEX string through `json::fixUTF8` (llvm::json asserts on invalid UTF-8, which crashed Studio on an AppsFlyer DEX).
- Later in session 7: SiMBA thread-safety fixes committed and pushed (`33f7768` on `core-library`); Studio: DEX xrefs layout, permanent scrollbars, ABI chosen from the binary, Pseudo C explains missing options, clicking a function lifts it, number operands that point into a section follow to the disassembly view (code) or the hex view (data), MBA counts in Diagnostics (`LiftResult::mba`); ELF `_start` analysis names `main`/`__libc_csu_init`/`__libc_csu_fini` (`BinaryImage::addEntryStubFunctions`, `test/Lift/entry-stub.test`).
- Fixed: `if (mbaSimplify)` / `if (req.mba)` without braces in `liftAndSimplify` (LiftPipeline.cpp), `kraftwerk-lift` (twice) and `kraftwerk-difftest` let the Z3 path proofs (`proveConditionUnder`) run in resolved lifts even without `--mba`. Now both provers need `--mba`. sample-maximum 0x14001b9f0 still resolves completely: with `--mba` 76 proven predicates, 0 unresolved, 19 s; without, 0 proven, 0 unresolved, 5 s.
- Studio's DEX panes (also the rename/comment dialog and the DEX agent pane) were type-checked and built, the API tested with curl; the UI was not looked at in a browser in this session, and the DEX agent was not tried with a model (its tools were run directly).
- **DEX front end finished (session 7, after `2ab787c`)**: debug-info local names in pseudo-Java and jir (`NameLoc`); a `throw` of null inside a try range dispatches a new `NullPointerException`; `invoke-custom`, `invoke-polymorphic`, `const-method-handle/type` in jir, pseudo-Java and JNI C (difftest `test/Dex/indy.test`); `dexdump` parity for the method-handle and call-site sections; parallel method lifting (`liftParallel`, `--threads`); decryptor library models (Base64, AES via `Cipher`, `MessageDigest`, charsets; `test/Dex/deobfuscate-crypto.test`); LLVM IR from jir (`--emit=llvm`, Studio tabs LLVM IR and LLVM IR -O2, `test/Dex/llvm.test`); agent tools for DEX sessions (`lib/Service/DexTools.cpp`, `test/Dex/agent-tools.test`); a project database for DEX sessions (`PATH.kraftwerk.db`, tables `dex_names`/`dex_comments`/`extra`: user names for classes, methods and fields, printed by the pseudo-Java printer through a name map, comments above the method; agent tools `rename`/`comment`; Studio: right-click or `n`/`;`; the agent conversation is saved). Details in `docs/dex-design.md` and `docs/webui.md`.
- **Corpus robustness run** (`--deobfuscate --emit=java` over all 203 DEX/APK files on the machine, 1,147,514 methods, 92 s): it found a crash in jump threading (`SuccessorOperands[i]` is a null `Value` for operands the terminator produces itself, `jir.dispatch`'s exception; fixed) and an unsound fold (static fields written outside their `<clinit>` were read as their initial value; they are now unknown to the interpreter). After the fixes 0 failures; the decrypted strings in the uploaded AppsFlyer/Facebook-SDK DEX were checked by hand (SDK versions, a URL, an R8-reduced `toString()`).

## Session 8 (2026-12-01): AArch64 started

- `android-dex` was merged into `main` (fast-forward) and deleted; AArch64 work is on branch `aarch64` (uncommitted at the time of writing unless `git log` says otherwise).
- Decisions settled, A0 core and A1 done: see "Progress" in `docs/aarch64-plan.md`. x86 output stayed byte-identical (checked against a baseline build of `fe7b035` in the worktree `/home/adam/github/kraftwerk-base`, comparison script in the session scratchpad; remove the worktree with `git worktree remove ../kraftwerk-base` when it is no longer needed).
- 59/59 lit tests pass (new: `test/Lift/aarch64-functions.test`, `test/Lift/aarch64-forms.test`).

## Session 9 (2026-12-02): i386, ARMv7, Studio jobs

- AArch64 A2-A7 and the dispatcher work are done (`docs/aarch64-plan.md`);
  i386 with x87 and ARMv7 followed (`docs/x86-armv7-plan.md`, "Progress").
- ARMv7 needs an LLVM with the ARM target: `build-arm` is configured
  against `/home/adam/llvm/23.1.6/install-arm` (lit:
  `/home/adam/llvm/23.1.6/build-arm/bin/llvm-lit build-arm/test`); the
  regular `build` has no ARM front end and skips `test/Lift/arm.test`.
- ARM is validated by `kraftwerk-difftest` against Unicorn (functions and
  `--forms --arch=a32|thumb`): the integer ISA, VFP and all of NEON pass
  every sampled encoding; the armeabi-v7a libraries of the test APKs lift
  without gaps.
- Cross-architecture changes this session: noreturn imports end blocks;
  table tail calls become call + return (`x86-tail-calls`, after stack
  promotion); calls through import thunks use the import's prototype for
  their arity; FP helpers live in SemCore.
- Studio: stored lifts (renames update them), `p` creates a function,
  demangled names, background lift jobs with a Jobs pane, ARM listing.
- 76/76 lit tests in `build-arm`, 75 + 1 unsupported in `build`
  (`test/Lift/arm.test` covers soft float, hard float, NEON, forms and
  the ABI typing).

## Session 10 (2026-12-02): VM devirtualization, first cut

- `vm` dialect (`include/kraftwerk/Dialect/VM`): `vm.enter`, `vm.insn`, `vm.exit` records; `vm-strip` before export.
- `lib/VM/Devirtualize.cpp`: partial evaluation of a lifted function through the interpreter it calls with constant bytecode (symbolic inputs, exact stack bytes, read-only folds, callees evaluated inline, constant-decided control flow); refuses with a reason otherwise. Wired as `LiftRequest::devirtualize`, `"devirtualize"` in the lift tool and `/api/lift`, the Studio "devirt" checkbox (`?devirt=1`), `kraftwerk-difftest --devirtualize`.
- `test/Lift/vm.test` (interpreters lift exactly) and `test/Lift/vm-devirt.test` (vm_mix becomes `(rdi * 3 + rsi) ^ 0x55`, trace checked, difftest PASS; vm_keyed refused). Design and next steps: docs/vm-dialect.md.
- Proof cache (`lib/MBA/ProveCondition.cpp`, "Proof cache"): opaque-predicate and path-condition proofs are keyed on the condition's canonical form. Exact entries (same formula, any verdict) and generalized entries for proven opaque predicates (template plus the known bits of each constant the proof needs, computed by Z3 in training, after Kennedy et al., "A Fistful of Abstract Values", POPL 2027, `papers/`). Files: the shipped `share/kraftwerk/proofs-v1.tsv` (source: `data/proofs-v1.tsv`, made by `scripts/train-proof-cache.sh`), and the user cache `~/.cache/kraftwerk/proofs-v1.tsv` (`KRAFTWERK_PROOF_CACHE=PATH|off`; `KRAFTWERK_PROOF_TRAIN=1` adds generalized entries). Tests run with the cache off; `test/Lift/proof-cache.test` covers it. Measured (`KRAFTWERK_PROVE_LOG=FILE` logs every request) on 1,170 functions of the four protected samples and two protected Android libraries, cold (in-process cache only) / held-out (cache trained on the other binaries) / warm (same binary again): requests answered from the cache 80% / 96% / 99.6%; prover time 49.6 s / 9.3 s / 0.6 s; wall time per sample 17 s / 4-5 s / 4 s (sample-maximum 60 / 48 / 45 s); identical LLVM IR to cold in 1170/1170. The samples are one program at four protection levels, so held-out between them is near warm. The libraries' heavy functions spend under 1% of their time in the prover (lib wall time unchanged by the cache): their time goes elsewhere, not yet profiled. Fixed by the benchmark: parallel training lifts sharing one cache file aborted in `MemoryBuffer::getFile` (mapped file grown by another process: "Buffer is not null terminated"); the cache is now read volatile without terminator and appended one unbuffered write per line.
- Releases: `scripts/build.sh` (Linux) and `scripts/build.ps1` (Windows) build everything (frontend, LLVM/MLIR 23.1.6 into `deps/` once, SiMBA++, the tools) and `--package`/`-Package` the release archive; `.github/workflows/release.yml` runs them on Ubuntu 22.04 and Windows 2022 (LLVM cached), and a `v*` tag publishes a GitHub pre-release. Release builds use `-DKRAFTWERK_WITH_UNICORN=OFF`: Unicorn is GPL-2.0-only, so emulation reports "not available" (`lib/Emu/NoUnicorn.cpp`) and the lit suite is unsupported in such builds. SiMBA++ is linked statically; the user owns it and licenses it to Kraftwerk. The server finds the frontend in `../share/kraftwerk/web` next to its executable; `--version` prints the CMake project version.
- Studio deep links (`?fn=&view=&graph=1&show=&abi=&resolve=&mba=&devirt=`), `?hold=MS` / `/api/hold` for headless screenshots; difftest `0xADDR` argument kind.

## Session 11 (2026-12-03): Mach-O, security review

- **Mach-O (macOS, iOS)** in `BinaryImage` (`addMachO`): universal (fat)
  files (`--slice=ARCH` on kraftwerk-lift/-server/-difftest; default arm64,
  arm64e, x86_64; a load note says which), section permissions,
  `LC_FUNCTION_STARTS` (stripped binaries), `LC_MAIN`, imports through the
  indirect symbol table (`__stubs`/`__auth_stubs` named after their import,
  `__got`/`__la_symbol_ptr` slots, "libSystem.B.dylib!printf"), chained
  fixups decoded by Kraftwerk itself (LLVM's reader only knows two formats):
  DYLD_CHAINED_PTR_64, 64_OFFSET, ARM64E, ARM64E_USERLAND, USERLAND24 with
  authenticated rebases and binds (rebased pointers written back into the
  image, so pointer tables fold), bind opcodes (LC_DYLD_INFO), the export
  trie (own walker), `__DATA_CONST`/`__AUTH_CONST` as RELRO, encrypted
  (FairPlay) text reported as a load note. Symbols drop the leading
  underscore (`_main` -> `main`). arm64e PAC instructions (pacibsp, retab)
  lift. Studio shows "Mach-O" and the load notes.
  `test/Lift/macho.test` builds macOS arm64/x86-64, iOS arm64, arm64e,
  stripped and fat files with clang + ld64.lld against
  `test/Inputs/macho/libSystem.tbd` (no Apple SDK), re-encodes the chains in
  the other formats with `utils/macho-rechain.py`, and difftests the lifts.
  **Gap:** Apple's arm64 convention passes variadic arguments on the stack;
  calls to variadic imports (printf) still show the AAPCS64 register
  arguments. Objective-C (selectors for objc_msgSend) is not modelled.
- **Security review** (`docs/security.md`): Mach-O loader fuzzed (3,610
  cases; fixed a crash in LLVM's export-trie parser by walking it ourselves,
  an abort on bad symbol indices, an OOB read in the A64 PLT scan, unbounded
  counts in the fixup decoder); the Studio server now rejects foreign Host
  headers (DNS rebinding) and cross-origin state-changing requests. Open:
  a per-run API token (other local users), fuzzing ELF/PE/DEX, difftest
  runs lifted code natively (trusted inputs only).

## Session 11, continued: CVE matching

- `lib/Service/CVE.cpp` (`include/kraftwerk/Service/CVE.h`): OSV advisory
  (fetched with curl from api.osv.dev, hosts allow-listed) -> fix commit
  patch (GitHub/GitLab/kernel.org) -> hunks with their function names and
  fingerprints (constants |v| >= 3, strings, calls only one side has) ->
  candidates in the binary (symbol; else xrefs to the hunk's strings, a
  literal found inside a longer scanned run; callers of small helpers) ->
  lifted (resolved, LLVM -O2 text) and searched (constants +-1) ->
  verdict per hunk and overall; version strings compared with the fixed
  versions as extra evidence. Tools `cve_lookup`, `cve_match`, endpoint
  `POST /api/cve`, Studio CVE pane. `test/Service/cve.test` (minilib
  vulnerable/fixed, x86-64 and AArch64, with and without symbols; offline
  advisory and patch in `test/Inputs/cve`). The live fetch is not covered
  by tests (no network in CI).
- Matching without compiling (2026-12-03): guards the fix adds become
  predicates on a parameter's argument register and are proven present or
  missing on the lifted CFG with Z3 (`fixGuards`, `findGuard`,
  `mba::conditionUnderInputPredicate`, `LiftRequest::inspectMach`); the
  binary's package (dpkg/rpm/pacman, os-release, or given) against OSV's
  distribution entries with dpkg/rpm version order (backports). Tests:
  `test/Service/cve.test` incl. an off-by-one CVE (advisory2/fix2) and a
  dpkg fixture. Struct fields (stage 1 of the plan): guard operands are
  constants, parameters or field paths (`b->len`, `ctx->out->len`) on both
  sides; layouts from DWARF (`lib/Service/DebugTypes.cpp`, also a local
  .build-id debug file); `mba::conditionUnderRelation` with leaves made of
  input parts (wide loads of adjacent fields, gaps unconstrained); a guard
  is "missing" only if one of its operands is recognized in the function.
  Tests: CVE-2099-0003/0004 (two fields, nested), push-wide.c (one 8-byte
  load), no debug info. Stage 2 done: layouts computed from source
  (`lib/Service/SourceLayout.cpp`, tool `source_field`, `source_dir`,
  raw files at the fix commit; data models LP64/LLP64/ILP32/AAPCS; #if
  variants as candidate layouts; `test/Service/source-layout.test` checks
  against clang's DWARF on x86-64, i386, AArch64; fuzzed).
  `KRAFTWERK_OFFLINE=1` (set by lit) stops all fetching. Stage 3 done:
  without DWARF and source, every assignment of distinct loads through the
  parameter (`fieldLoads`) to the guard's fields (at most 64, unsigned and
  signed) is tried; verdicts "likely patched" / "likely vulnerable"; a
  bare flag (`if (c->closed)`) is not checked then (may be a bitfield).
  Guard shapes done: arithmetic sides (`GuardExpr`: constant + sum of
  k * operand, computed at the side's C type, so unsigned wrap is
  modelled; `mba::GuardSide`), bitfields (DWARF data_bit_offset or
  computed; a leaf part at a bit offset; extui seen through), bare values
  (`!= 0`), `sizeof(p->member)` and `sizeof(type)`. Tests:
  CVE-2099-0005/6/7. Next: source-feature location for stripped binaries
  without strings (call-graph refinement), the removed guard as evidence
  for "vulnerable" (also for inferred layouts), C++ members, fetching the
  full fixed file when the signature is cut off in the hunk header.
- Found on the way: data xrefs now include absolute immediates and
  base-less memory operands on x86 (non-PIE code) and adrp+add/ldr/str
  pairs on AArch64 (`Session::buildXrefs`); the function list is closed
  over direct calls (stripped binaries listed only their entry point);
  fixed a use-after-free (StringRef to a temporary) in the i386 import
  convention lookup.

## Session 11, continued: Studio and the agent

- **Variable names** (`lib/Service/VarNames.cpp`, table `var_names`):
  parameters and locals of the pseudo C get names, keyed by the lift
  address and the printer's name (`rdi`, `local_18`, `t3`), applied when
  the pseudo C is shown (the `lift` tool's view c, `/api/jobs/N`; stored
  lifts keep the printer's names, so no relift). Agent tool
  `rename_variables` (checks: a variable of the function, a C identifier,
  no clash; `planVarRenames`); Studio: `n` on a variable in the C tab (the
  server sends the shown variables with the pseudo C; other words, e.g.
  `return`, only get a status message); the "Name functions…" job names
  variables too (option, on by default; the model gets the pseudo C;
  functions that keep their name are visited for their variables; "nothing
  to name" ends the job at once; native one-shot `--name-all`). Tests:
  `test/Service/var-names.test`, `name-variables.test` (fake LLM in
  `test/Inputs/fake-llm.py`). **Known limit:** a temporary's printer name
  depends on the lift options (MBA, optimisation, callee summaries), so a
  name given under one set of options can land on another temporary under
  others; parameters and stack slots are stable.
- **Stored lifts survive rebuilds**: derived data is tied to the binary,
  the Kraftwerk version and `kLiftFormat` (`Session::openDatabase`), no
  longer to the executable's mtime (every rebuild used to drop all stored
  lifts). Bump `kLiftFormat` when stored output must not survive.
- The naming job lifts with the binary's ABI (it was win64/sysv also on
  AArch64). AArch64 in the toolbar: returns `x0 (C)`, ABI menu aapcs64
  only, a remembered ABI of the other architecture is reset on open.
- Code views take keyboard focus (read-only CodeMirror content did not, so
  keys reached the page shortcuts). Version printed at server start and
  shown in the toolbar (`/api/state` `version`). Starfield is the default
  theme.
- CVE pane: Open per function, "where it matches" lists every evidence
  instruction as a link; with local files a click on a field opens a file
  dialog and the text is sent (`advisory_text`, `patch_text`).
- Not looked at in a browser this session (no automation available here):
  `n` on variables, the CVE file dialog and locations, the naming panel's
  new counters. Checked through the API, the tools and the TypeScript build.

## Session 11, continued: JavaScript (J1 core)

`docs/js-design.md` (plan and implementation status): `lib/JS` parser
(checked against Babel on 3,047 files, fuzzed), scope analysis with safe
renaming, printer (round trip exact on the corpus, V8 accepts the output),
`kraftwerk-js`, `test/JS` (the Babel comparison needs node and
`web/node_modules`: lit feature `babel`). Studio: JavaScript sessions
(`JsSession`, `JsTools`, `JsPanes.tsx`; `n` renames variables, saved in
the project database; agent tools view_code, list_functions, variables,
rename; "Name functions…" names functions and variables and adds comments,
`runJsNaming`). Not looked at in a browser yet. Samples: the public
javascript-obfuscator checkout at `/home/adam/javascript-obfuscator`
needs `yarn install && yarn build` (network) before it can produce
obfuscated files. J2 step 1: `lib/JS/Semantics.cpp` (exact primitive
semantics), the `js` dialect (expression trees, folders), `kraftwerk-js
--deobfuscate` (folding, plain literals and property names); obfuscator
samples in `test/Inputs/js/obfuscated` (javascript-obfuscator is built at
`/home/adam/github/javascript-obfuscator`), node equivalence tests
(`utils/js-run.js`, `utils/js-fold-check.py`, lit feature `node`). J3
step 1: the sandboxed interpreter (`lib/JS/Interpreter.cpp`) and
string-array decoding with machinery removal (all 18 non-self-defending
samples decoded, behaviour unchanged in node; `test/JS/strings.test`).
J3 step 2: proxy objects, unflattening, dead branches
(`test/JS/proxies.test`, `unflatten.test`); clean code is barely touched
(checked on the node_modules corpus). Next: self-defending, eval
unpacking, Studio view.

## Next items (in priority order)

1. **Look at this session's Studio changes in a browser**: `n` on a
   variable (and on a keyword: status message only), the CVE pane's file
   dialog and "where it matches", the naming panel with "(kept)" and
   variable counts, the AArch64 toolbar labels.
2. **Variable names, robust keys**: key temporaries by the instruction
   that defines them (the line's address plus position) instead of the
   printer's `tN`, so names survive other lift options; then variable
   types (retype a parameter as `char *`, a struct pointer), names in the
   mach/LLVM views, and locals in the DEX pseudo-Java.
3. **CVE matching**: use the removed (vulnerable) guard as evidence for
   "vulnerable", also under inferred layouts; locate changed functions in
   stripped binaries without strings (call-graph and constant
   fingerprints); C++ members (`this->len`); fetch the full fixed file
   when the hunk header cuts off the signature; a test of the live fetch
   path (needs network, so outside lit).
4. **Security open items** (`docs/security.md`): a per-run API token for
   Studio (other local users, LAN use); fuzz the ELF, PE and DEX loaders
   like Mach-O; a warning from `kraftwerk-difftest` on untrusted inputs.
5. **Git history**: two early commits (f48799f, and file contents in
   41b457d..bb6bf66) hold names that must not be public; rewriting them
   needs a force-push, waiting for the user's explicit approval.
6. **Mach-O gaps**: Apple's variadic convention (stack arguments to
   printf-like imports); Objective-C selectors for objc_msgSend.
7. **VM devirtualization, instruction gaps, MBA, signatures**: as in the
   numbered list below.

## Next steps (by area)

**ARMv7** is complete for compiled code (soft and hard float, see
`docs/x86-armv7-plan.md`); obfuscation work on ARM waits for samples.

0. **Android/DEX front end**: D1-D4 and the follow-ups done, including the project database (session 7, above; status
   table and known gaps in `docs/dex-design.md`). Open: a real protected APK as corpus (none on this machine); look at
   the DEX UI in a browser (done in session 10: the blog's Obf.classify screenshots) and try the DEX agent with a model
   (a llama-server now runs on 127.0.0.1:8080); D5 (APK rewriting) only if wanted.

00. **VM devirtualization** (session 10, first cut; docs/vm-dialect.md "Status"): `vm_mix` devirtualizes exactly;
   `vm_keyed` (run-once-decrypted bytecode, rolling-key interpreter) devirtualizes under one stated assumption
   (writable globals read before written hold their initial value: `DevirtualizeOptions::assumeInitialGlobals`,
   tried only after the exact evaluation fails; listed in the note, `kraftwerk.vm.assumes` and the difftest). Next, in
   order: handler summaries evaluated once and reused (long programs); dispatches compiled as compares instead of
   table jumps (vm_keyed's SHL has no `vm.insn` of its own); branches on user data inside the program (fork the trace into
   `vm` regions instead of refusing); the protected AArch64 dispatcher (docs/aarch64-plan.md), which needs an AArch64
   FunctionEmulator to supply the table the function builds on its stack.

1. **Instruction gaps left**: x87 on x86-64 (57 functions, mostly one MinGW DLL, one in d3d12SDKLayers): i386 has an x87 model now (session 9), but it borrows r8-r12/xmm8-15, which x86-64 uses; x86-64 would need ~13 more state values in every function. AES-NI and the SSE4.2 string compares are lifted as `mach.opaque "x86.KIND"` (`intrin` in the semantics DSL) that MachToLLVM lowers to the exact LLVM intrinsics (`llvm.x86.aesni.*`, `llvm.x86.sse42.pcmp[ie]stri*`), difftested (a rare pcmpestrm mismatch against Unicorn is a QEMU emulation edge case: the host CPU agrees with the lift over 12000 trials). EVEX: unmasked forms on xmm/ymm 0-15 are lifted like VEX (the k0 operand is dropped; masking, broadcast, rounding, zmm and xmm16+ are refused); vpmullq has a semantic and is difftested on the host (AVX-512DQ). EADesktop.exe and d3d12SDKLayers now lift without gaps except one x87 function in the latter. The protected samples have no gaps left.
2. **Resolution leftovers on ordinary code**: (session 9: the "MSVC-style tables" were tail calls through runtime-filled handler tables, now calls) the remaining unresolved jumps in Qt5Core (`kraftwerk-lift --survey --resolve --survey-promote=win64 --survey-unresolved Qt5Core.dll`); jump tables in functions with unknown callee effects when no convention is given.
3. **MBA (milestone 3)**: the SiMBA simplifiers still take strings internally (only the prover is tree-native); an `mba` dialect if slices need to live in the IR. (MBA over SSE lanes and opaque predicates are done; `KRAFTWERK_MBA_DEBUG=1` shows what is left: on the samples only compiler idioms.) Session 9: `simba::simplify` abstracts shifts right, division and remainder as opaque variables itself (simba-core working tree; Kraftwerk still passes right shifts as inputs, which is equivalent).
4. **Signatures and types** (see docs/webui.md, "Prototypes from the platform headers"): 447 Qt5Core functions (was 498 before the vtable-slot unions of session 9) still look like they take all argument registers, internal functions whose code reaches indirect calls; devirtualizing vtable calls (object types from constructors, vtables from RTTI) would be the sound way. Virtual calls on `this` in methods of classes with an exported vftable are typed (slot prototype); other vtable calls need object types. Struct types: stack objects passed to known struct pointers and pointer parameters of a function's own prototype get field names; globals passed as struct pointers become named objects; C++ class layouts are in no header (they would have to come from analysis).
5. **Housekeeping**: update the private design doc (still named Heber). Done: the remote (github.com/pgarba/kraftwerk, private); SiMBA `core-library` goes to the repo's `main` directly, no pull requests. `papers/` (a PDF the user put there) is untracked: ask before committing it.

## Open questions to settle with the user

- Translate the Sail models automatically into TableGen specs, or use them only as a reference?
- ~~Reuse SiMBA or reimplement?~~ Settled: SiMBA is the user's project; it is reused as a library (`SiMBACore`), with the MLIR-specific slicing in Kraftwerk.
- ~~Public or private repo?~~ Private for now; the blog calls it "opening soon". Ask the user when to open it.
- Is equality saturation fast enough on 300+-node trees?
