# AArch64 support: plan and handoff

Status (session 8, 2026-12-01): decisions settled, A0 done for the pieces
A1-A3 need, A1-A7 done (A3 mostly), see "Progress" below. Branch
`aarch64` (from `main`, which now includes the DEX work).
Read `docs/HANDOVER.md` first (build, rules, NDA), then `docs/design.md` (the
design names AArch64 + NEON as milestone 5), then this file. The "Decisions to
settle" section lists what to confirm with the user before A1.

## Progress (session 8)

Decisions (settled with the user): LLVM MC decoder; arch-neutral core
(no copies); Linux/Android ELF first; flags through `mach.flag` (N=sf,
Z=zf, V=of, C=cf for add / !cf for sub); hand-written semantics with the
Arm ARM pseudocode as reference.

A0 (x86 output byte-identical, checked against a baseline build of
`fe7b035` on 444 lifts of the test inputs in 7 modes plus `--survey`,
`--survey-promote`, `--resolve` surveys of FileCheck and d3d12SDKLayers):
- `Target/Common/SemCore`: the arch-neutral value operations, base class
  of `x86::SemBuilder` and `a64::SemBuilder`.
- `Target/Common/ArchState`: `ArchInfo` (layout, roles, names, types, sp,
  link register, bytes a call pushes) for x86-64 and AArch64; functions
  lifted from AArch64 carry `kraftwerk.arch = "aarch64"` (`archOf(fn)`).
- `Target/Common/Convention`: `Convention` (None, SysV, Win64, AAPCS64)
  and `ConventionInfo` (callee-saved/returned/argument sets, ordered
  argument/result registers, home space, red zone). `x86::parseConvention`
  only accepts x86 conventions; tools use `common::parseConvention` and
  check the architecture.
- PruneState and PromoteStack read both descriptors (they still live in
  `lib/Target/X86` and keep their `x86-` pass names).
- `Target/Common/Lifter`: the lifter driver (discovery, block emission,
  resolver hooks) behind a `FrontEnd` interface; x86 is `X86FrontEnd`.
- `SemanticsCore.td` holds the shared spec language; each architecture's
  `SemanticsBase.td` includes it.
- Not yet: Resolve.cpp, FoldImageLoads, LiftPipeline (C signatures, call
  summaries), the server/Studio, the Disassembler service are still x86.

A1:
- `lib/Target/AArch64`: `Decoder` (LLVM MC, `+all`, per-thread, register
  classification by MC name), `MachineState` (x0-x30, sp, n z c v,
  v0-v31, tpidr_el0, memory), `SemBuilder` (MC operands; helpers decode
  shifts, extends, bitmask immediates, register offsets, bitfields,
  pc-relative values, conditions, NZCV), `AArch64Semantics.td`
  (`kraftwerk-tblgen -gen-a64-semantics`, keyed on MC opcode names, an
  opcode-indexed table is built at run time), the front end.
- 377 MC opcodes: add/sub (all operand forms, flags, carry), logical,
  move wide, bitfields, extr, variable shifts, clz/cls/rbit/rev, madd/
  msub/smaddl/umulh..., sdiv/udiv (x/0 = 0, INT_MIN/-1), csel family,
  ccmp/ccmn, adr/adrp, b/bl/br/blr/ret(aa/ab), b.cond, cbz/tbz, loads and
  stores (ui, unscaled, pre/post, register offset, literal, pairs incl.
  ldpsw and q/d/s), ldar/stlr/ldxr/stxr (store-exclusive always succeeds:
  the single-threaded model of a compiled ldxr/stxr loop), prefetch,
  hints/barriers/PAC hints (identity), brk/udf/hlt (trap), mrs/msr
  (tpidr_el0, nzcv, fpcr, dczid_el0; cntvct as `mach.opaque`), fmov
  gpr<->fp, cnt/addv (popcount idiom).
- `kraftwerk-lift` picks the front end from the image (`--arch=aarch64`
  for `--hex` and `--list-semantics`); `--abi=aapcs64`, `--promote-stack`
  and `--survey[-promote]` work; `--resolve` and `--emulate-loader` are
  refused for AArch64.
- `kraftwerk-difftest` (`tools/kraftwerk-difftest/A64Difftest.cpp`):
  functions against Unicorn ARM64 (CPU max, shared memory as on x86;
  `--abi=aapcs64` compares only what AAPCS64 defines), and `--forms
  --arch=aarch64`: random words decoded by MC (plus mutation and seeds for
  encodings with many fixed bits), one instruction in a page of `ret`s.
  Full run: 1435 encodings of 370 opcodes, 0 failed (store-exclusives are
  left out of forms: without a monitor the hardware fails them).
- Tests: `test/Lift/aarch64-functions.test` (basic.c and
  `test/Inputs/aarch64/more.c`, 37 functions, raw and AAPCS64; the
  `spills` function checks that promotion removes the callee-saved
  stp/ldp), `test/Lift/aarch64-forms.test`; lit feature `aarch64-cross`,
  substitution `%clang-a64`. 59/59 tests pass.
- First real-code survey (Android renderscript `libc.so`, arm64): 2027 of
  2384 functions without gaps; gaps: `svc` (232 functions), NEON (movi,
  orr, dup, ins, umov, addp...), scalar FP (fadd/fmul/fcmp/fcvt...).

A2 (done): no new flag kinds were needed (NZCV is composed from the
checked `mach.flag` definitions), so instead of a second flagcheck the
forms difftest draws a quarter of its register values from flag-boundary
constants (0, ±1, INT_MIN/MAX at 32 and 64 bits...): 270 encodings of the
45 flag-setting and conditional opcodes x 400 trials, 0 failures.
`test/Lift/aarch64-cond.test`: every comparison at 32/64 bits as branch
and select, overflow checks, 128-bit compares on `edge` arguments (raw and
AAPCS64), and the canonical forms: all 36 comparisons become one
`arith.cmpi` without flag ops.

A3 (mostly done):
- Difftest call bridge for AArch64 (callees run in Unicorn from the lifted
  state until they return to x30); `0xADDR` argument kind.
- Stack promotion: a slot that saves the link register (`stp x29, x30`) is
  a save slot like a callee-saved one (with a convention).
- ELF: `R_AARCH64_JUMP_SLOT/GLOB_DAT` imports, PLT stubs (`[bti c] adrp
  x16; ldr x17, [x16, #o]; add x16; br x17`) named after their import,
  `_start` for glibc (`__libc_start_main(main, ...)`) and Bionic (`_start`
  -> `_start_main` -> `__libc_init(.., .., main, ..)`), Arm mapping symbols
  (`$x`, `$d`) ignored (`BinaryImage::addImportThunksA64`,
  `addEntryStubFunctionsA64`; bit-pattern decoding, Support does not link
  MC). Tests `aarch64-elf.test`, `aarch64-ndk.test` (lit feature `ndk`).
- Service/Studio: sessions open AArch64 ELF; the listing uses MC (kinds,
  targets, adr/adrp/literal references); `Session::defaultConvention()`/
  `defaultAbi()` (aapcs64 for AArch64) replace the PE/ELF choices;
  `LiftPipeline` lifts with the AArch64 front end (resolution refused with
  a note), and the C view works: `computeCSignature`, `addCWrapper`,
  `rewriteStateCalls`, `typedImportCall`, `summaryFromPrototype` read the
  descriptors (return register, stack-argument offset, home space, special
  values: tpidr_el0 as a global like fs/gs). AAPCS64 prototypes: 8+8
  argument registers, hidden result pointer in x8 (typed calls with a
  hidden result are not rewritten yet). Toolbar has aapcs64. The patcher
  and the emulator refuse AArch64. x86 service output unchanged (121 C/
  LLVM views of the test inputs and d3d12SDKLayers against the baseline).
  Test `test/Service/aarch64.test`.
- Open: Pseudo C shows addresses of string literals as numbers (check how
  x86 handles rodata strings there), the graph view and Studio in a
  browser were not looked at, the Analysis pass ("Analyze all") was not
  run on an AArch64 binary.

A4 (done except DC ZVA/SYS and FPSR):
- System calls: new op `mach.syscall %nr(%args), %mem` (result, memory):
  the Linux/Android `svc #0` ABI (x8, x0-x5 -> x0; every other register
  is preserved, so lifted code keeps them). Lowers to
  `__kraftwerk_syscall(nr, args...)`; stack promotion treats its arguments
  as escaping pointers. `svc` with another immediate is refused. The
  difftest runs a fake kernel on both sides (Unicorn interrupt hook and the
  same function for the lift): x0 mixes number and arguments, `read` (63)
  also writes the result to [x1].
- LSE atomics: SWP, LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN
  (st* aliases), CAS, all widths and A/L/AL variants, single-threaded. Not
  yet: CASP (register pairs). Unicorn (QEMU 5) computes narrow (w/h/b)
  LDSMAX/LDSMIN wrongly; qemu-aarch64 11.1.3 and the lift agree
  (`test/Lift/aarch64-qemu.test`, lit feature `qemu-aarch64`), so those
  forms are left out of the Unicorn forms run.
- Scalar FP (s/d; FPCR = 0): fadd/fsub/fmul/fdiv/fnmul, fmadd family
  (one rounding), fsqrt/fabs/fneg/fabd, fmin/fmax (NaN-propagating, -0 <
  +0) and fminnm/fmaxnm (quiet NaN loses), fcmp/fcmpe/fccmp to NZCV,
  fcsel, fmov (register, immediate via VFPExpandImm, gpr <-> d/s/h, upper
  half of v), frint{n,m,p,z,a,x,i}, fcvt between h/s/d, fcvt{n,m,p,z,a}
  {s,u} to w/x (rounded, saturated, NaN -> 0) and fixed point,
  {s,u}cvtf (also fixed point). Half-precision arithmetic is not there.
  NaN payloads follow the host where Arm differs; the difftest compares
  NaN results as NaN in forms mode and with the `nan` argument kind.
- Forms: FP edge values (±0, ±inf, NaN, ties, integer boundaries) in a
  third of the vector registers; with `--samples=24000000` all 146 FP
  opcodes get encodings: 433 encodings x 300 trials, 0 failures.
  Function test `test/Lift/aarch64-fp.test` (17 functions, `d`/`s`
  argument kinds for v0-v7); the C view types double/float parameters.
- Android renderscript `libc.so`: 2391 of 2490 functions without gaps
  (was 2027 of 2384); what is left is NEON (movi, orr, dup, ins, umov,
  add, addp, ld1/ld2/st2, cmeq, xtn...) and `sys` (dc zva).

A4 leftovers (done): `sys` (dc zva zeroes its 64-byte block; user-level
cache maintenance is a no-op; anything else is refused), CASP (register
pairs `X0_X1`/`W30_WZR` as one double-width value, the first register low),
LDXP/LDAXP/STXP/STLXP.

A5 (done, `lib/Target/AArch64/AArch64NEON.td`): arrangements as records
(`Arr`: MC suffix, lane width, count), families as loops over the
arrangements they exist in (`kraftwerk-lift --list-mc-opcodes` lists every
MC name; `--list-semantics` warns about unknown ones, a lit test checks).
Integer lanes (add/sub/mul/min/max/abd/halving/saturating, compares with
registers and zero, bitwise, bsl/bit/bif, register shifts with signed
counts, shifts by immediates incl. accumulating, widening shll/ushll/sshll,
narrowing xtn/shrn/saturating, long and wide arithmetic, mla/mls, by-element
mul/mla), moves and immediates (movi/mvni/msl, orr/bic immediate, fmov
vector, dup, ins, umov/smov), permutations (zip/uzp/trn, ext, rev16/32/64,
tbl/tbx with 1-4 registers), reductions and pairwise ops (addv, u/s
max/min, u/s addlv, addp, faddp/fmaxp/..., uaddlp/uadalp), FP vectors
(arithmetic, fused and by element, compares incl. with zero and absolute,
rounding, conversions incl. fixed point, fcvtl/fcvtn, reductions), scalar
forms in SIMD registers, structure loads/stores (ld1-ld4/st1-st4, ld1r,
single lanes, post-index). Helpers in SemBuilder: modified immediates,
lanes by index, (de)interleaving, tables, pairwise/reduce/permute, register
tuples (`Q0_Q1`, wrapping at 31) as one wide value.
- Found on the way: the shared `SemCore::usat` was wrong for 64-bit targets
  (the maximum went through int64; x86 only uses it below 64 bits, its
  output is unchanged); fmin/fmax now return quieted NaNs as Arm does (an
  unquieted sNaN made fmaxnmv reductions wrong, checked with qemu-aarch64).
- Forms: 3276 encodings of 1663 opcodes, 0 failures (NaN results compare
  lane-wise as NaN; store-exclusive pairs are left out like stxr). Function
  test `test/Lift/aarch64-neon.test` (16 functions: -O3 loops and
  intrinsics; `%clang-neon` builds freestanding); -mach-vectorize plus LLVM
  -O2 give vector code again (`llvm.umax.v8i8`).
- Survey of 49 arm64 libraries on this machine (APK libs, glibc-based libs
  from the Steam runtime, NDK and Gecko libs): 79,179 of 79,714 functions
  without gaps (99.3%; 89.4% before A5). Left: rounding shifts (srshl,
  rshrn, ...), sqdmulh, smlal by element, GCS instructions, MTE stg.
- Open: the Pseudo C printer shows vector intrinsics as UNSUPPORTED(...)
  (also for x86 SSE code); some lane code stays scalar after
  -mach-vectorize (saxpy's fma); half-precision vectors.

A6 (done for tables, constant targets, opaque predicates and MBA):
- `liftFunctionResolved` lifts with the image's front end (`liftForArch`);
  `--resolve` works in kraftwerk-lift, the difftest and LiftPipeline.
- Jump-table entries may now go through any chain of extensions,
  truncations and shifts/multiplications by constants between the load and
  the add of the base, evaluated exactly per entry; 8/16-bit entries are
  accepted (AArch64: `base + (zext(load8(table + idx)) << 2)`, sxtb/sxth
  forms). x86 output unchanged (444 lifts, d3d12SDKLayers resolve survey).
- `test/Lift/aarch64-resolve.test` (tables against Unicorn, raw and
  AAPCS64), `test/Lift/aarch64-obf.test`: our own protector-style sample
  (`test/Inputs/aarch64/obf.c`: MBA, opaque predicates incl. through the
  stack, flattening, string decryption) passes the difftest with --resolve
  --mba; MBAs simplify (`mba_add` -> `x1 + x0`), opaque predicates are
  proven and their junk disappears.
- Open: control-flow flattening stays a state machine (exact; unflattening
  would be new work for both architectures); a switch's default edge stays
  a jump_indirect even when the table covers the whole proven index range
  (both architectures; proving it dead would make `unresolved` 0 there).

A7 (done, see docs/webui.md "Android native libraries and JNI"): native
libraries of an APK open from the DEX view; RegisterNatives tables and
Java_* exports get names and JNI prototypes; ELF RELATIVE/ABS64 relocations
are applied at load (pointer tables in shared objects used to read as 0).
Also fixed on the way: SiMBA's Z3 prover aborted the process on
expressions with bit-index variables (x0[31], from its shift handling):
`getZ3ExprFromString` now throws z3::exception (callers abstain) instead of
report_fatal_error/exit (simba-core `ShuttingYard.cpp`, uncommitted there).

After A7, on protected-library-style flattening: a table index spilled to the
stack becomes constant only after stack promotion, so the read-only table
load (FoldImageLoads) runs again after it in the resolver's simplification;
before, a `br` to the next instruction (0xa3c04 in `the protected function`) stayed
unresolved and the lift ended there (~1500 instead of ~32600 instructions).
What is left there are dispatchers whose state comes from calls or memory
(`w19 = w6 + w21 + 0x5fa; blr x9; br table[w19]`): the next step is a
path-sensitive state analysis (or emulation of the dispatcher), not a fold.

Dispatcher work (session 9), in the order it was found necessary:
- Stack promotion gave up on the whole function: the frame address is
  hidden. PromoteStack now (a second analysis, kept when it promotes more;
  the first is the old one, so compiled code never regresses) tracks stack
  addresses parked in stack slots (pointer-sized loads take the stores that
  reach them along the memory tokens), proves MBA-encoded `sp + key` with
  Z3 under the ABI's stack alignment (`PromoteStackOptions::
  proveStackOffset`, `mba::proveStackOffset`: `(s ^ K) + ((s << 1) & M)` is
  `s + K` only because sp is 16-byte aligned), and treats a stack address
  times / divided by a runtime value or subtracted from one (key - &local,
  a checksum in a global) as a hash. A parked pointer in a slot outside
  code can reach escapes; an escaped address far outside any frame (an
  encoded one) escapes every slot: the old analysis promoted through it and
  lost a store (test/Lift/aarch64-hidden-stack.test). the protected function: 0 -> 335
  promoted slots.
- The resolver runs the MBA pass before promotion with --mba
  (`ResolveOptions::mbaPass`); SiMBA results are cached process-wide by
  canonical text (each iteration lifts the same code again: 50 s -> 2 s per
  iteration). SiMBA's GeneralSimplifier indexed past its linear
  combinations (vnumber 0, short combinations): returns early now
  (simba-core).
- Exact target sets (`ValueSets` in Resolve.cpp): the values of a jump
  target over constants and read-only tables, block arguments iterated to a
  fixed point; complete sets drop the switch default in the final lift
  (only at a fixpoint, where the final lift is the analysed one). Partial
  sets (unknown leaves left out) are tried when nothing else gives targets.
- Result on the protected function (--resolve --mba --abi=aapcs64): 23 iterations, 370
  tables, 71 constant targets, 7 proven opaque predicates, ~7 minutes; no
  exact sets: the dispatcher state merges, at a block with 47
  predecessors, values that are call results on some edges (x6, x13 after
  blr) and entry values. Exact sets need the dispatcher duplicated per
  incoming case (path sensitivity), the next step.
- Later in session 9 (KRAFTWERK_VSA_DEBUG / KRAFTWERK_VSA_TRACE=ADDR /
  KRAFTWERK_RESOLVE_TARGETS print failures, chains and decisions):
  - A select is the union of its values whatever its condition: the value
    sets no longer follow the condition (`cmp x1, #0; cinc w8, w8, eq` on an
    argument picks one of two table entries). The jumps of the shared
    dispatch table now get their exact two targets instead of the whole
    table: the protected function lifts 33,418 instructions (78,118 before: entries
    meant for other jumps, such as the middle of the jump's own block,
    entered code at false points) and 163 unresolved jumps (194), in 25 s
    instead of 51 s without --mba (2 min instead of 5.5 with it).
  - Stack loads in value sets: a load from entry sp + c takes the values
    of the stores to that slot along the memory token (merges, back edges
    of sp, stores to other slots); a call, an overlapping store or the
    entry state stops it. Stores through pointers not derived from sp are
    assumed not to hit the slot, so such sets give targets but never a
    complete set (the jump keeps its fallback). mach.concat is evaluated.
  - What is left is not a merge that path sensitivity would undo: the
    traced chains end in a 256-byte table on the stack filled and swapped
    by an RC4-like loop (`ldrb w16, [x13, x12]; strb w15, [x13, x12]` at
    0x9AFE0) from which the dispatcher derives its state. Statically that
    is a key-dependent value; if the key is constant, concrete emulation
    from the entry (as a source of extra targets, the jump keeping its
    fallback) is the way to reach the rest. FunctionEmulator is x86-only so
    far; calls out of the function (some states come from call results)
    are the open design question.
The AArch64 difftest maps pages below vm.mmap_min_addr (shared objects
linked at 0) in Unicorn only.

Open after A7: Mach-O and PE ARM64, the Pseudo C printer for vector
intrinsics, switch defaults of complete tables, half-precision vectors.

## Goal

Lift user-mode AArch64 (A64) code to the `mach` dialect with the same guarantees
as x86-64: exact semantics checked against an emulator, the same cleanup
pipeline (state pruning, stack promotion, image constants, vectorization), LLVM
IR / Pseudo C output, control-flow resolution and MBA/opaque-predicate removal.
Inputs: ELF (Linux, Android `.so` from APKs), later Mach-O (iOS/macOS) and PE
(Windows on ARM). Out of scope for now: SVE/SME, AArch32/Thumb, EL1+ code.

## What exists and what is x86-specific

Arch-neutral already:

- `mach` dialect (`include/kraftwerk/Dialect/Mach/MachOps.td`): slices, memory
  token, `mach.flag` with lazy flags, `concat`/`bitcast` lanes, `opaque`,
  `call`, `jump_indirect`. Export to LLVM (`lib/Conversion/MachToLLVM`),
  `-mach-vectorize`, the token-order check.
- MBA stack (`lib/MBA`, `lib/Service/LLVMMBA.cpp`), Z3 provers, the store
  forwarding canonicalization, LLVM-level cleanups, the Pseudo C printer
  (works on LLVM IR; register names in prototypes are x86 though).
- `BinaryImage` already has `Arch::AArch64`, reads ELF/COFF/Mach-O through
  LLVM's object library; LLVM is built with the AArch64 target, so the MC
  disassembler and assembler are available (`libLLVMAArch64Disassembler.a`).

x86-specific (to split or duplicate):

| Piece | Where | What is x86 about it |
| --- | --- | --- |
| Decoder | `lib/Target/X86/Lifter.cpp`, `lib/Service/Disassembler.cpp` | Zydis everywhere |
| Machine state | `include/kraftwerk/Target/X86/MachineState.h` | fixed arrays: 16 GPRs, 6 flags, xmm/ymmh, fs/gs; `kMemIdx` layout |
| Semantics DSL | `include/kraftwerk/Target/X86/SemanticsBase.td`, `lib/Target/X86/SemBuilder.cpp`, `utils/kraftwerk-tblgen` (`-gen-x86-semantics`) | operand patterns (`r`, `m`, `x`, `y`...), sub-register writes, legacy/VEX modes; the expression core (`bind`, `set`, `lanes`, arith ops) is generic |
| Lifter driver | `lib/Target/X86/Lifter.cpp` | block discovery, calls/returns via rsp and the stack slot, `int 0x29`, rep loops |
| Conventions | `include/kraftwerk/Target/X86/Passes.h` (`Convention`), `PruneState.cpp`, `PromoteStack.cpp` | SysV/Win64 register sets, return address on the stack, rsp tracking |
| Resolution | `lib/Target/X86/Resolve.cpp` | mostly generic (range analysis, edge/path provers); table shapes and the stub lifting are x86 |
| Difftest/flagcheck | `tools/kraftwerk-difftest`, `tools/kraftwerk-flagcheck` | Unicorn x86, the host-CPU reference (inline asm), Zydis encoder for forms |
| Studio | `lib/Service/{LiftPipeline,Disassembler,Patcher,FunctionEmulator}.cpp`, server | Zydis listing, x86 conventions in the UI, the patcher re-encodes x86 |
| Entry stubs/imports | `BinaryImage::addImportThunks`, `addEntryStubFunctions` | `jmp [rip+x]` thunks, `_start` register tracking |

Tools available on this machine (checked 2026-12-01): `clang --target=aarch64-linux-gnu`
builds objects and `-nostdlib -static -fuse-ld=lld` executables (no AArch64
sysroot, so no libc programs); Android NDK r30 (`~/Android/Sdk/ndk/30.0.16248370`,
arm64 sysroot, API 21-37) builds real `.so`/executables; Unicorn 2.1.4 has
`UC_ARCH_ARM64`; `qemu-aarch64` (user mode) is installed. Capstone 5 has
`arm64.h` (alternative decoder).

## Decisions to settle with the user (recommendations first)

1. **Decoder**: LLVM's AArch64 MC disassembler (recommended: already linked,
   complete for A64 incl. NEON/LSE/PAC/BTI, gives an opcode enum and typed
   operands; the same library assembles forms for the difftest). Alternatives:
   Capstone 5 (installed, friendlier operand API, but another decoder to trust)
   or our own decoder generated from Arm's machine-readable spec (exact, a lot
   of work).
2. **Semantics source**: hand-written TableGen `Sem` records keyed by MC opcode
   groups, checked against Unicorn and `qemu-aarch64`, with Arm's ASL
   pseudocode (Arm ARM / the machine-readable spec) as the reference
   (recommended, same as x86). Generating from ASL or Sail ARM is the open
   question already in `docs/design.md`.
3. **Flags**: reuse `mach.flag` (recommended). N = `sf`, Z = `zf`, V = `of`;
   C = `cf` for additions and `!cf` for subtractions (Arm's carry is "no
   borrow"). The existing canonicalizations then turn `cmp; b.ge` into
   `cmpi sge` without new patterns (`!cf(sub)` folds to `uge`). Alternative:
   new `FlagKind`s `n, z, c, v` with their own folders and checks.
4. **Refactoring shape**: split `Target/X86` into an arch-neutral core
   (`Target/Common`: state descriptor, SemBuilder core, lifter driver,
   prune/promote/resolve on a convention descriptor) plus `Target/X86` and
   `Target/AArch64` (recommended), versus copying the x86 code (faster start,
   two copies of resolution and stack promotion to maintain).
5. **Priorities**: Linux/Android ELF first (recommended; ties in with the DEX
   front end: `lib/arm64-v8a/*.so` in APKs), then Mach-O, then PE ARM64.
6. **Obfuscated AArch64 samples**: which ones (OLLVM-style builds, commercial
   protectors under NDA in `corpus-private/`)? Without samples, we build our
   own (as `test/Inputs/dex/Obf.java` for DEX).

## Phases

Each phase ends with lit tests and, where it applies, the difftest.

### A0: arch-neutral core (refactor, no new features)

- `ArchState` descriptor: the list of state values (name, type, role: GPR,
  flag, vector, special), the stack pointer, the return mechanism (stack slot
  vs link register), the memory token index. `x86::MachineState` becomes its
  x86 instance; block arguments and `--state-wrapper` follow the descriptor.
- `SemBuilder` split: expression core (bind/set/lanes/arith/flags/memory) and
  an operand model per architecture; `kraftwerk-tblgen` gets a shared
  expression emitter and per-arch operand matchers.
- `Convention` becomes a descriptor (argument, return, callee-saved registers,
  stack argument area, red zone, return address location); PruneState,
  PromoteStack and Resolve take it instead of the x86 enum.
- `Disassembler` (service) becomes an interface (`Zydis`, later `LLVM-MC`).
- Done when: all 52 existing tests pass unchanged and `--survey` numbers on
  the LLVM tools are identical.

### A1: decoder, state, integer core

- `lib/Target/AArch64`: LLVM MC decoding (`MCDisassembler` + `MCInstrInfo` +
  `MCInstPrinter` for the listing), the AArch64 `ArchState`: X0-X30, SP, NZCV
  (4 flags as above), V0-V31 (128-bit), TPIDR_EL0 (thread pointer, like the
  fs base), FPCR/FPSR (FPCR read as default round-to-nearest like MXCSR).
  W registers are 32-bit views that zero the upper half on write; XZR/WZR
  read zero and drop writes; SP vs XZR depends on the encoding (MC tells).
- Semantics (`lib/Target/AArch64/AArch64Semantics.td`): MOVZ/MOVN/MOVK, ADD/SUB
  (immediate, shifted and extended register, flag-setting forms), logical
  (immediate bitmasks decoded by MC), bitfield (UBFM/SBFM/BFM and aliases),
  EXTR, shifts/rotates by register, MADD/MSUB/SMULL/UMULL/SMULH/UMULH, SDIV/
  UDIV (division by zero is 0, no trap), CLZ/CLS/RBIT/REV*, CSEL/CSINC/CSINV/
  CSNEG, CCMP/CCMN, ADR/ADRP, loads/stores (unsigned offset, unscaled, pre/post
  index with writeback, register offset with extend, LDP/STP, sign-extending
  loads, LDR literal), B/BL/BR/BLR/RET, B.cond, CBZ/CBNZ, TBZ/TBNZ, NOP/HINT
  (BTI, PAC hints as no-ops; PACIASP/AUTIASP modelled as identity, noted).
- Studio listing for AArch64 ELF through the LLVM-MC disassembler.
- Done when: `test/Inputs/basic.c`/`more.c`-style functions built with
  `clang --target=aarch64-linux-gnu -O2 -nostdlib -static` lift without gaps
  and pass a Unicorn ARM64 difftest (registers, NZCV, stack, scratch memory).

### A2: flags, conditions, flagcheck

- Condition codes (EQ..LE, AL/NV) from N/Z/C/V; CCMP/CCMN as selects of the
  immediate NZCV; ADC/SBC/ADCS/SBCS; NGC/NEG aliases.
- `kraftwerk-flagcheck --arch=aarch64`: every flag-producing form at 32 and 64
  bits against Unicorn (as the 177k x86 checks).
- Difftest `--forms` for AArch64: forms assembled with the LLVM MC assembler
  from operand templates, random registers/immediates, compared with Unicorn.
- Done when: forms and flagcheck have 0 failures.

### A3: conventions, calls, cleanup pipeline

- AAPCS64 descriptor: args X0-X7/V0-V7, result X0(/X1)/V0, callee-saved
  X19-X28, X29 (FP), the low 64 bits of V8-V15, X30 return address (link
  register: no stack slot), SP 16-byte aligned, no red zone on Linux (Apple
  has 128 bytes; Windows ARM64 has its own variant: separate descriptors).
- Calls: BL with LR, tail calls (B to a function), `ret` through X30, PLT
  stubs (`adrp x16, page; ldr x17, [x16, off]; add x16, ...; br x17`) as import
  thunks with names; `_start` detection (`bl __libc_start_main` with X0 =
  main) in `BinaryImage::addEntryStubFunctions`.
- PruneState/PromoteStack/FoldImageLoads with the descriptor (stack frames are
  `stp x29, x30, [sp, -N]!` + `mov x29, sp`); literal pools and ADRP+ADD/LDR
  pairs folded as image constants.
- `--abi=aapcs64` in `kraftwerk-lift`, the server and the toolbar (chosen from
  the binary: see `web/src/store.ts` `loadSession`); Pseudo C with AArch64
  register names in prototypes.
- Done when: the A1 corpus under `--abi=aapcs64` passes the difftest with
  promoted stacks, and Pseudo C of the test functions reads like the source.

### A4: coverage on real code

- Atomics: LDXR/STXR/LDAXR/STLXR (single-threaded semantics: the store
  succeeds, status 0), LSE (CAS, SWP, LDADD...), barriers as no-ops; system:
  MRS TPIDR_EL0, MRS of ID/FPCR/FPSR (opaque or modelled), DC ZVA (zeroes the
  block), SVC (stub, like `int` on x86).
- Scalar FP: FADD/FSUB/FMUL/FDIV/FSQRT/FMADD..., FCVT* (Arm's saturating
  conversions differ from x86: NaN -> 0, saturation), FCMP/FCCMP to NZCV,
  FCSEL, FMOV, SCVTF/UCVTF.
- Survey (`--survey`) on: NDK-built test programs, `.so` files from APKs on
  this machine (`lib/arm64-v8a`), Android system images if present
  (`~/Android/Sdk/system-images`), qemu-run static binaries.
- Done when: >= 99.9% of functions in that corpus lift without gaps (the x86
  bar), unsupported mnemonics ranked.

### A5: NEON

- Integer NEON through the `lanes` DSL (ADD/SUB/MUL/MLA, saturating forms,
  shifts incl. narrowing/widening, compares, TBL/TBX, ZIP/UZP/TRN/EXT, DUP/INS/
  UMOV, ADDV/UMAXV reductions, CNT, structure loads LD1-LD4/ST1-ST4), then FP
  vectors. `-mach-vectorize` should apply unchanged (lanes are `mach.concat`).
- Difftest: Unicorn ARM64 (QEMU 5) for NEON; cross-check odd results with
  `qemu-aarch64` (newer QEMU) as the x86 work did with the host CPU.
- Done when: auto-vectorized loops (`-O3`) and intrinsics tests pass.

### A6: resolution and deobfuscation on AArch64

- Jump tables: `adr x, table; ldrb/ldrh w, [x, w, uxtw]; add x, base, w, sxtb #2;
  br x` (compiler shapes for byte/half/word tables), computed `br` from
  constants, constant branches; the generic resolver with AArch64 table
  matchers and stub lifting.
- MBA/opaque predicates: arch-neutral already; check the cones look the same
  after AArch64 lifting (CSEL-heavy code produces `arith.select`, which the
  prover supports).
- Obfuscated sample(s): our own (control-flow flattening, MBA, opaque
  predicates, encrypted strings in C, built with the NDK) plus whatever the
  user provides; an emulated difftest of the deobfuscated lift.
- Done when: the sample lifts without unresolved jumps and passes the difftest.

### A7: Studio and the DEX link

- Studio: AArch64 listing, graph view (branch kinds from MC), lift options,
  emulator pane through Unicorn ARM64. The patcher stays x86-only at first.
- APK: list `lib/<abi>/*.so` in the DEX session and open one as a native
  session (or side by side); JNI entry points (`Java_*` exports,
  `JNI_OnLoad`/`RegisterNatives` tables) named and typed (`JNIEnv*`,
  `jobject`...), so native methods link to their Java declarations.
- Done when: an APK's arm64 `.so` opens from the DEX view and its JNI
  functions lift to readable Pseudo C.

## Test strategy

- Inputs: C sources in `test/Inputs/aarch64/` built in the tests with
  `clang --target=aarch64-linux-gnu -O2 -nostdlib -static -fuse-ld=lld` (no
  libc needed; feature `aarch64-cross` in `lit.cfg.py`), the NDK for anything
  needing libc (feature `ndk`).
- References: Unicorn ARM64 for functions and forms (same harness design as
  x86: map image, stack and scratch at the same addresses, random state,
  compare registers/NZCV/memory); `qemu-aarch64` for whole programs and as a
  second opinion where QEMU 5 inside Unicorn is suspect.
- Keep every x86 test green after each phase (A0 especially).

## Code layout (proposed)

```
include/kraftwerk/Target/Common/   ArchState, Convention descriptor, SemBuilder core
lib/Target/Common/                 lifter driver, PruneState, PromoteStack, Resolve core
include/kraftwerk/Target/AArch64/  AArch64 state, decoder wrapper, semantics base .td
lib/Target/AArch64/                Lifter, AArch64Semantics.td, conventions, table matchers
utils/kraftwerk-tblgen             -gen-aarch64-semantics (shared expression emitter)
tools/kraftwerk-difftest           --arch=aarch64 (Unicorn ARM64)
tools/kraftwerk-flagcheck          --arch=aarch64
test/Lift/aarch64-*.test, test/Inputs/aarch64/
```

## Risks

- A0 touches the most tested code (resolution, stack promotion): do it in
  small steps with the full suite and the `--survey`/Saturn baselines.
- Unicorn 2.1.4 is QEMU 5: newer extensions (LSE2, some PAC/BTI behaviour,
  FEAT_FlagM) may be missing or wrong; plan for `qemu-aarch64` cross-checks.
- Pointer authentication: modelling PAC* as identity is exact only when keys
  are absent (user-mode Linux without PAC enabled, or emulators); note it in
  diagnostics when PAC instructions appear.
- LLVM MC opcode enums change between LLVM versions; key semantics on
  opcode names through TableGen, not numeric values (LLVM is pinned at 23.1.6
  anyway).

## Starting the fresh session

1. Build as in `docs/HANDOVER.md` ("Starting a new session"); run
   `ninja -C build check-kraftwerk` (52 tests at the end of session 7).
2. Settle the six decisions above with the user.
3. Start A0 with the `ArchState` descriptor and the `Convention` descriptor
   (the two pieces everything else depends on), keeping x86 behaviour
   byte-identical (compare `kraftwerk-lift --emit=mach` output on the test
   inputs before and after).
