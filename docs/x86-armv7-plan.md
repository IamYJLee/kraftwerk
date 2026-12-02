# 32-bit x86 (i386) and ARMv7 support: plan

Status (2026-12-02): P0 (for i386), X1 and X2 mostly done, see Progress. Read `docs/HANDOVER.md`,
`docs/design.md` and `docs/aarch64-plan.md` first: the AArch64 work made
the core arch-neutral (`ArchInfo`, `ConventionInfo`, `FrontEnd`, `SemCore`)
and both new targets plug into it the same way. "x86" here means 32-bit
x86; x86-64 is done.

## Decisions to settle (with the user, before P0)

1. Order. Recommended: P0, then i386 (X1-X5), then ARMv7 (R0-R6). i386
   reuses the Zydis front end and most of `X86Semantics.td` and has a test
   program built for both 32 and 64 bit (same source: compare the lifts
   function by function); it shakes out the 32-bit core before ARMv7 adds
   a new decoder, two instruction sets and predication.
2. Register width: 32-bit values (i32 GPRs, addresses zero-extended to the
   64-bit memory model at each access, so address arithmetic wraps at
   2^32) — recommended, C output reads `uint32_t` — or i64 containers with
   truncation everywhere.
3. x87: exact 80-bit model (`f80`, `long double` in C, checked against
   Unicorn) — recommended — or f64 (simpler, wrong in the last bits).
4. Platforms: Linux/Android ELF32 first, then Windows PE32 (no unwind
   tables: function starts from exports, calls and prologues; SEH through
   fs:[0]).
5. ARMv7 needs LLVM rebuilt with the ARM target (the build has X86 and
   AArch64 only); same version (23.1.6), keep the current install until
   the new one builds.

## Progress

Decision taken without the user (they asked to continue without waiting):
i386 first; registers as 64-bit containers holding zero-extended 32-bit
values (the x86-64 layout as is: the x86-64 semantics already write 32-bit
results that way, every pass keeps working) instead of the plan's i32
registers; exact x87 (f80).
- `Arch::X86_32` ("i386", pointerBytes 4, callPushBytes 4), ELF32 i386
  (`Triple::x86`, REL relocations: RELATIVE in place, R_386_32 S+A,
  JUMP_SLOT/GLOB_DAT imports, PLT `jmp [abs]` and PIC `jmp [ebx+d]`),
  glibc `_start` (main from the pushed arguments), `Convention::Cdecl`
  (ebx/esi/edi/ebp preserved, eax/edx and st0 results, stack arguments).
- Front end: Zydis 32-bit mode; 4-byte return addresses; jump/call targets
  widened. Addresses wrap at 32 bits in the lift; PromoteStack removes the
  wrap of containers and stack arithmetic (`unwrapI386Addresses`: no address
  computation crosses 4 GiB, assumed) and keeps stack addresses through
  32-bit truncation and extension.
- x87 (`lib/Target/X86/X87.cpp`): logical st0-st7 in xmm8-15 (unused on
  i386), the control word in r8, C0-C3 in r9-r12 (state names st0.., fpcw,
  c0..); push/pop rotate like the physical registers, so TOP needs no
  state. Loads/stores of all widths, integer conversions with the control
  word's rounding (the fnstcw/fldcw idiom folds), arithmetic with reversed
  and popping forms, compares (fnstsw, fcomi), fxch, fcmov, constants.
  Not modelled: TOP in fnstsw, tags, exception flags, precision control,
  rounding control for arithmetic and fst.
- C views: stack arguments become parameters (the wrapper stores them into
  a stack of its own, LLVM forwards them), typed from prototypes (JNI);
  float results from st0 (`long double`; a function that leaves st0 as it
  found it returns no float); the control word is the ABI default
  (0x37f); `long double` in the C printer.
- Difftest: Unicorn 32-bit mode (stack/scratch below 4 GiB, cdecl stack
  arguments, x87 compared through the physical registers and TOP).
- test/Lift/i386.test. Surveys: the i386 Android libraries lift 98.9-100%
  of their functions without gaps (the gaps were x87 before X2).
- PIC: `call $+5; pop` is a push, `call __x86.get_pc_thunk.REG` (by its
  bytes) is REG = return address; GOT slots of symbols the image defines
  hold their address (GLOB_DAT/JUMP_SLOT), and .got/.data.rel.ro (RELRO)
  fold as read-only.
- Stack realignment: `PromoteStackOptions::entryAlign/entryBias` (System V
  i386 ELF: 16 and 12) keep `and esp, -16` at known offsets; the i386
  address unwrapping rebuilds 32-bit esp computations (+/- c, & -2^k) in
  64 bits.
- stdcall/fastcall: the callee's `ret N` (read from its code along direct
  branches) is recorded on the call (`kraftwerk.pops`) and balances the
  caller's esp. PE32 loads; Win32 decorations (_f@8, @f@12) resolve
  undecorated and print as C names. The difftest's call bridge and native
  fault guard work in 32-bit mode.
- fastcall/thiscall: ecx/edx read on entry are 32-bit parameters; the
  `; C signature:` line lists stack parameters (names from prototypes).
- Win32 imports: stdcall pop counts from the Windows prototypes
  (`x86::setImportPopsHook`, set by Session; C runtime DLLs and variadic
  functions pop nothing), at lift time for `call [slot]` and in stack
  promotion (`PromoteStackOptions::callPops`) for targets that become an
  import slot load after state pruning (`call esi`); calls typed from the
  Windows headers; `@N` decorations dropped from import names.
- JNI (all architectures): calls through the JNIEnv function table
  (`load(load(env) + slot * pointer size)`, env the parameter or its stack
  slot) print as `(*env)->GetStringUTFChars(env, ...)` with the jni.h
  prototype (`lib/Service/JNITable.inc`, generated from the NDK jni.h by
  `utils/gen-jni-table.py`).
- RELRO (.got, .data.rel.ro) folds as read-only on every ELF target now
  (checked against the x86-64 baseline: FileCheck gains a jump table in
  .data.rel.ro and loses 109 memory operations after promotion; .got slots
  of imports stay excluded).
- GOT slots (GLOB_DAT/JUMP_SLOT) of symbols the image defines hold their
  address on every ELF target (the local definition; interposition is not
  modelled): test/Lift/got.test.
- ARMv7, started (session 9):
  - R0: LLVM 23.1.6 with ARM in `~/llvm/23.1.6/build-arm`,
    `install-arm`; kraftwerk `build-arm` against it (the ARM front end is
    built when LLVM has the target: `KRAFTWERK_HAVE_ARM`); x86 output of
    both builds identical.
  - State `Arch::ARM` (r0-r14 in 64-bit containers, n z c v q, d0-d31,
    tpidruro), `Convention::AAPCS` (soft-float), ELF ARM loading (REL,
    GOT, Thumb functions via SF_Thumb and mapping symbols).
  - R1/R2 first pass (`lib/Target/ARM`): MC decoding of A32/T32 (Thumb IT
    state reset for non-sequential decodes), control flow from the MC
    descriptions, predicated instructions as blocks of their own; integer
    semantics (data processing with shifter carry and flags, loads and
    stores in the Thumb/T2 forms, push/pop/ldm/stm, branches, calls,
    interworking, cbz, tbb/tbh, extends, bitfields, multiplies, division,
    exclusives). Surveys of the APKs' armeabi-v7a libraries: 1522 of 1839
    and 29 of 29 functions without gaps (VFP/NEON missing).
  - R3 difftest (`tools/kraftwerk-difftest/ArmDifftest.cpp`, state
    wrapper `arm::StateLayout`): Unicorn Cortex-A15 in A32 or T32 per
    function, image/stack/scratch below 4 GiB shared with the JIT, call
    bridge, fault guard; `--abi=aapcs` compares r0/r1, r4-r11, sp, d8-d15.
    It found: ubfx/sbfx width (MC stores width-1), A32 modified
    immediates (kept encoded: rotate, carry), A32 addressing modes 2/3
    (imm12, reg+shift, pre/post, halfword/dual), register-shifted
    operands. `test/Lift/arm.test` (REQUIRES: arm): 12 functions exact
    as Thumb-2 and A32, plain and with AAPCS + resolve.
  - Forms mode (`--forms --arch=thumb|a32`): random encodings, one
    instruction each; unsupported opcodes are counted, not failed. All
    sampled encodings pass (2197 T32 / 1433 A32 at 10 variants). Fixed on
    the way: predicated instructions without semantics are reported (were
    a jump to themselves), fall-through keeps the instruction set,
    register-shift and T32 modified-immediate carries, long multiply
    operands/flags, ldrd/strd/ldrex/adr/ldm forms, A32 T and PRE_IMM forms.
  - State: n z c v q, GE0-GE3 (parallel add/subtract, sel) and FPSCR's
    n z c v qc as flags (indices 15-28), d0-d31 (29-60), tpidruro (61).
  - Integer ISA complete for user code: ldm/stm in all modes, ldrexd,
    mrs/msr (APSR; mrs reads user mode), rrx, rsc, rbit/rev16/revsh,
    extend-and-add, pkh, ssat/usat (16), Q arithmetic, the DSP multiplies
    (smulxy/smlaxy/smulw/smlaw/smlalxy, dual, smmul*, umaal), usad8(a),
    parallel add/subtract with GE and sel, mrc tpidruro, hints, traps,
    swp. Left out: system instructions (cps, banked registers, coprocessor
    transfers other than tpidruro, setend).
  - VFP (lib/Target/ARM/Semantics.cpp): arithmetic (fused and unfused
    multiply-accumulate), compares into FPSCR and vmrs APSR_nzcv,
    vmrs/vmsr fpscr, conversions (precision, half, integer, fixed point),
    vmov forms, vldr/vstr, vldm/vstm (and the X forms), lane moves, vdup,
    immediates. Shared FP helpers moved from the AArch64 builder to
    SemCore (frint, fcvtInt, itofp, fcmp, fabs).
  - NEON (lib/Target/ARM/Neon.cpp): every Advanced SIMD instruction of
    ARMv7 (1043 T32 / 913 A32 opcodes in the forms run), dispatched on the
    printed mnemonic and data type; FP lanes with the Standard FPSCR value
    (flush to zero, default NaN), saturation sets QC; vrecpe/vrsqrte with
    the architected estimate algorithms; vld1-4/vst1-4 from the printed
    register list and addressing.
  - Validation: forms mode passes every sampled encoding (about 10000 at 6
    variants); test/Lift/arm.test also runs compiled VFP/NEON code
    (softfp, auto-vectorized and intrinsics) plain and with AAPCS +
    resolve.
  - Loading and discovery: the fall-through keeps the instruction set;
    direct call targets record theirs (blx switches) for stripped
    libraries; .plt is A32; A32 PLT entries name their imports, and
    entries whose slot holds a local function are aliases of it.
  - Noreturn imports (all architectures): __stack_chk_fail, abort, exit,
    __cxa_throw, the libc++/libstdc++ __throw_* helpers, ... end the
    block (ARM literal pools follow such calls). The armeabi-v7a
    libraries now lift without gaps: 1790/1790, 117/117, 29/29, 4/4.
  - Table tail calls (all conventions): an unresolved jump through
    load(base + k) (base loaded or an argument) with sp and lr at their
    entry values becomes call + return after stack promotion
    (x86-tail-calls), so `return (*env)->NewStringUTF(env, ...)` and
    vtable tail calls get signatures.
  - AAPCS typing: soft-float register assignment for prototypes (64-bit
    values in even/odd pairs, long/size_t/pointers 32-bit), r0:r1
    results; the __aeabi_* run-time helpers as known prototypes; calls
    through PLT entries use the import's prototype for the arity.
  - Studio: ARM listing (A32/T32, IT blocks, literal references, calls
    into the PLT named); RegisterNatives tables with 4-byte entries and
    Thumb code pointers.
  - Hard float: `Convention::AAPCSVFP` (`aapcs-vfp`), the default when the
    ELF header has EF_ARM_ABI_FLOAT_HARD: d0-d7 (s0-s15) arguments with
    back-filling of single-precision slots, results in s0/d0; variadic
    functions keep the base standard. Difftested (results in d0-d3
    compared).
  - Records: returned through a pointer in r0 when over 4 bytes, in r0
    otherwise; records up to 4 bytes passed in one register.
  - 64-bit results on 32-bit targets (r0:r1, eax:edx): from the function's
    own prototype, a callee returning 64 bits, the two halves of one value,
    or multi-word arithmetic (the high word from the carry of the low
    word's add/sub or from the high half of the low word's product); the
    C signature then returns i64 and the high word's inputs are
    parameters.
  - Fixed on the way: ARM's special state value for the C wrapper is
    tpidruro (the x86 fs/gs indices hid d9/d10 from signatures).
  - Studio on an ARM APK checked through the API: native libs, open,
    functions, listing, JNI C views with the DEX prototypes. Fixed: own
    prototypes with 64-bit parameters in register pairs (jlong in r2:r3
    as one parameter) and stack parameters (32-bit targets: the wrapper
    takes them and fills a stack of its own; ARM slots 4 bytes, 64-bit
    values 8-byte aligned); Itanium manglings without a return type keep
    the computed result.
  - Next: obfuscation work on ARM samples when there are any.

## Material

- An ELF i386 executable whose x86-64 twin is in the upload cache (same
  program); i386 Android libraries (`lib/x86`) and `armeabi-v7a` libraries
  in the two test APKs (4 and 1 per ABI); FileCheck/clang can be built for
  i386 and armv7 for surveys; test inputs compile with
  `--target=i386-linux-gnu` / `--target=armv7a-linux-gnueabi` (`-mthumb`).
- References: Unicorn (`UC_MODE_32`; `UC_ARCH_ARM` with `UC_MODE_ARM` /
  `UC_MODE_THUMB`), qemu-i386 and qemu-arm as second references (as
  qemu-aarch64 was for A5).
- No protected 32-bit samples yet: ask the user whether there are any
  (they decide how much X5/R6 obfuscation work is worth).

## P0: the 32-bit core (shared)

- `ArchInfo`: pointer width; `Arch::X86_32`, `Arch::ARM`; value types per
  role (GPRs i32). `mach.load`/`mach.store` take i64 addresses: a 32-bit
  front end zero-extends; FoldImageLoads, PromoteStack (slot width 4,
  push/pop 4, `callPush` 4), PruneState and Resolve read the width from
  `ArchInfo` instead of assuming 8.
- `BinaryImage`: ELF32 (check the loader paths), PE32 (optional header,
  base relocations; `.pdata` absent), relocations `R_386_RELATIVE`/`32`,
  `R_ARM_RELATIVE`/`ABS32`/`JUMP_SLOT`; JNI tables with 4-byte pointers
  (`addJNIEntryPoints` takes the pointer size; ARM code pointers carry the
  Thumb bit).
- C signatures, prototypes and summaries for ILP32 (`long` and pointers 4
  bytes, 64-bit values in register pairs: edx:eax, r0:r1).
- Studio/server: the Disassembler service and listing by architecture
  (Zydis 32-bit mode; ARM/Thumb through MC), `kraftwerk-lift --arch`.
- Difftest: the lifted code runs JITed on the x86-64 host with the guest
  memory at the same (now below 4 GiB) addresses; pages below
  vm.mmap_min_addr already go to Unicorn only (done for AArch64).
- Check: x86-64 and AArch64 output unchanged (the compare scripts).

## i386

X1, front end and state: Zydis `LEGACY_32`/`STACK_WIDTH_32`; state eax..edi,
6 flags, xmm0-7, x87 (X2), fs/gs bases, memory. Most semantics are
operand-size generic and carry over; 32-bit-only instructions: pusha/popa,
BCD (daa/das/aaa/aas/aam/aad), bound/into, les/lds, the short inc/dec
forms (decoder only). `--survey` over the i386 binaries and test inputs.

X2, x87: eight f80 registers plus TOP as state (pushes and pops change
TOP; after lifting TOP is constant in practice, so st(i) folds to SSA
values); fld/fst/fstp/fild/fistp/fisttp, arithmetic and reverse forms,
fcom/fucom/fcomi/fucomi, fnstsw ax + sahf, fxch, fchs/fabs/fsqrt,
constants, fnstcw/fldcw (rounding mode for fistp). Needed early: cdecl
returns floats in st0, and code without SSE2 uses x87 throughout.

X3, conventions: cdecl, stdcall (callee pops: `ret imm16` becomes part of
the call summary; PromoteStack must know each callee's pop count),
fastcall (ecx, edx), thiscall (ecx), the SysV i386 hidden struct-return
pointer (callee pops 4), regparm. Unknown callees: the pop count comes
from the callee's `ret` when it is lifted, else stays unknown (the stack
height after the call is then a state input, as an indirect call is).

X4, PIC and resolution: `call __x86.get_pc_thunk.*` and `call $+5; pop`
give the return address as a constant (a summary for thunks: `mov r,
[esp]; ret`); then GOT-relative addressing through ebx folds. Jump tables:
absolute `jmp [table + r*4]`, PIC `add r, ebx; jmp r` (GOT-offset
entries). PLT calls through ebx.

X5, validation and Studio: difftest functions and forms (Unicorn 32-bit,
qemu-i386); the 32/64-bit twin compared by C signature and behavior;
Android x86 libraries (JNI) in the Native libs pane; then PE32 (fs:[0]
SEH, `_chkstk` with the size in eax, security cookie).

## ARMv7

R0, LLVM with the ARM target (rebuild, then build kraftwerk against it;
the AArch64 and x86 output must not change).

R1, decoder and ISA state: two MC disassemblers (ARM and Thumb-2,
armv7-a + VFPv3/NEON). The instruction set at an address is part of the
code location: function symbols and code pointers have bit 0 set for Thumb
(ELF `st_value`), `bx`/`blx reg` switch on bit 0 of the target, `blx imm`
always switches, mapping symbols (`$a`, `$t`, `$d`) when present. Literal
pools in code (`ldr rX, [pc, #imm]` targets and `$d`) become data in the
listing and are never decoded as code.

R2, state and semantics: r0-r12, sp, lr (pc is not state: reads give the
instruction address + 8 in ARM, + 4 in Thumb, word-aligned for literal
loads), n z c v q, GE[4], d0-d31 (s0-s31 and q0-q15 are views of them),
FPSCR flags, tpidruro (TLS), memory. Every ARM instruction (and every one
in a Thumb IT block) is conditional: the front end predicates them — a
select per written value for data processing, a conditional branch around
memory accesses, calls and branches. Writes to pc are branches (`pop {pc}`,
`ldm` with pc, `mov pc, lr`, `add pc, ...`, `ldr pc, ...`), `bx lr`
returns. Semantics: data processing with the shifter carry-out and the
`s` forms, multiplies (umull/smull/umlal...), ldr/str in all addressing
modes, ldrd/strd, ldm/stm/push/pop, ldrex/strex (as on AArch64:
single-threaded), clz/rev/rbit, ubfx/sbfx/bfi/bfc, extends with add,
saturating ops, sdiv/udiv where present, VFP (arithmetic, vcvt, vmov
core<->fp, vldr/vstr/vldm/vpush/vpop), NEON (the arrangement records of
`AArch64NEON.td` as the model; register views differ). TableGen keyed on
MC opcode names, as for AArch64.

R3, conventions: AAPCS (r0-r3 arguments, r0/r1 results, r4-r11 and d8-d15
callee-saved), softfp (Android `armeabi-v7a`: floats in core registers)
and hard-float; the `__aeabi_*` runtime helpers (division, 64-bit shifts,
float conversion, memcpy) as known prototypes.

R4, resolution: Thumb `tbb`/`tbh [pc, rX]` (offset tables right after the
instruction), ARM `ldr pc, [pc, rX, lsl #2]` and `add pc, pc, rX, lsl #2`
tables, PIC `ldr rX, =off; add rX, pc`; the obfuscation passes (opaque
predicates, MBA, flattening) work unchanged on the lifted IR.

R5, validation: difftest functions and forms in both instruction sets
(Unicorn ARM/Thumb, qemu-arm), surveys over the APKs' `armeabi-v7a`
libraries and an armv7 FileCheck.

R6, Studio: listing with the instruction set per address (and a command
to switch it between ARM and Thumb), `armeabi-v7a` libraries in the
Native libs pane, JNI with the Thumb bit.

## Before both: flattened dispatchers (open from AArch64)

Some AArch64 functions still end in dispatchers whose state comes from
calls or memory (`docs/aarch64-plan.md`, after A7). The analysis works
on the lifted IR, so the path-sensitive state analysis (or emulating the
dispatcher) pays off on all four targets; it can run before or alongside
P0.
