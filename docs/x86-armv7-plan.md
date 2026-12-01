# 32-bit x86 (i386) and ARMv7 support: plan

Status (2026-12-02): plan only, nothing started. Read `docs/HANDOVER.md`,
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
