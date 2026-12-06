// Jump-table base spilled to a stack slot above call.sp + 64 across a call:
// ValueSets::stackSources walks past the call (marking assumed) so the
// indirect jump still resolves even when frame-wide stack promotion is off.
        .text

        .p2align 2
helper:
        add     x0, x0, #1
        ret

        .globl spill_dispatch
        .p2align 2
spill_dispatch:
        sub     sp, sp, #128
        stp     x29, x30, [sp, #112]
        adrp    x9, jtable
        add     x9, x9, :lo12:jtable
        str     x9, [sp, #96]           // above call.sp + 64
        bl      helper
        ldr     x10, [sp, #96]          // reload table base after call
        and     x11, x0, #1
        ldr     x12, [x10, x11, lsl #3]
        br      x12

arm0:
        add     x0, x0, #10
        ldp     x29, x30, [sp, #112]
        add     sp, sp, #128
        ret

arm1:
        add     x0, x0, #20
        ldp     x29, x30, [sp, #112]
        add     sp, sp, #128
        ret

// Strength-reduced `b * 9` = `b | (b << 3)` where `b` is a 1-bit comparison:
// correlated ValueSets must resolve ONLY indices 0 and 9 (never cross-terms
// 1 and 8, which hold decoy traps).
        .globl correlated_mul9
        .p2align 2
correlated_mul9:
        cmp     x0, #0
        cset    w9, eq
        lsl     w10, w9, #3
        orr     w9, w9, w10             // {0, 9} only
        adrp    x11, jtable9
        add     x11, x11, :lo12:jtable9
        ldr     x12, [x11, w9, sxtw #3]
        br      x12

c_arm0:
        add     x0, x0, #100
        ret

c_arm1:
        mov     x0, #200
        ret

decoy_trap:
        brk     #1

        .section .rodata
        .p2align 3
jtable:
        .quad   arm0
        .quad   arm1

        .p2align 3
jtable9:
        .quad   c_arm0                  // index 0 (valid)
        .quad   decoy_trap              // index 1 (impossible cross-term)
        .quad   decoy_trap
        .quad   decoy_trap
        .quad   decoy_trap
        .quad   decoy_trap
        .quad   decoy_trap
        .quad   decoy_trap
        .quad   decoy_trap              // index 8 (impossible cross-term)
        .quad   c_arm1                  // index 9 (valid)
