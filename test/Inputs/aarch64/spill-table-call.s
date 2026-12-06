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

        .section .rodata
        .p2align 3
jtable:
        .quad   arm0
        .quad   arm1
