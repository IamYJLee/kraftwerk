// Encrypted-parameter dispatcher thunk: caller stores an encrypted target
// address and table index on the stack and calls `thunk_dispatch(ptr)`.
// Call-site specialization in FoldPureCallsPass decrypts the stack struct,
// resolves the thunk's indirect jump, and rewrites the call directly to the
// underlying tail-call target (or inlines a direct return arm).
        .text

        .globl real_callee
        .p2align 2
real_callee:
        add     x0, x0, x1
        ret

        .globl thunk_dispatch
        .p2align 2
thunk_dispatch:
        sub     sp, sp, #64
        stp     x29, x30, [sp, #48]
        add     x29, sp, #48
        movz    x9, #0x1c32
        movk    x9, #0x265f, lsl #16
        movk    x9, #0x5e79, lsl #32
        movk    x9, #0x2290, lsl #48
        eor     x9, x0, x9
        movz    w10, #0x36a1
        movk    w10, #0x3294, lsl #16
        mul     x10, x9, x10
        ldr     w8, [x0]
        add     w8, w8, w10
        ldr     x12, [x0, #8]
        eor     x12, x12, x10
        br      x12

arm_tail:
        adrp    x11, fn_table
        add     x11, x11, :lo12:fn_table
        ldr     x3, [x11, w8, sxtw #3]
        add     x0, x1, #7
        mov     x1, #42
        ldp     x29, x30, [sp, #48]
        add     sp, sp, #64
        br      x3

arm_ret:
        add     x0, x1, w8, uxtw
        add     x0, x0, #100
        ldp     x29, x30, [sp, #48]
        add     sp, sp, #64
        ret

        .globl call_tail_thunk
        .p2align 2
call_tail_thunk:
        sub     sp, sp, #128
        stp     x29, x30, [sp, #112]
        add     x29, sp, #112
        mov     x1, x0
        // Two-level biased pointer load to arm_tail.
        adrp    x8, ptr_to_arm_tail_plus6
        add     x8, x8, :lo12:ptr_to_arm_tail_plus6
        ldr     x8, [x8]
        ldur    x8, [x8, #-6]
        add     x12, sp, #80
        movz    x9, #0x1c32
        movk    x9, #0x265f, lsl #16
        movk    x9, #0x5e79, lsl #32
        movk    x9, #0x2290, lsl #48
        eor     x9, x12, x9
        movz    w10, #0x36a1
        movk    w10, #0x3294, lsl #16
        mul     x9, x9, x10
        eor     x10, x8, x9
        str     x10, [sp, #88]
        mov     w11, #1
        sub     w11, w11, w9
        str     w11, [sp, #80]
        mov     x0, x12
        bl      thunk_dispatch
        ldp     x29, x30, [sp, #112]
        add     sp, sp, #128
        ret

        .globl call_ret_thunk
        .p2align 2
call_ret_thunk:
        sub     sp, sp, #64
        stp     x29, x30, [sp, #48]
        add     x29, sp, #48
        mov     x1, x0
        adrp    x8, arm_ret
        add     x8, x8, :lo12:arm_ret
        add     x12, sp, #16
        movz    x9, #0x1c32
        movk    x9, #0x265f, lsl #16
        movk    x9, #0x5e79, lsl #32
        movk    x9, #0x2290, lsl #48
        eor     x9, x12, x9
        movz    w10, #0x36a1
        movk    w10, #0x3294, lsl #16
        mul     x9, x9, x10
        eor     x10, x8, x9
        str     x10, [sp, #24]
        mov     w11, #2
        sub     w11, w11, w9
        str     w11, [sp, #16]
        mov     x0, x12
        bl      thunk_dispatch
        ldp     x29, x30, [sp, #48]
        add     sp, sp, #64
        ret

        .section .rodata
        .p2align 3
fn_table:
        .quad   0
        .quad   real_callee

        .p2align 3
arm_tail_slot:
        .quad   arm_tail

        .p2align 3
ptr_to_arm_tail_plus6:
        .quad   arm_tail_slot + 6
