// Stack addresses hidden the way obfuscated code hides them (stack
// promotion has to see through them; test/Lift/aarch64-hidden-stack.test).
        .text

// x0 + 5 through a local reached by an encoded pointer: (sp + 16) + K is
// parked in a slot, reloaded after a store through another pointer and a
// merge, and decoded.
        .globl parked
        .p2align 2
parked:
        sub     sp, sp, #32
        add     x9, sp, #16
        movz    x10, #0x1234, lsl #48
        movk    x10, #0x5678
        add     x9, x9, x10
        str     x9, [sp, #8]
        adrp    x8, state
        add     x8, x8, :lo12:state
        str     x1, [x8]
        cbz     x1, 1f
        add     x0, x0, #0
1:      ldr     x11, [sp, #8]
        sub     x11, x11, x10
        add     x12, x0, #5
        str     x12, [x11]
        ldr     x0, [sp, #16]
        add     sp, sp, #32
        ret

// The same with the encoding in MBA: (s ^ K) + ((s << 1) & M) is s + K
// when M agrees with 2K except in bits the alignment of s clears (s =
// sp + 16, 16-byte aligned: bits 1-4 of s << 1 are zero).
        .globl mbaparked
        .p2align 2
mbaparked:
        sub     sp, sp, #32
        add     x9, sp, #16
        movz    x10, #0x1234, lsl #48          // K
        movk    x10, #0x5678
        eor     x13, x9, x10                   // s ^ K
        lsl     x14, x9, #1
        movz    x15, #0x2468, lsl #48          // M = 2K with bits 1-4 cleared
        movk    x15, #0xace0
        and     x14, x14, x15
        add     x9, x13, x14                   // s + K
        str     x9, [sp, #8]
        ldr     x11, [sp, #8]
        sub     x11, x11, x10
        add     x12, x0, #7
        str     x12, [x11]
        ldr     x0, [sp, #16]
        add     sp, sp, #32
        ret

// A frame address mixed into a checksum kept in a global (a hash, not an
// address); the local is still private.
        .globl checksum
        .p2align 2
checksum:
        sub     sp, sp, #32
        adrp    x8, state
        add     x8, x8, :lo12:state
        ldr     x9, [x8]
        add     x10, sp, #8
        sub     x9, x9, x10                    // state - &local
        movz    x11, #0x9e37
        mul     x9, x9, x11
        str     x9, [x8]
        str     x0, [sp, #8]
        ldr     x0, [sp, #8]
        add     x0, x0, #1
        add     sp, sp, #32
        ret

        .p2align 2
bump:
        add     x0, x0, #1
        ret

// Encoded stack pointer parked inside the low 64-byte stack-argument window
// alongside a call: must not poison promotion of private slots above it.
        .globl parked_call
        .p2align 2
parked_call:
        sub     sp, sp, #128
        stp     x29, x30, [sp, #112]
        add     x9, sp, #80
        movz    x10, #0x1234, lsl #48
        movk    x10, #0x5678
        add     x9, x9, x10
        str     x9, [sp, #16]                  // encoded pointer in [sp+16]
        mov     x11, #42
        str     x11, [sp, #96]                 // private slot above argArea
        bl      bump
        ldr     x12, [sp, #96]                 // reloads 42 across the call
        add     x0, x0, x12
        ldp     x29, x30, [sp, #112]
        add     sp, sp, #128
        ret

        .data
        .p2align 3
state:
        .quad   0x1122334455667788
