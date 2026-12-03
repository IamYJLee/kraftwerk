# Protected-code idioms for test/Lift/ret-jump.test: blocks chained with
# `ret` used as a jump, and a jump base kept in writable data.
        .intel_syntax noprefix
        .text

# retchain(x) = 2 * x + 1, through `push X; ret` and
# `xchg [rsp], reg; add [rsp], k; ret`.
        .globl retchain
retchain:
        lea rax, [rip + .Lb]
        push rax
        ret
.Lb:
        lea rax, [rdi + rdi]
        push r11
        lea r11, [rip + .Lc - 5]
        xchg qword ptr [rsp], r11
        add qword ptr [rsp], 5
        ret
.Lc:
        add rax, 1
        ret

# snapjump(x) = x + 7, jumping through a base in writable .data.
        .globl snapjump
snapjump:
        mov rax, qword ptr [rip + jmpbase]
        add rax, 0x1000
        push rax
        ret
.Ld:
        lea rax, [rdi + 7]
        ret

# plain(x) = x ^ 3: an ordinary return.
        .globl plain
plain:
        mov rax, rdi
        xor rax, 3
        ret

        .data
jmpbase:
        .quad .Ld - 0x1000
