// Threaded-dispatch VM (VMProtect-style) for test/Lift/vm-threaded.test:
// - inline VM entry via jmp (no call to a switch-loop interpreter)
// - reconvergent junk conditional branches (entry flags + untracked stack flags)
// - 16-byte stack alignment (`and $-16, %rsp`)
// - NOR-based stack arithmetic (`~((~sp) + c) == sp - c`)
// - lahf / sahf and provably-dead `std` followed by `cld` / `popfq`
// - RFLAGS single-bit extraction `vSelect`: `*(sp + ((~rflags & 0x40) >> 3))`
// - threaded handler dispatch (`jmp *(%r12,%rax,8)`) and VM exit via `ret`
//
// `vmp_nonzero(uint64_t rdi)`: returns `(rdi != 0) ? 1 : 0` (SysV ABI).
// `vmp_select(uint64_t rdi, uint64_t rsi)`: returns `(rdi == 0) ? rsi : (rdi + rsi)`.

.section .rodata
.p2align 3
handler_table:
  .quad h_push_rdi     // 0: push initial rdi onto VM stack
  .quad h_push_rsi     // 1: push initial rsi onto VM stack
  .quad h_push_imm8    // 2: push zero-extended 8-bit immediate
  .quad h_nor_sub8     // 3: adjust VM stack via ~((~rbp) + 8) (tests signed stack NOR)
  .quad h_add64        // 4: pop b, pop a, push a + b, push rflags
  .quad h_test_z       // 5: pop a, compute (a == 0) into rflags via NOR + test, push rflags
  .quad h_select_zf    // 6: pop rflags, pop v_nz, pop v_z, pick via *(rbp + ((~rflags & 0x40) >> 3))
  .quad h_exit         // 7: pop rax, restore callee-saved regs + rsp, ret
  .quad h_push_imm64   // 8: push 64-bit immediate (e.g. virtual branch target)
  .quad h_jcc_zf       // 9: virtual conditional jump via disjoint-mask RFLAGS + VIP split

// Program 3: vmp_branch(rdi, rsi) -> if (rdi == 0) return rsi + 10; else return rdi + 20;
// Exercises disjoint-mask RFLAGS add `(junk & 0x815) + (flags & ~0x815)` and
// multi-block virtual conditional branch splitting (`cf.cond_br`).
prog_branch:
  .byte 8
  .quad prog_branch_z
  .byte 8
  .quad prog_branch_nz
  .byte 0              // push rdi
  .byte 5              // test_z (pushes rflags)
  .byte 9              // jcc_zf -> splits VIP to prog_branch_z vs prog_branch_nz
prog_branch_z:
  .byte 1              // push rsi
  .byte 2, 10          // push 10
  .byte 4              // add64
  .byte 3              // discard rflags
  .byte 7              // exit
prog_branch_nz:
  .byte 0              // push rdi
  .byte 2, 20          // push 20
  .byte 4              // add64
  .byte 3              // discard rflags
  .byte 7              // exit

// Program 1: vmp_nonzero(rdi) -> (rdi != 0) ? 1 : 0
//   push_imm8 0 (v_z)
//   push_imm8 1 (v_nz)
//   push_rdi
//   test_z
//   select_zf
//   exit
prog_nonzero:
  .byte 2, 0
  .byte 2, 1
  .byte 0
  .byte 5
  .byte 6
  .byte 7

// Program 2: vmp_select(rdi, rsi) -> (rdi == 0) ? rsi : (rdi + rsi)
//   push_rsi              (v_z = rsi)
//   push_rdi
//   push_rsi
//   add64                 (leaves rflags on top, rdi+rsi below)
//   nor_sub8              (discards rflags via ~((~rbp) - 8) => rbp + 8)
//   push_rdi
//   test_z                (pushes rflags with ZF = (rdi == 0))
//   select_zf             (picks v_z if ZF=1 else v_nz)
//   exit
prog_select:
  .byte 1
  .byte 0
  .byte 1
  .byte 4
  .byte 3
  .byte 0
  .byte 5
  .byte 6
  .byte 7

.text
.p2align 4
.globl vmp_nonzero
vmp_nonzero:
  // Junk reconvergent branch on entry flags (like VMProtect entry).
  jle .Lnz_arm
  pushq $0x1234
  jmp .Lnz_join
.Lnz_arm:
  pushq $0x1234
  jmp .Lnz_join
.Lnz_join:
  addq $8, %rsp
  leaq prog_nonzero(%rip), %rcx
  jmp vm_enter_common

.p2align 4
.globl vmp_select
vmp_select:
  leaq prog_select(%rip), %rcx
  jmp vm_enter_common

.p2align 4
.globl vmp_branch
vmp_branch:
  leaq prog_branch(%rip), %rcx
  jmp vm_enter_common

// Common inline VM entry: rcx = bytecode pointer, rdi/rsi = inputs.
vm_enter_common:
  pushq %rbx
  pushq %rbp
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  // Save original inputs + original rsp in callee-saved slots on the host stack.
  movq %rsp, %r13            // r13 = saved host rsp (with 6 callee-saved regs)
  movq %rdi, %r14            // r14 = arg0 (rdi)
  movq %rsi, %r15            // r15 = arg1 (rsi)
  subq $0x80, %rsp
  andq $-16, %rsp            // 16-byte stack alignment (as VMProtect does)
  leaq 0x60(%rsp), %rbp      // rbp = VM stack pointer (grows down)
  movq %rcx, %rsi            // rsi = VIP
  leaq handler_table(%rip), %r12
  // Exercise dead `std` + `cld` and `lahf`/`sahf`.
  std
  lahf
  sahf
  cld
  movzbq (%rsi), %rax
  incq %rsi
  jmpq *(%r12,%rax,8)

// Handler 0: push initial rdi (in r14)
h_push_rdi:
  subq $8, %rbp
  movq %r14, (%rbp)
  // Junk branch on untracked stack-pointer flag (OF of sub $8, %rbp).
  jo .Lh0_arm
  movzbq (%rsi), %rax
  jmp .Lh0_join
.Lh0_arm:
  movzbq (%rsi), %rax
  jmp .Lh0_join
.Lh0_join:
  incq %rsi
  jmpq *(%r12,%rax,8)

// Handler 1: push initial rsi (in r15)
h_push_rsi:
  subq $8, %rbp
  movq %r15, (%rbp)
  movzbq (%rsi), %rax
  incq %rsi
  jmpq *(%r12,%rax,8)

// Handler 2: push zero-extended 8-bit immediate
h_push_imm8:
  movzbq (%rsi), %rdx
  incq %rsi
  subq $8, %rbp
  movq %rdx, (%rbp)
  movzbq (%rsi), %rax
  incq %rsi
  jmpq *(%r12,%rax,8)

// Handler 3: rbp = ~((~rbp) - 8) == rbp + 8 (tests signed stack NOR identity)
h_nor_sub8:
  movq %rbp, %rdx
  notq %rdx
  andq %rdx, %rdx
  subq $8, %rdx
  notq %rdx
  andq %rdx, %rdx
  movq %rdx, %rbp
  movzbq (%rsi), %rax
  incq %rsi
  jmpq *(%r12,%rax,8)

// Handler 4: pop b, pop a, push a+b, push rflags
h_add64:
  movq (%rbp), %rdx
  movq 8(%rbp), %rcx
  addq %rdx, %rcx
  pushfq
  popq %rax
  movq %rcx, 8(%rbp)
  movq %rax, (%rbp)
  movzbq (%rsi), %rax
  incq %rsi
  jmpq *(%r12,%rax,8)

// Handler 5: pop a, compute ~(~a & ~a) (double-NOR = a), test a, push rflags
h_test_z:
  movq (%rbp), %rax
  movq %rax, %rdx
  notq %rax
  notq %rdx
  andq %rdx, %rax
  movq %rax, %rdx
  notq %rax
  notq %rdx
  andq %rdx, %rax
  testq %rax, %rax
  pushfq
  popq %rcx
  movq %rcx, (%rbp)
  movzbq (%rsi), %rax
  incq %rsi
  jmpq *(%r12,%rax,8)

// Handler 6: pop rflags, pop v_nz (at rbp+8), pop v_z (at rbp+16)
// Select using VMProtect's `(rbp) + ((~rflags & 0x40) >> 3)`:
//   when ZF=1 (rflags & 0x40 != 0): ~rflags & 0x40 == 0 -> picks [rbp+0] = v_z
//   when ZF=0 (rflags & 0x40 == 0): ~rflags & 0x40 == 64 -> offset 8 -> picks [rbp+8] = v_nz
h_select_zf:
  movq (%rbp), %rax          // rflags
  addq $8, %rbp
  movq (%rbp), %rdx          // v_nz
  movq 8(%rbp), %rcx         // v_z
  movq %rcx, (%rbp)          // [rbp+0] = v_z
  movq %rdx, 8(%rbp)         // [rbp+8] = v_nz
  notq %rax
  andq $0x40, %rax
  shrq $3, %rax              // (!ZF) ? 8 : 0
  addq %rbp, %rax            // StackSelect: (!ZF) ? rbp+8 : rbp+0
  movq (%rax), %rdx          // chosen value
  addq $8, %rbp
  movq %rdx, (%rbp)
  movzbq (%rsi), %rax
  incq %rsi
  jmpq *(%r12,%rax,8)

// Handler 7: VM exit with reconvergent junk branch before `ret`
h_exit:
  movq (%rbp), %rax
  movq %r13, %rsp
  // Dead `std` followed by `popfq` after `pushfq`
  pushfq
  std
  popfq
  je .Lexit_arm
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbp
  popq %rbx
  retq
.Lexit_arm:
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbp
  popq %rbx
  retq

// Handler 8: push 64-bit immediate from bytecode stream
h_push_imm64:
  movq (%rsi), %rdx
  addq $8, %rsi
  subq $8, %rbp
  movq %rdx, (%rbp)
  movzbq (%rsi), %rax
  incq %rsi
  jmpq *(%r12,%rax,8)

// Handler 9: pop rflags, pop vip_nz, pop vip_z; merge rflags with disjoint
// masks `(junk & 0x815) + (rflags & ~0x815)` (as VMProtect does), select VIP
// via StackSelect, and continue fetching bytecode from the chosen VIP.
h_jcc_zf:
  movq (%rbp), %rax          // rflags (ZF in bit 6)
  addq $8, %rbp
  movq (%rbp), %rdx          // vip_nz
  movq 8(%rbp), %rcx         // vip_z
  movq %rcx, (%rbp)          // [rbp+0] = vip_z
  movq %rdx, 8(%rbp)         // [rbp+8] = vip_nz
  // Disjoint-mask RFLAGS merge: (r14 & 0x815) + (rflags & ~0x815)
  movq %r14, %r8
  andq $0x815, %r8
  andq $-0x816, %rax
  addq %r8, %rax             // carries are provably 0; bit 6 is still ZF!
  notq %rax
  andq $0x40, %rax
  shrq $3, %rax              // (!ZF) ? 8 : 0
  addq %rbp, %rax            // StackSelect: (!ZF) ? rbp+8 : rbp+0
  movq (%rax), %rsi          // new VIP = select(ZF, vip_z, vip_nz)
  addq $16, %rbp
  movzbq (%rsi), %rax
  incq %rsi
  jmpq *(%r12,%rax,8)
