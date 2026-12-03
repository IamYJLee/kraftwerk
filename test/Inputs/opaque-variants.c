// Variants of test/Inputs/opaque.c with other constants, for
// test/Lift/proof-cache.test: a cache trained on opaque.c must answer the
// covered ones without Z3 and must not answer the others.
//   x*(x+K) is even for every odd K (opaque_even3), not for K = 2
//   (not_opaque_even2); x*x == K*y*y - L never holds when K = 3 and L = 1
//   mod 4 (opaque_square11: K = 11, L = 5).

long opaque_even3(long x, long y) {
  long r;
  __asm__("mov %[x], %%rax\n\t"
          "lea 3(%[x]), %%rcx\n\t"
          "imul %%rcx, %%rax\n\t"
          "test $1, %%al\n\t"
          "jnz 1f\n\t"
          "lea (%[x],%[y]), %%rax\n\t"
          "jmp 2f\n\t"
          "1: mov $0xdead, %%eax\n\t"
          "2:\n\t"
          : "=&a"(r)
          : [x] "r"(x), [y] "r"(y)
          : "rcx", "cc");
  return r;
}

long not_opaque_even2(long x, long y) {
  long r;
  __asm__("mov %[x], %%rax\n\t"
          "lea 2(%[x]), %%rcx\n\t"
          "imul %%rcx, %%rax\n\t"
          "test $1, %%al\n\t"
          "jnz 1f\n\t"
          "lea (%[x],%[y]), %%rax\n\t"
          "jmp 2f\n\t"
          "1: mov $0xdead, %%eax\n\t"
          "2:\n\t"
          : "=&a"(r)
          : [x] "r"(x), [y] "r"(y)
          : "rcx", "cc");
  return r;
}

long opaque_square11(long x, long y) {
  long r;
  __asm__("mov %[x], %%rax\n\t"
          "imul %%rax, %%rax\n\t"
          "mov %[y], %%rcx\n\t"
          "imul %%rcx, %%rcx\n\t"
          "imul $11, %%rcx, %%rcx\n\t"
          "sub $5, %%rcx\n\t"
          "cmp %%rcx, %%rax\n\t"
          "je 1f\n\t"
          "mov %[y], %%rax\n\t"
          "sub %[x], %%rax\n\t"
          "jmp 2f\n\t"
          "1: mov $0xbeef, %%eax\n\t"
          "2:\n\t"
          : "=&a"(r)
          : [x] "r"(x), [y] "r"(y)
          : "rcx", "cc");
  return r;
}
