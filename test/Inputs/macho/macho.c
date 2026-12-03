// Mach-O test program (test/Lift/macho.test): built for macOS arm64 and
// x86-64, iOS arm64 and macOS arm64e with ld64.lld against a stub of
// libSystem (libSystem.tbd), so no Apple SDK is needed.
#include <stdint.h>
int printf(const char *, ...);

uint64_t add3(uint64_t a, uint64_t b, uint64_t c) { return a + b * 3 + c; }

int sw(int x) {
  switch (x) {
  case 0: return 11; case 1: return 22; case 2: return 37;
  case 3: return 41; case 4: return 59; case 5: return 61;
  default: return -1;
  }
}

// A constant table of function pointers: in __DATA_CONST, with chained
// fixups (rebases) dyld resolves at load time.
__attribute__((noinline)) int op_inc(int x) { return x + 1; }
__attribute__((noinline)) int op_triple(int x) { return x * 3; }
int (*const ops[2])(int) = {op_inc, op_triple};
__attribute__((noinline)) int callop(int i, int x) { return ops[i & 1](x); }

// An import through a stub (printf).
int say(int x) { return printf("x=%d\n", x); }

int main(int argc, char **argv) { return say(callop(argc, 7)) + sw(argc) + (int)add3(1, 2, 3); }
