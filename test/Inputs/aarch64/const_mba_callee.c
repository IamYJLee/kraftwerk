#include <stdint.h>

// A FairPlay-style MBA function that takes arbitrary inputs and always returns
// the constant 2 (used as an index into a dispatcher jump table). `optnone`
// keeps the MBA instructions intact in the binary instead of letting clang
// fold them away before lifting.
__attribute__((noinline, optnone)) uint64_t mba_const_index(uint64_t x,
                                                            uint64_t y) {
  uint64_t a = (x ^ y) + 2 * (x & y);          // x + y
  uint64_t b = (x | y) + (x & y);              // x + y
  uint64_t diff = (a ^ b) + 2 * (~a & b);      // b - a == 0
  uint64_t mask = (x | ~x);                    // -1
  uint64_t zero = (y & ~y) + diff;             // 0
  uint64_t k = ((zero ^ 5) + (zero & 5) * 2) - ((mask ^ ~3ull) & 3ull);
  // 5 - (3 & 3) == 2 for all x, y
  return k;
}

// Dispatcher whose jump target comes from calling the constant-returning MBA
// helper (cannot resolve without detecting & folding mba_const_index -> 2).
uint64_t mba_dispatcher(uint64_t a, uint64_t b) {
  static void *const tbl[4] = {&&L0, &&L1, &&L2, &&L3};
  uint64_t idx = mba_const_index(a, b);
  goto *tbl[idx];
L0:
  return a + 10;
L1:
  return a + 20;
L2:
  return a * 7 + b;
L3:
  return b - 3;
}

// Branchless bitmask (& 1) jump table over a runtime value (as in FairPlay's
// sysctlbyname/byte-check dispatchers).
__attribute__((noinline)) uint64_t mask_table(uint64_t x) {
  static void *const tbl[4] = {&&M0, &&M1, &&M2, &&M3};
  uint32_t v = (uint32_t)x;
  uint32_t nz = (~(v | (0u - v))) >> 31; // 1 if v == 0 else 0
  uint32_t idx = ((nz & 1u) << 1) | 1u;  // 1 or 3
  goto *tbl[idx];
M0:
  return x + 1;
M1:
  return x + 11;
M2:
  return x + 22;
M3:
  return x ^ 0x99;
}
