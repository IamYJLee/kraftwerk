#include <stdint.h>

// Compiled with -O0 so the obfuscation patterns stay intact in the .wasm binary
// (representing OLLVM / Tigress / protector-obfuscated WebAssembly).

// 1. Mixed Boolean-Arithmetic: (a ^ b) + 2*(a & b) == a + b
uint32_t mba_add(uint32_t a, uint32_t b) {
  return (a ^ b) + 2u * (a & b);
}

// 2. Nonlinear 32-bit MBA: (a & b)*(a | b) + (a & ~b)*(~a & b) == a * b
uint32_t mba_mul(uint32_t a, uint32_t b) {
  return (a & b) * (a | b) + (a & ~b) * (~a & b);
}

// 3. Opaque predicate: (x * (x + 1)) & 1 is always 0
uint32_t opaque_branch(uint32_t x, uint32_t y) {
  if (((x * (x + 1u)) & 1u) == 0u)
    return x + y + 7u;
  return 0xdeadbeefu;
}

// 4. Control-flow flattening (state machine with br_table)
uint32_t flattened_mix(uint32_t a, uint32_t b) {
  uint32_t state = 2u;
  uint32_t acc = 0u;
  while (1) {
    switch (state) {
    case 0:
      acc ^= 0x55u;
      state = 3u;
      break;
    case 1:
      acc += b;
      state = 0u;
      break;
    case 2:
      acc = a * 3u;
      state = 1u;
      break;
    case 3:
      return acc;
    default:
      return 0u;
    }
  }
}

// 5. Indirect call with constant/obfuscated index
static uint32_t helper_mul7(uint32_t x) { return x * 7u + 1u; }
static uint32_t helper_xor3(uint32_t x) { return x ^ 3u; }
typedef uint32_t (*fn_t)(uint32_t);
static fn_t const TBL[2] = {helper_mul7, helper_xor3};

uint32_t indirect_const(uint32_t x) {
  fn_t f = TBL[0];
  return f(x);
}
