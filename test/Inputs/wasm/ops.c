#include <stdint.h>

const char GREETING[] = "kraftwerk-wasm-test";

uint32_t add_u32(uint32_t a, uint32_t b) { return a + b; }

int32_t arith_mix(int32_t a, int32_t b) {
  int32_t x = (a * 3) ^ (b << 2);
  int32_t y = (a - b) + ((uint32_t)b >> 3);
  return (x & y) | (~x & (a + 7));
}

int64_t arith_i64(int64_t a, int64_t b) {
  return ((a * 5) ^ (b >> 4)) + (int64_t)((uint64_t)a >> 7);
}

int32_t div_rem(int32_t a, int32_t b) {
  if (b == 0)
    return -1;
  if (a == (-2147483647 - 1) && b == -1)
    return 0;
  return (a / b) + (a % b);
}

int32_t loop_sum(int32_t n) {
  int32_t s = 0;
  for (int32_t i = 0; i < n; ++i)
    s += i * 2 + 1;
  return s;
}

int32_t switch_classify(int32_t x, int32_t y) {
  switch (x) {
  case 0: return y * 3 + 7;
  case 1: return y ^ 0x55;
  case 2: return y * y - 1;
  case 3: return (y << 3) | 5;
  case 4: return y / 3 + 11;
  default: return -1;
  }
}

double float_mix(double a, double b) {
  return (a * 1.5 + b) / (a != 0.0 ? a : 1.0);
}

static int32_t fn_inc(int32_t x) { return x + 1; }
static int32_t fn_dbl(int32_t x) { return x * 2; }
static int32_t fn_neg(int32_t x) { return -x; }

typedef int32_t (*unary_fn)(int32_t);
static unary_fn const DISPATCH[3] = {fn_inc, fn_dbl, fn_neg};

int32_t call_table(int32_t idx, int32_t x) {
  if (idx < 0 || idx >= 3)
    return 0;
  return DISPATCH[idx](x);
}

uint32_t greeting_checksum(const char *s) {
  uint32_t h = 2166136261u;
  for (int i = 0; s[i]; ++i) {
    h ^= (uint8_t)s[i];
    h *= 16777619u;
  }
  return h;
}

uint32_t hash_greeting(void) { return greeting_checksum(GREETING); }

int32_t stack_spill(int32_t a, int32_t b) {
  volatile int32_t arr[4];
  arr[0] = a + 1;
  arr[1] = b + 2;
  arr[2] = arr[0] * arr[1];
  arr[3] = arr[2] ^ 0x55;
  return arr[3];
}
