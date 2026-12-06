#ifdef SHARED_IMP
extern int ext_target(int);
extern double ext_time(void);
extern unsigned ext_rand(unsigned);
int tail_imp(int x) { return ext_target(x + 1); }
int fp_across_call(double *out) {
  if (!out)
    return -1;
  double t = ext_time();
  if (t < 100.0)
    t += (double)ext_rand((unsigned)(100.0 - t));
  *out = t;
  return 0;
}
#else
#include <stdint.h>

__attribute__((noinline)) uint64_t alloc_node(uint64_t sz) {
  return sz ? sz * 3 + 1 : 0;
}

__attribute__((noinline)) void free_chain(uint64_t head) {
  volatile uint64_t sink = head;
  (void)sink;
}

uint64_t build_chain(uint64_t *out, uint64_t n) {
  uint64_t a = alloc_node(n);
  if (!a)
    goto fail;
  *out = a;
  uint64_t b = alloc_node(n + 1);
  if (!b)
    goto fail;
  *out = a ^ b;
  uint64_t c = alloc_node(n + 2);
  if (!c)
    goto fail;
  return a + b + c;
fail:
  free_chain(*out);
  *out = 0;
  return (uint64_t)-1;
}

// Branchless cset + ori + read-only table indirect jump (exact i1 {0, 1} domain).
__attribute__((noinline)) uint64_t cset_table(uint64_t x) {
  static void *const tbl[4] = {&&L0, &&L1, &&L2, &&L3};
  uint64_t idx = (uint64_t)(x == 0x12345678u) * 2u;
  idx |= 1u;
  void *volatile dummy = 0;
  (void)dummy;
  goto *tbl[idx];
L0:
  return x + 1;
L1:
  return x + 11;
L2:
  return x + 22;
L3:
  return x ^ 0x55;
}
#endif
