// ARMv7 integer code (built as Thumb-2 and as A32, soft-float).
typedef unsigned int u32;
typedef unsigned long long u64;

int add3(int a, int b, int c) { return a + b * c - (c >> 3); }
int sum(const int *p, int n) { int s = 0; for (int i = 0; i < n; ++i) s += p[i] ^ i; return s; }
__attribute__((noinline)) static int sq(int x) { return x * x; }
int callee(int x) { return sq(x) + sq(x + 1); }
int sw(int x) {
  switch (x) {
  case 0: return 10; case 1: return 22; case 2: return 31; case 3: return 47;
  case 4: return 5; case 5: return 66; case 6: return 71; case 7: return 9;
  default: return -1;
  }
}
u64 mul64(u64 a, u64 b) { return a * b + (a >> 7); }
u64 add64(u64 a, u64 b) { return a + b; }
int divs(int a, int b) { return b ? a / b + a % b : 0; }
u32 bits(u32 x) { return ((x >> 5) & 0x3f) | ((x & 0xff) << 12) | (u32)__builtin_clz(x | 1); }
int minmax(int a, int b, int c) { int m = a < b ? a : b; return m > c ? m : c; }
void copy(char *d, const char *s, int n) { while (n-- > 0) *d++ = *s++ + 1; }
int sel(int a, int b) { return a > b ? a - b : (a == b ? 7 : b << 2); }
short half(short *p, unsigned char *q) { p[1] = (short)(p[0] + q[0]); return (short)(p[2] >> 1); }
