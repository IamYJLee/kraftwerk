// ARMv7 VFP and NEON code (softfp: FP values pass in core registers).
#include <arm_neon.h>
typedef unsigned char u8;

double poly(double x) { return ((3.5 * x - 2.0) * x + 0.25) * x - 7.0; }
float mixf(float a, float b, int k) { return k > 3 ? a * b - (float)k : a / (b + 1.5f); }
int toint(double d) { return (int)(d * 1000.0); }
double fromint(int a, unsigned b) { return (double)a / 3.0 + (double)b; }
int cmpd(double a, double b) { return a < b ? -1 : a > b ? 1 : 0; }
float sqr(float x) { return __builtin_sqrtf(x * x + 1.0f); }
void saxpy(float *y, const float *x, float a, int n) { for (int i = 0; i < n; ++i) y[i] += a * x[i]; }
void addb(u8 *d, const u8 *a, const u8 *b, int n) { for (int i = 0; i < n; ++i) d[i] = (u8)(a[i] + b[i]) >> 1; }
int sumi(const int *p, int n) { int s = 0; for (int i = 0; i < n; ++i) s += p[i] * 3; return s; }
void intr(u8 *d, const u8 *s) {
  uint8x16_t v = vld1q_u8(s);
  uint8x16_t w = vqaddq_u8(v, vdupq_n_u8(100));
  uint16x8_t l = vpaddlq_u8(w);
  vst1q_u16((uint16_t *)d, vshrq_n_u16(l, 1));
  uint8x8x2_t z = vzip_u8(vget_low_u8(v), vget_high_u8(v));
  vst2_u8(d + 16, z);
}
