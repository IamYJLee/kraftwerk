// Functions with neutral names to test automatic feature tag detection
// (instructions, constants, lookup tables, and structural heuristics).
#include <stddef.h>
#include <stdint.h>

static const uint8_t kSbox[16] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5,
    0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
};

__attribute__((noinline))
uint8_t fn_aes_sbox(uint8_t x) {
  return kSbox[x & 15] ^ x;
}

__attribute__((noinline))
void fn_sha256_init(uint32_t h[8]) {
  h[0] = 0x6a09e667U;
  h[1] = 0xbb67ae85U;
  h[2] = 0x3c6ef372U;
  h[3] = 0xa54ff53aU;
  h[4] = 0x510e527fU;
  h[5] = 0x9b05688cU;
  h[6] = 0x1f83d9abU;
  h[7] = 0x5be0cd19U;
}

__attribute__((noinline))
void fn_sha512_init(uint64_t h[4]) {
  h[0] = 0x6a09e667f3bcc908ULL;
  h[1] = 0xbb67ae8584caa73bULL;
  h[2] = 0x3c6ef372fe94f82bULL;
  h[3] = 0xa54ff53a5f1d36f1ULL;
}

__attribute__((noinline))
void fn_sha1_init(uint32_t h[5]) {
  h[0] = 0x67452301U;
  h[1] = 0xefcdab89U;
  h[2] = 0x98badcfeU;
  h[3] = 0x10325476U;
  h[4] = 0xc3d2e1f0U;
}

__attribute__((noinline))
uint32_t fn_md5_step(uint32_t a, uint32_t b, uint32_t c, uint32_t x) {
  a += ((b & c) | (~b & x)) + 0xd76aa478U;
  b += ((a & c) | (~a & x)) + 0xe8c7b756U;
  return a + b;
}

__attribute__((noinline))
void fn_chacha_init(uint32_t s[4]) {
  s[0] = 0x61707865U;
  s[1] = 0x3320646eU;
  s[2] = 0x79622d32U;
  s[3] = 0x6b206574U;
}

__attribute__((noinline))
void fn_rc4_crypt(uint8_t s[256], uint8_t *buf, size_t n) {
  uint8_t i = 0, j = 0;
  for (size_t k = 0; k < n; ++k) {
    i = (uint8_t)(i + 1);
    j = (uint8_t)(j + s[i]);
    uint8_t tmp = s[i];
    s[i] = s[j];
    s[j] = tmp;
    buf[k] ^= s[(uint8_t)(s[i] + s[j])];
  }
}

__attribute__((noinline))
void fn_xtea_enc(uint32_t v[2], const uint32_t k[4]) {
  uint32_t v0 = v[0], v1 = v[1], sum = 0;
  for (unsigned i = 0; i < 32; ++i) {
    v0 += (((v1 << 4) ^ (v1 >> 5)) + v1) ^ (sum + k[sum & 3]);
    sum += 0x9e3779b9U;
    v1 += (((v0 << 4) ^ (v0 >> 5)) + v0) ^ (sum + k[(sum >> 11) & 3]);
  }
  v[0] = v0;
  v[1] = v1;
}

__attribute__((noinline))
uint32_t fn_crc32_bit(const uint8_t *buf, size_t n) {
  uint32_t crc = 0xffffffffU;
  for (size_t i = 0; i < n; ++i) {
    crc ^= buf[i];
    for (int b = 0; b < 8; ++b)
      crc = (crc >> 1) ^ (0xedb88320U & -(crc & 1U));
  }
  return ~crc;
}

#if defined(__x86_64__)
__attribute__((noinline))
uint64_t fn_rdtsc_check(void) {
  uint32_t lo, hi;
  __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
  return ((uint64_t)hi << 32) | lo;
}

__attribute__((noinline))
long fn_raw_syscall(long num, long arg) {
  long ret;
  __asm__ volatile("syscall" : "=a"(ret) : "a"(num), "D"(arg) : "rcx", "r11");
  return ret;
}
#elif defined(__aarch64__)
__attribute__((noinline))
uint64_t fn_timer_check(void) {
  uint64_t v;
  __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
  return v;
}

__attribute__((noinline))
long fn_raw_svc(long arg) {
  register long x0 __asm__("x0") = arg;
  __asm__ volatile("svc #0" : "+r"(x0));
  return x0;
}
#endif

// Negative controls: should NOT receive any tags.
__attribute__((noinline))
uint64_t fn_plain_math(uint64_t a, uint64_t b) {
  return a * 7 + b * 3 + 1;
}

__attribute__((noinline))
void fn_plain_copy(uint8_t *dst, const uint8_t *src, size_t n) {
  for (size_t i = 0; i < n; ++i)
    dst[i] = src[i];
}
