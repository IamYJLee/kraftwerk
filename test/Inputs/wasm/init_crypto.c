// Fixture for W4: constructor-decrypted data, crypto fingerprints, and
// deterministic interpreter emulation.
#include <stdint.h>

// XOR-encrypted with 0x5A: "kraftwerk-secret-token"
static unsigned char secret_buf[] = {
  'k'^0x5A, 'r'^0x5A, 'a'^0x5A, 'f'^0x5A, 't'^0x5A, 'w'^0x5A, 'e'^0x5A, 'r'^0x5A, 'k'^0x5A,
  '-'^0x5A, 's'^0x5A, 'e'^0x5A, 'c'^0x5A, 'r'^0x5A, 'e'^0x5A, 't'^0x5A, '-'^0x5A,
  't'^0x5A, 'o'^0x5A, 'k'^0x5A, 'e'^0x5A, 'n'^0x5A, 0x00 ^ 0x5A
};

// Runs via __wasm_call_ctors when --run-start is enabled.
static volatile uint32_t xor_key = 0x5Au;

__attribute__((constructor))
static void decrypt_secrets(void) {
  uint8_t k = (uint8_t)xor_key;
  for (unsigned i = 0; i < sizeof(secret_buf); ++i)
    secret_buf[i] ^= k;
}

// SHA-256 initial hash values + FNV-1a prime for library fingerprinting.
__attribute__((export_name("fnv1a_32")))
uint32_t fnv1a_32(uint32_t seed, uint32_t x) {
  uint32_t h = seed ^ 2166136261u;
  h = (h ^ (x & 0xffu)) * 16777619u;
  h = (h ^ ((x >> 8) & 0xffu)) * 16777619u;
  return h;
}

__attribute__((export_name("sha256_init_h0")))
uint32_t sha256_init_h0(uint32_t i) {
  static const uint32_t k[4] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u
  };
  return k[i & 3u];
}

__attribute__((export_name("secret_byte")))
uint32_t secret_byte(uint32_t idx) {
  return secret_buf[idx & 31u];
}

__attribute__((export_name("poly_eval")))
uint32_t poly_eval(uint32_t x, uint32_t y) {
  return x * 7u + y * 3u + 11u;
}
