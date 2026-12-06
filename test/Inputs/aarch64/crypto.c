#include <stdint.h>

void aes_enc_round(const uint8_t *state, const uint8_t *key, uint8_t *out) {
  __asm__ volatile("ldr q0, [%0]\n"
                   "ldr q1, [%1]\n"
                   "aese v0.16b, v1.16b\n"
                   "aesmc v0.16b, v0.16b\n"
                   "str q0, [%2]\n"
                   :
                   : "r"(state), "r"(key), "r"(out)
                   : "v0", "v1", "memory");
}

void aes_dec_round(const uint8_t *state, const uint8_t *key, uint8_t *out) {
  __asm__ volatile("ldr q0, [%0]\n"
                   "ldr q1, [%1]\n"
                   "aesd v0.16b, v1.16b\n"
                   "aesimc v0.16b, v0.16b\n"
                   "str q0, [%2]\n"
                   :
                   : "r"(state), "r"(key), "r"(out)
                   : "v0", "v1", "memory");
}

void pmull_pair(const uint8_t *a, const uint8_t *b, uint8_t *out) {
  __asm__ volatile("ldr q0, [%0]\n"
                   "ldr q1, [%1]\n"
                   "pmull v2.1q, v0.1d, v1.1d\n"
                   "pmull2 v3.1q, v0.2d, v1.2d\n"
                   "eor v2.16b, v2.16b, v3.16b\n"
                   "str q2, [%2]\n"
                   :
                   : "r"(a), "r"(b), "r"(out)
                   : "v0", "v1", "v2", "v3", "memory");
}
