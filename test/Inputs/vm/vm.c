// A small virtualizing interpreter: the shape of a VM-based protector, for
// the devirtualization work (test/Lift/vm.test, test/Lift/vm-devirt.test,
// docs/vm-dialect.md).
//
// - a context: a virtual stack, its stack pointer, the arguments;
// - a virtual instruction pointer (vip) over constant bytecode;
// - fetch / decode / dispatch through a handler table (a switch: a jump
//   table after compilation);
// - vm_run_keyed: the bytecode is encrypted with a rolling key (each byte
//   xor key, then key = key * 13 + 7), as protectors do to hide the program.
//
// vm_mix(x, y) computes (x * 3 + y) ^ 0x55 and vm_keyed(x, y) computes
// ((x - y) << 4) ^ (x * y) + 1, both by interpreting bytecode.
#include <stdint.h>

enum {
  OP_ARG,  // push args[imm]
  OP_IMM,  // push imm
  OP_ADD,
  OP_SUB,
  OP_MUL,
  OP_XOR,
  OP_SHL,  // a << imm
  OP_RET,  // return the top of the stack
};

typedef struct {
  uint64_t stack[16];
  unsigned sp;
  const uint64_t *args;
} VmContext;

static inline void push(VmContext *c, uint64_t v) { c->stack[c->sp++ & 15] = v; }
static inline uint64_t pop(VmContext *c) { return c->stack[--c->sp & 15]; }

// Not static: no interprocedural constant propagation of the bytecode into
// the interpreter (the compiler would partially evaluate it away).
__attribute__((noinline)) uint64_t vm_run(const uint8_t *code,
                                          const uint64_t *args) {
  VmContext c = {{0}, 0, args};
  const uint8_t *vip = code;
  for (;;) {
    uint8_t op = *vip++;
    switch (op) {
    case OP_ARG: push(&c, c.args[*vip++ & 1]); break;
    case OP_IMM: push(&c, *vip++); break;
    case OP_ADD: { uint64_t b = pop(&c), a = pop(&c); push(&c, a + b); break; }
    case OP_SUB: { uint64_t b = pop(&c), a = pop(&c); push(&c, a - b); break; }
    case OP_MUL: { uint64_t b = pop(&c), a = pop(&c); push(&c, a * b); break; }
    case OP_XOR: { uint64_t b = pop(&c), a = pop(&c); push(&c, a ^ b); break; }
    case OP_SHL: { uint64_t a = pop(&c); push(&c, a << (*vip++ & 63)); break; }
    case OP_RET: return pop(&c);
    default: return 0;
    }
  }
}

// The same machine with encrypted bytecode and a rolling key.
__attribute__((noinline)) uint64_t vm_run_keyed(const uint8_t *code,
                                                const uint64_t *args,
                                                uint8_t key) {
  VmContext c = {{0}, 0, args};
  const uint8_t *vip = code;
#define FETCH() (key = (uint8_t)(key * 13 + 7), (uint8_t)(*vip++ ^ (uint8_t)(key ^ 0x5a)))
  for (;;) {
    uint8_t op = FETCH();
    switch (op) {
    case OP_ARG: push(&c, c.args[FETCH() & 1]); break;
    case OP_IMM: push(&c, FETCH()); break;
    case OP_ADD: { uint64_t b = pop(&c), a = pop(&c); push(&c, a + b); break; }
    case OP_SUB: { uint64_t b = pop(&c), a = pop(&c); push(&c, a - b); break; }
    case OP_MUL: { uint64_t b = pop(&c), a = pop(&c); push(&c, a * b); break; }
    case OP_XOR: { uint64_t b = pop(&c), a = pop(&c); push(&c, a ^ b); break; }
    case OP_SHL: { uint64_t a = pop(&c); push(&c, a << (FETCH() & 63)); break; }
    case OP_RET: return pop(&c);
    default: return 0;
    }
  }
#undef FETCH
}

// (x * 3 + y) ^ 0x55
static const uint8_t prog_mix[] = {OP_ARG, 0, OP_IMM, 3,    OP_MUL, OP_ARG,
                                   1,      OP_ADD, OP_IMM, 0x55, OP_XOR, OP_RET};

uint64_t vm_mix(uint64_t x, uint64_t y) {
  uint64_t args[2] = {x, y};
  return vm_run(prog_mix, args);
}

// ((x - y) << 4) ^ (x * y) + 1, encrypted (the key schedule starts at 0x3c;
// encode_keyed below is what produced the bytes).
static const uint8_t prog_keyed_plain[] = {
    OP_ARG, 0, OP_ARG, 1, OP_SUB, OP_SHL, 4, OP_ARG, 0, OP_ARG,
    1, OP_MUL, OP_XOR, OP_IMM, 1, OP_ADD, OP_RET};
#define KEYED_LEN sizeof(prog_keyed_plain)
static uint8_t prog_keyed[KEYED_LEN];
static int keyed_ready;

static void encode_keyed(void) {
  uint8_t key = 0x3c;
  for (unsigned i = 0; i < KEYED_LEN; ++i) {
    key = (uint8_t)(key * 13 + 7);
    prog_keyed[i] = prog_keyed_plain[i] ^ (uint8_t)(key ^ 0x5a);
  }
  keyed_ready = 1;
}

uint64_t vm_keyed(uint64_t x, uint64_t y) {
  if (!keyed_ready)
    encode_keyed();
  uint64_t args[2] = {x, y};
  return vm_run_keyed(prog_keyed, args, 0x3c);
}
