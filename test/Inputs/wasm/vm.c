// Fixture for W5: four WebAssembly VM archetypes compiled with clang -O2:
//  1. Stack VM with br_table dispatch (vm_mix)
//  2. Rolling-key XOR-encrypted bytecode VM (vm_keyed)
//  3. Branching register VM with symbolic conditional jump (vm_abs_diff)
//  4. Indirect-call (call_indirect) handler-table VM (vm_table)
#include <stdint.h>

//--- 1. Stack VM (br_table) ---
enum {
  OP_HALT = 0,
  OP_ARG0 = 1,
  OP_ARG1 = 2,
  OP_IMM8 = 3,
  OP_ADD  = 4,
  OP_SUB  = 5,
  OP_MUL  = 6,
  OP_XOR  = 7,
};

__attribute__((noinline))
static uint32_t run_stack_vm(const uint8_t *bc, uint32_t a0, uint32_t a1) {
  uint32_t st[16];
  uint32_t sp = 0, vip = 0;
  for (;;) {
    uint8_t op = bc[vip++];
    switch (op) {
    case OP_HALT: return st[sp - 1];
    case OP_ARG0: st[sp++] = a0; break;
    case OP_ARG1: st[sp++] = a1; break;
    case OP_IMM8: st[sp++] = bc[vip++]; break;
    case OP_ADD:  { uint32_t y = st[--sp], x = st[--sp]; st[sp++] = x + y; break; }
    case OP_SUB:  { uint32_t y = st[--sp], x = st[--sp]; st[sp++] = x - y; break; }
    case OP_MUL:  { uint32_t y = st[--sp], x = st[--sp]; st[sp++] = x * y; break; }
    case OP_XOR:  { uint32_t y = st[--sp], x = st[--sp]; st[sp++] = x ^ y; break; }
    default: return 0;
    }
  }
}

// Computes ((a * 3) + b) ^ 0x55
static const uint8_t bc_mix[] = {
  OP_ARG0, OP_IMM8, 3, OP_MUL,
  OP_ARG1, OP_ADD,
  OP_IMM8, 0x55, OP_XOR,
  OP_HALT
};

__attribute__((export_name("vm_mix")))
uint32_t vm_mix(uint32_t a, uint32_t b) {
  return run_stack_vm(bc_mix, a, b);
}

//--- 2. Rolling-key XOR-encrypted bytecode VM ---
__attribute__((noinline))
static uint32_t run_keyed_vm(const uint8_t *bc, uint8_t key, uint32_t a0, uint32_t a1) {
  uint32_t st[16];
  uint32_t sp = 0, vip = 0;
  for (;;) {
    uint8_t op = bc[vip++] ^ key;
    key = (uint8_t)(key * 31u + 7u);
    switch (op) {
    case OP_HALT: return st[sp - 1];
    case OP_ARG0: st[sp++] = a0; break;
    case OP_ARG1: st[sp++] = a1; break;
    case OP_IMM8: {
      uint8_t imm = bc[vip++] ^ key;
      key = (uint8_t)(key * 31u + 7u);
      st[sp++] = imm;
      break;
    }
    case OP_ADD:  { uint32_t y = st[--sp], x = st[--sp]; st[sp++] = x + y; break; }
    case OP_SUB:  { uint32_t y = st[--sp], x = st[--sp]; st[sp++] = x - y; break; }
    case OP_MUL:  { uint32_t y = st[--sp], x = st[--sp]; st[sp++] = x * y; break; }
    case OP_XOR:  { uint32_t y = st[--sp], x = st[--sp]; st[sp++] = x ^ y; break; }
    default: return 0;
    }
  }
}

// Plaintext: [OP_ARG0, OP_ARG1, OP_XOR, OP_IMM8, 0x42, OP_ADD, OP_HALT]
// Rolling key starting at 0x3A:
//   k0 = 0x3A: 1 ^ 0x3A = 0x3B
//   k1 = (0x3A*31+7)&0xff = 0x0D: 2 ^ 0x0D = 0x0F
//   k2 = (0x0D*31+7)&0xff = 0x9A: 7 ^ 0x9A = 0x9D
//   k3 = (0x9A*31+7)&0xff = 0xAD: 3 ^ 0xAD = 0xAE
//   k4 = (0xAD*31+7)&0xff = 0xFA: 0x42 ^ 0xFA = 0xB8
//   k5 = (0xFA*31+7)&0xff = 0x4D: 4 ^ 0x4D = 0x49
//   k6 = (0x4D*31+7)&0xff = 0x5A: 0 ^ 0x5A = 0x5A
static const uint8_t bc_keyed[] = {
  0x3B, 0x0F, 0x9D, 0xAE, 0xB8, 0x49, 0x5A
};

__attribute__((export_name("vm_keyed")))
uint32_t vm_keyed(uint32_t a, uint32_t b) {
  return run_keyed_vm(bc_keyed, 0x3Au, a, b);
}

//--- 3. Branching register VM (symbolic conditional jump) ---
enum {
  ROP_RET = 0, // return r[a]
  ROP_SUB = 1, // r[d] = r[a] - r[b]
  ROP_JLT = 2, // if (r[a] < r[b]) vip = imm
  ROP_JMP = 3, // vip = imm
};

__attribute__((noinline))
static uint32_t run_reg_vm(const uint8_t *bc, uint32_t a, uint32_t b) {
  uint32_t r[4] = { a, b, 0, 0 };
  uint32_t vip = 0;
  for (;;) {
    uint8_t op = bc[vip++];
    switch (op) {
    case ROP_RET: { uint8_t src = bc[vip++]; return r[src & 3u]; }
    case ROP_SUB: {
      uint8_t d = bc[vip++], x = bc[vip++], y = bc[vip++];
      r[d & 3u] = r[x & 3u] - r[y & 3u];
      break;
    }
    case ROP_JLT: {
      uint8_t x = bc[vip++], y = bc[vip++], tgt = bc[vip++];
      if (r[x & 3u] < r[y & 3u]) vip = tgt;
      break;
    }
    case ROP_JMP: {
      uint8_t tgt = bc[vip++];
      vip = tgt;
      break;
    }
    default: return 0;
    }
  }
}

// Computes |a - b| (unsigned):
//  0: JLT r0, r1, 10
//  4: SUB r2, r0, r1
//  8: RET r2
// 10: SUB r2, r1, r0
// 14: RET r2
static const uint8_t bc_abs_diff[] = {
  ROP_JLT, 0, 1, 10,
  ROP_SUB, 2, 0, 1,
  ROP_RET, 2,
  ROP_SUB, 2, 1, 0,
  ROP_RET, 2
};

__attribute__((export_name("vm_abs_diff")))
uint32_t vm_abs_diff(uint32_t a, uint32_t b) {
  return run_reg_vm(bc_abs_diff, a, b);
}

//--- 4. Indirect-call (call_indirect) handler-table VM ---
typedef struct {
  const uint8_t *bc;
  uint32_t vip;
  uint32_t st[16];
  uint32_t sp;
  uint32_t a0, a1;
  uint32_t done;
} TableVm;

static void h_halt(TableVm *v) { v->done = 1; }
static void h_arg0(TableVm *v) { v->st[v->sp++] = v->a0; }
static void h_arg1(TableVm *v) { v->st[v->sp++] = v->a1; }
static void h_imm(TableVm *v)  { v->st[v->sp++] = v->bc[v->vip++]; }
static void h_add(TableVm *v)  { uint32_t y = v->st[--v->sp], x = v->st[--v->sp]; v->st[v->sp++] = x + y; }
static void h_mul(TableVm *v)  { uint32_t y = v->st[--v->sp], x = v->st[--v->sp]; v->st[v->sp++] = x * y; }
static void h_xor(TableVm *v)  { uint32_t y = v->st[--v->sp], x = v->st[--v->sp]; v->st[v->sp++] = x ^ y; }

typedef void (*HandlerFn)(TableVm *);
static HandlerFn const handlers[7] = {
  h_halt, h_arg0, h_arg1, h_imm, h_add, h_mul, h_xor
};

__attribute__((noinline))
static uint32_t run_table_vm(const uint8_t *bc, uint32_t a0, uint32_t a1) {
  TableVm v;
  v.bc = bc; v.vip = 0; v.sp = 0; v.a0 = a0; v.a1 = a1; v.done = 0;
  while (!v.done) {
    uint8_t op = v.bc[v.vip++];
    handlers[op](&v);
  }
  return v.st[v.sp - 1];
}

// Computes (a + 7) * (b ^ 3)
static const uint8_t bc_table[] = {
  1, 3, 7, 4,    // a0 + 7
  2, 3, 3, 6,    // a1 ^ 3
  5,             // *
  0              // halt
};

__attribute__((export_name("vm_table")))
uint32_t vm_table(uint32_t a, uint32_t b) {
  return run_table_vm(bc_table, a, b);
}
