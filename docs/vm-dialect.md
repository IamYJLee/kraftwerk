# VM devirtualization: the `vm` dialect (design, with a sample)

Status: first cut implemented (see "Status" below); the pipeline after it is the design.

- Sample: `test/Inputs/vm/vm.c`, a stack VM with the parts of a virtualizing
  protector: a context (virtual stack, its pointer, the arguments), a virtual
  instruction pointer over constant bytecode, fetch / decode / dispatch
  through a handler table, and a variant whose bytecode is encrypted with a
  rolling key.
- `test/Lift/vm.test`: what works today. Both interpreters lift exactly with
  `--resolve` (difftest against Unicorn on random bytecode); `vm_run` is a
  loop over a resolved handler switch and `vm_mix` a call into it.
- `test/Lift/vm-devirt.test`: the goal, now passing. Devirtualized, `vm_mix` is
  `(x * 3 + y) ^ 0x55` and `vm_keyed` is `((x - y) << 4) ^ (x * y) + 1`: no
  loop, no switch, no call into the interpreter.

## Status (implemented, first cut)

- Dialect: `include/kraftwerk/Dialect/VM/VMOps.td` — `vm.enter {interpreter,
  bytecode}`, `vm.insn {vip, opcode, handler, dispatch}`, `vm.exit {insns}`.
  Records only; `vm-strip` (`createStripVMPass`) erases them before LLVM.
- Devirtualizer: `lib/VM/Devirtualize.cpp`, a partial evaluator over the
  lifted function rather than the handler-summary pipeline below. Inputs are
  symbolic, sp is "entry sp + offset", stack bytes are tracked exactly
  (values, stack addresses, untracked), read-only loads at constant
  addresses fold (bytecode, handler tables), direct calls are lifted
  (resolved) and evaluated inline, branches must decide on constants. A
  switch on a value loaded from the handler table after a byte fetch is a
  dispatch and becomes a `vm.insn`; the handler's code on real inputs is
  emitted after it. Anything inexact refuses with a reason (branch on input
  data, stack address escaping to non-stack memory, unwritten stack bytes,
  indirect calls, budget).
- Writable globals: stores to constant addresses outside the stack are
  emitted (the side effect stays) and remembered byte by byte, so bytecode a
  run-once initializer decrypted into a global reads back as constants. If
  the exact evaluation fails, it runs again with **stated assumptions**:
  writable bytes read before any store wrote them hold their initial image
  value. Every such byte is listed (`DevirtualizeStats::assumptions`, the
  note "devirtualized assuming writable memory held its initial value at
  entry: [ADDR, N bytes] = VALUE", the function attribute
  `kraftwerk.vm.assumes`, and a line of `kraftwerk-difftest`). A store
  through an unknown address ends both the remembered bytes and the
  assumptions. With `--snapshot` the image is a dump, so "initial" means the
  dumped state.
- `vm.insn` marks dispatches through a table indexed by a fetched byte.
  `opcode` is that byte as fetched (before decoding, for encrypted
  bytecode). A handler the compiler moved out of the table into a compare
  (vm_keyed's SHL) has no `vm.insn` of its own: its code follows the
  previous one.
- Wiring: `LiftRequest::devirtualize`; `"devirtualize": true` in the lift tool
  and `/api/lift`; the Studio toolbar's "devirt" checkbox (`?devirt=1`);
  `kraftwerk-difftest --devirtualize`. The outcome is a Diagnostics note.
- `test/Lift/vm-devirt.test`: vm_mix becomes `(rdi * 3 + rsi) ^ 0x55`, the
  trace is the 8-instruction program with muli/addi/xori interleaved, and the
  difftest passes 200 trials. vm_keyed (bytecode decrypted by a run-once
  initializer behind the writable flag `keyed_ready`, then a rolling-key
  interpreter) devirtualizes under one assumption, `keyed_ready` = 0 at
  entry; its difftest passes too (every trial starts from the initial
  state).

Next: handler summaries so long programs need not re-evaluate handler
bodies, branches on user data inside the program (fork the trace into `vm`
regions), dispatches that are compares rather than tables (follow the
fetched byte), and the protected AArch64 dispatcher once an emulator
supplies the table state.

## Pipeline

1. **Entry.** A function whose code enters an interpreter with a constant
   bytecode pointer (`vm_run(0x200240, args)`), or, in protected code, a
   stub that saves host registers into a context and jumps to the
   dispatcher. `vm.context` records the context layout (virtual registers or
   stack slots, the vip slot, the key slot) and the host state that went in.
2. **Dispatcher.** The block that fetches at vip, decodes (with the key) and
   jumps through the handler table: `vm.dispatch %vip, %key, table`. Found
   from the resolved jump whose index derives from a load at vip (the value
   sets of `Resolve.cpp` already follow it to the table).
3. **Handlers.** Each table target, lifted as its own region from the
   dispatcher's state to the next dispatch: `vm.handler` with its effect on
   the context (pure `mach`/`arith` on context slots, the vip/key update, the
   operand fetches). Mutated duplicates merge by a semantic hash of the
   canonical summary.
4. **Trace.** Starting from the entry state, with vip and key concrete and
   user data symbolic, evaluate fetch/decode and apply handler summaries:
   `vm.insn` per executed virtual instruction (opcode, operands, vip). A
   branch on user data forks the trace (a `cf.cond_br` between two `vm.insn`
   sequences); a target the trace cannot decide stays an explicit unresolved
   edge.
5. **Lowering.** `vm.insn` sequences become `mach` again: context slots act
   like private stack slots (stack promotion turns them into SSA), then the
   usual MBA simplification and export.

## The sample in `vm` IR (target)

```mlir
// vm_mix after steps 1-4: bytecode at 0x200240, context on the stack
%ctx = vm.context stack(16 x i64), sp, args(%x, %y)
vm.insn "ARG"(0)    // push x
vm.insn "IMM"(3)    // push 3
vm.insn "MUL"       // x * 3
vm.insn "ARG"(1)    // push y
vm.insn "ADD"
vm.insn "IMM"(85)
vm.insn "XOR"
vm.insn "RET"
// step 5: mach / arith after promotion
%0 = arith.muli %x, %c3 : i64
%1 = arith.addi %0, %y : i64
%2 = arith.xori %1, %c85 : i64
```

## What exists to build on

- Exact CFG resolution with value sets over dispatcher tables (selects,
  stack slots, concat), complete sets dropping the switch default.
- Stack promotion through hidden frame addresses and parked pointers.
- MBA simplification with proofs; differential testing of whole lifts with
  `--resolve --mba`.
