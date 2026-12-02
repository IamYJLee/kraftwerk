//===- VMOps.td - Recovered virtual machines ----------------*- tablegen -*-===//
//
// The `vm` dialect records a virtual machine recovered from a protected
// function: where the interpreter is entered (`vm.enter`: the interpreter
// and the bytecode), every virtual instruction it executed (`vm.insn`: the
// virtual instruction pointer, the opcode, the handler the dispatcher chose)
// and where it is left (`vm.exit`). The devirtualizer
// (lib/VM/Devirtualize.cpp) writes them next to the straight-line `mach` /
// `arith` code that the executed handlers amount to, so the recovered
// bytecode program can be read from the IR; `vm-strip` removes them before
// export. See docs/vm-dialect.md.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_DIALECT_VM_VMOPS_TD
#define KRAFTWERK_DIALECT_VM_VMOPS_TD

include "mlir/IR/OpBase.td"

def VM_Dialect : Dialect {
  let name = "vm";
  let summary = "Virtual machines recovered from protected code";
  let cppNamespace = "::kraftwerk::vm";
}

class VM_Op<string mnemonic, list<Trait> traits = []>
    : Op<VM_Dialect, mnemonic, traits>;

// No results and no declared effects: the trace stays in place through the
// cleanup passes (they are records, not computation).
def VM_EnterOp : VM_Op<"enter"> {
  let summary = "the protected code enters an interpreter";
  let description = [{
    `vm.enter {interpreter = ADDR, bytecode = ADDR}`: the interpreter
    function and the address of the first virtual instruction it fetched.
  }];
  let arguments = (ins I64Attr:$interpreter, I64Attr:$bytecode);
  let assemblyFormat = "attr-dict";
}

def VM_InsnOp : VM_Op<"insn"> {
  let summary = "one executed virtual instruction";
  let description = [{
    `vm.insn {vip = ADDR, opcode = N, handler = ADDR, dispatch = ADDR}`: the
    dispatcher at `dispatch` fetched opcode N at `vip` and continued at
    `handler`. The handler's effect follows as ordinary `mach` / `arith`
    operations on the real inputs (constant bytecode operands folded in).
  }];
  let arguments = (ins I64Attr:$vip, I64Attr:$opcode, I64Attr:$handler,
                       I64Attr:$dispatch);
  let assemblyFormat = "attr-dict";
}

def VM_ExitOp : VM_Op<"exit"> {
  let summary = "the interpreter returns to the protected code";
  let description = [{
    `vm.exit {insns = N}`: N virtual instructions were executed.
  }];
  let arguments = (ins I64Attr:$insns);
  let assemblyFormat = "attr-dict";
}

#endif
