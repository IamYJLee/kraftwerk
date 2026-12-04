//===- Devirtualize.h - VM devirtualization by partial evaluation -*- C++ -*-===//
//
// Replaces a protected function that runs an interpreter over constant
// bytecode with the straight-line code the interpreted program amounts to,
// recording the recovered program as `vm` operations. See
// lib/VM/Devirtualize.cpp and docs/vm-dialect.md.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_VM_DEVIRTUALIZE_H
#define KRAFTWERK_VM_DEVIRTUALIZE_H

#include "kraftwerk/Target/X86/Resolve.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace kraftwerk {
class BinaryImage;
namespace vm {

struct DevirtualizeStats {
  unsigned interpreters = 0; // interpreter entries traced (vm.enter)
  unsigned insns = 0;        // virtual instructions executed (vm.insn)
  unsigned evaluated = 0;    // IR operations evaluated
  unsigned callees = 0;      // functions lifted and evaluated inline
  std::string failure;       // why the function was left as it was
  /// The result assumes these writable bytes (address -> value) held their
  /// initial image value at entry (read before the function wrote them,
  /// e.g. the "already initialized" flag of a run-once decryptor). Empty:
  /// exact.
  std::map<uint64_t, uint8_t> assumptions;
  /// Environment assumptions made when exact evaluation could not proceed
  /// (e.g. concrete `rdtsc` sample for randomized CRC checks, or no `0xCC`
  /// software breakpoint patched on an imported API or caller return address).
  std::vector<std::string> envAssumptions;
};

struct DevirtualizeOptions {
  /// How callees (the interpreter) are lifted: resolution of their jump
  /// tables (the handler dispatch) with these options.
  x86::ResolveOptions resolve;
  unsigned maxEvaluated = 4'000'000; // IR operations, all frames together
  unsigned maxDepth = 8;             // nested calls evaluated inline
  /// If the exact evaluation fails, retry with writable memory that is
  /// read before it is written holding its initial (image) value; each
  /// such byte becomes an entry of DevirtualizeStats::assumptions.
  bool assumeInitialGlobals = true;
};

/// Partially evaluates `fn` (a lifted function, the full machine state in
/// and out) from its entry: the inputs are symbolic, the stack pointer is
/// "entry sp + offset", bytecode and tables in read-only memory are
/// constants, and direct calls are evaluated inline through their lifted
/// IR. Control flow must be decided by constants (the interpreter's
/// dispatch over constant bytecode is); memory the program keeps on its own
/// stack (the VM context) is tracked byte by byte. What is left is the
/// computation on the real inputs, emitted as `fn`'s new body, with a
/// `vm.enter`, a `vm.insn` per executed dispatch and a `vm.exit` around the
/// code of each interpreter run.
///
/// Fails (leaving `fn` unchanged, the reason in `stats.failure`) on
/// anything that is not exact under these rules: a branch on input data, a
/// stack address escaping, a read of stack bytes never written, an
/// indirect call, a system call, or the budget running out. If that fails
/// and `options.assumeInitialGlobals` is set, it tries again assuming that
/// writable memory read before the function writes it holds its initial
/// value; the bytes that took are listed in `stats.assumptions` and in the
/// function's `kraftwerk.vm.assumes` attribute.
mlir::LogicalResult devirtualize(mlir::func::FuncOp fn,
                                 const BinaryImage &image,
                                 const DevirtualizeOptions &options,
                                 DevirtualizeStats &stats);

/// stats.assumptions as ranges: "[0x4011a0, 4 bytes] = 0x00000000" (the
/// value as a little-endian load reads it).
std::vector<std::string> assumedRanges(const DevirtualizeStats &stats);

/// Erases the `vm` operations (before export to LLVM).
std::unique_ptr<mlir::Pass> createStripVMPass();
void registerVMPasses();

} // namespace vm
} // namespace kraftwerk

#endif
