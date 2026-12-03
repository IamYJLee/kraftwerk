//===- ImageMemory.h - What a load reads from the binary --------*- C++ -*-===//
//
// The bytes a mach.load can be taken to read from the image: read-only data
// always; on a memory snapshot (BinaryImage::isSnapshot) also writable data
// that no store on the load's memory chain may write (see FoldImageLoads).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_X86_IMAGEMEMORY_H
#define KRAFTWERK_TARGET_X86_IMAGEMEMORY_H

#include "kraftwerk/Support/BinaryImage.h"

#include "mlir/IR/Value.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"

#include <utility>

namespace kraftwerk::x86 {

/// The stores on a memory chain back to the function entry: constant
/// address ranges, stores to the stack (disjoint from image data, not
/// listed), or something unknown (another store, a call, ...).
struct ChainWrites {
  bool unknown = false;
  llvm::SmallVector<std::pair<uint64_t, uint64_t>> ranges; // [lo, hi)
  /// `exact`: only stores to known addresses count (executable memory on a
  /// snapshot: code is assumed not to modify code).
  bool mayWrite(uint64_t lo, uint64_t hi, bool exact = false) const {
    if (unknown && !exact)
      return true;
    for (auto [a, b] : ranges)
      if (a < hi && lo < b)
        return true;
    return false;
  }
};

ChainWrites writesOn(mlir::Value mem);

/// `size` bytes at `addr` as a load on `writes`' chain reads them: read-only
/// image data, or (snapshot) mapped data the chain does not write. In
/// executable memory only stores to known addresses count (the snapshot
/// assumes code does not modify code: protected code keeps its keys and
/// jump bases there and writes its data through pointers). Empty if
/// neither. `writes` may be null (no snapshot reads).
llvm::ArrayRef<uint8_t> imageBytes(const BinaryImage &image,
                                   const ChainWrites *writes, uint64_t addr,
                                   size_t size);

} // namespace kraftwerk::x86

#endif
