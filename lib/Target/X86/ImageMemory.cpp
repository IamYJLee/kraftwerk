//===- ImageMemory.cpp - What a load reads from the binary ----------------===//

#include "kraftwerk/Target/X86/ImageMemory.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Target/Common/ArchState.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
using namespace kraftwerk;

namespace {

/// Applies `f` to every value flowing into a block argument; false if a
/// predecessor is unknown or `f` fails.
bool forIncoming(BlockArgument arg, llvm::function_ref<bool(Value)> f) {
  Block *blk = arg.getOwner();
  if (blk->hasNoPredecessors())
    return false;
  for (auto it = blk->pred_begin(); it != blk->pred_end(); ++it) {
    auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
    if (!br)
      return false;
    Value in =
        br.getSuccessorOperands(it.getSuccessorIndex())[arg.getArgNumber()];
    if (!in || !f(in))
      return false;
  }
  return true;
}

/// sp at entry plus or minus constants (also through block arguments all of
/// whose incoming values are).
bool isStack(Value v, int spIdx, llvm::DenseSet<Value> &seen) {
  for (unsigned depth = 0; depth < 64; ++depth) {
    APInt k;
    if (auto add = v.getDefiningOp<arith::AddIOp>()) {
      if (matchPattern(add.getRhs(), m_ConstantInt(&k)))
        v = add.getLhs();
      else if (matchPattern(add.getLhs(), m_ConstantInt(&k)))
        v = add.getRhs();
      else
        return false;
      continue;
    }
    if (auto sub = v.getDefiningOp<arith::SubIOp>()) {
      if (!matchPattern(sub.getRhs(), m_ConstantInt(&k)))
        return false;
      v = sub.getLhs();
      continue;
    }
    auto arg = dyn_cast<BlockArgument>(v);
    if (!arg)
      return false;
    if (arg.getOwner()->isEntryBlock())
      return int(arg.getArgNumber()) == spIdx;
    if (!seen.insert(v).second)
      return true; // a cycle adds no other source
    return forIncoming(arg, [&](Value in) { return isStack(in, spIdx, seen); });
  }
  return false;
}

} // namespace

x86::ChainWrites x86::writesOn(Value mem) {
  ChainWrites w;
  int spIdx = -1;
  Region *r = mem.getParentRegion();
  if (auto fn = r ? r->getParentOfType<func::FuncOp>() : nullptr)
    if (const common::ArchInfo *ai = common::archOf(fn))
      spIdx = int(ai->spIdx);
  llvm::DenseSet<Value> seen;
  llvm::SmallVector<Value> work{mem};
  while (!work.empty()) {
    Value m = work.pop_back_val();
    if (!seen.insert(m).second)
      continue;
    if (auto arg = dyn_cast<BlockArgument>(m)) {
      if (arg.getOwner()->isEntryBlock())
        continue; // the image's memory
      if (!forIncoming(arg, [&](Value in) {
            work.push_back(in);
            return true;
          }))
        w.unknown = true;
      continue;
    }
    auto st = m.getDefiningOp<mach::StoreOp>();
    if (!st) {
      // A call, a system call, ...: unknown writes; continue through the
      // memory it was given, for the known ones before it.
      w.unknown = true;
      if (Operation *d = m.getDefiningOp())
        for (Value o : d->getOperands())
          if (isa<mach::MemType>(o.getType()))
            work.push_back(o);
      continue;
    }
    APInt k;
    unsigned bytes = (st.getValue().getType().getIntOrFloatBitWidth() + 7) / 8;
    if (matchPattern(st.getAddr(), m_ConstantInt(&k))) {
      w.ranges.push_back({k.getZExtValue(), k.getZExtValue() + bytes});
    } else {
      llvm::DenseSet<Value> stackSeen;
      if (!isStack(st.getAddr(), spIdx, stackSeen))
        w.unknown = true;
    }
    work.push_back(st.getMem());
  }
  return w;
}

llvm::ArrayRef<uint8_t> x86::imageBytes(const BinaryImage &image,
                                        const ChainWrites *writes,
                                        uint64_t addr, size_t size) {
  llvm::ArrayRef<uint8_t> bytes = image.readOnlyBytes(addr, size);
  if (!bytes.empty() || !writes || !image.isSnapshot() ||
      writes->mayWrite(addr, addr + size, image.isExecutable(addr)))
    return bytes;
  return image.mappedBytes(addr, size);
}
