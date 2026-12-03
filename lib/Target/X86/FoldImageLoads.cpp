//===- FoldImageLoads.cpp - Constant data from the binary -----------------===//
//
// kraftwerk-fold-image-loads replaces a mach.load whose address is a constant in
// a segment that is not writable by the bytes stored there: constant pools,
// string literals, lookup tables. A write to such a segment would fault, so
// the value cannot have changed. Writable data (.data, the GOT, PE sections
// marked writable) is left alone, unless the image is a memory snapshot
// (BinaryImage::isSnapshot): then a load is folded when no store on its
// memory chain back to the function entry may write it (stores to constant
// addresses elsewhere and to the stack are disjoint; any other store, a
// call or anything unknown on the chain keeps the load).
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/X86/Passes.h"

#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/X86/ImageMemory.h"
#include "kraftwerk/Target/Common/ArchState.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseSet.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
using namespace kraftwerk;

namespace {

struct FoldImageLoadsPass
    : PassWrapper<FoldImageLoadsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FoldImageLoadsPass)

  explicit FoldImageLoadsPass(const BinaryImage &image) : image(image) {}

  StringRef getArgument() const override { return "kraftwerk-fold-image-loads"; }
  StringRef getDescription() const override {
    return "Fold loads from read-only segments of the lifted binary";
  }
  void getDependentDialects(DialectRegistry &r) const override {
    r.insert<arith::ArithDialect>();
  }

  void runOnOperation() override {
    SmallVector<mach::LoadOp> loads;
    getOperation().walk([&](mach::LoadOp ld) { loads.push_back(ld); });
    for (mach::LoadOp ld : loads) {
      APInt addr;
      if (!matchPattern(ld.getAddr(), m_ConstantInt(&addr)))
        continue;
      unsigned w = ld.getType().getIntOrFloatBitWidth();
      uint64_t a = addr.getZExtValue();
      ArrayRef<uint8_t> bytes = image.readOnlyBytes(a, w / 8);
      if (bytes.empty() && image.isSnapshot()) {
        x86::ChainWrites writes = x86::writesOn(ld.getMem());
        bytes = x86::imageBytes(image, &writes, a, w / 8);
      }
      if (bytes.empty())
        continue;
      APInt v(w, 0);
      for (unsigned i = 0; i < w / 8; ++i)
        v.insertBits(APInt(8, bytes[i]), 8 * i);
      OpBuilder b(ld);
      Value c = arith::ConstantOp::create(b, ld.getLoc(), ld.getType(),
                                          b.getIntegerAttr(ld.getType(), v));
      ld.getResult().replaceAllUsesWith(c);
      ld.erase();
    }
  }

  const BinaryImage &image;
};

} // namespace

std::unique_ptr<Pass>
kraftwerk::x86::createFoldImageLoadsPass(const BinaryImage &image) {
  return std::make_unique<FoldImageLoadsPass>(image);
}
