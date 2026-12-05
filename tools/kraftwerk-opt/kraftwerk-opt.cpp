//===- kraftwerk-opt.cpp - Kraftwerk pass driver ----------------------------------===//

#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Dialect/Dex/DexDialect.h"
#include "kraftwerk/Dialect/JIR/JIRDialect.h"
#include "kraftwerk/Dialect/Mach/MachDialect.h"
#include "kraftwerk/Dialect/Wasm/WasmDialect.h"
#include "kraftwerk/Target/X86/Passes.h"
#ifdef KRAFTWERK_HAVE_SIMBA
#include "kraftwerk/MBA/MBA.h"
#endif

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

int main(int argc, char **argv) {
  mlir::registerTransformsPasses();
  kraftwerk::registerKraftwerkConversionPasses();
  kraftwerk::x86::registerX86Passes();
#ifdef KRAFTWERK_HAVE_SIMBA
  kraftwerk::mba::registerMBAPasses();
#endif

  mlir::DialectRegistry registry;
  registry.insert<kraftwerk::mach::MachDialect, kraftwerk::dex::DexDialect, kraftwerk::jir::JIRDialect, kraftwerk::wasmir::WasmDialect, mlir::arith::ArithDialect, mlir::math::MathDialect,
                  mlir::cf::ControlFlowDialect, mlir::func::FuncDialect,
                  mlir::LLVM::LLVMDialect, mlir::vector::VectorDialect>();
  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv,
                        kraftwerk::withCopyright("Kraftwerk optimizer driver"),
                        registry));
}
