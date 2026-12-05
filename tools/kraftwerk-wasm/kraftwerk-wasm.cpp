//===- kraftwerk-wasm.cpp - WebAssembly front-end driver ------------------===//

#include "kraftwerk/Conversion/WasmToLLVM.h"
#include "kraftwerk/Service/PseudoC.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Target/Wasm/Deobfuscate.h"
#include "kraftwerk/Target/Wasm/LiftWasm.h"
#include "kraftwerk/Wasm/Decoder.h"
#include "kraftwerk/Wasm/Module.h"
#include "kraftwerk/Wasm/WAT.h"

#include "mlir/IR/MLIRContext.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace kraftwerk::wasm;

static cl::opt<std::string> inputFile(cl::Positional, cl::desc("<file.wasm>"),
                                      cl::Required);
static cl::opt<bool> listFuncs("list-functions",
                               cl::desc("list all functions (imports and defined)"));
static cl::opt<std::string> funcOpt("func",
                                    cl::desc("function name or index to inspect/lift"));
static cl::opt<std::string> emitOpt(
    "emit", cl::desc("wat | sections | strings | ir | llvm | llvm-opt | c"),
    cl::init("wat"));
static cl::opt<bool> showOffsets("offsets",
                                 cl::desc("show file byte offsets in WAT output"));
static cl::opt<bool> emitDataInit(
    "emit-data-init",
    cl::desc("emit @__wasm_init_memory(ptr) helper in LLVM output (for difftest)"));
static cl::opt<bool> deobfuscateOpt(
    "deobfuscate",
    cl::desc("run Wasm deobfuscation passes (stack promotion, data folding, call_indirect, unflattening, MBA, opaque predicates)"));
static cl::opt<bool> mbaOpt(
    "mba",
    cl::desc("enable SiMBA++ MBA simplification and Z3 opaque-predicate proofs"),
    cl::init(true));
static cl::opt<bool> snapshotOpt(
    "snapshot",
    cl::desc("treat active data segments as read-only when folding constant loads"));
static cl::opt<bool> deobfStatsOpt(
    "deobfuscate-stats",
    cl::desc("print deobfuscation statistics on stderr"));

int main(int argc, char **argv) {
  InitLLVM init(argc, argv);
  kraftwerk::installCopyrightVersion();
  cl::ParseCommandLineOptions(
      argc, argv, kraftwerk::withCopyright("Kraftwerk WebAssembly front end\n").c_str());

  auto buf = MemoryBuffer::getFileOrSTDIN(inputFile, /*IsText=*/false);
  if (!buf) {
    errs() << inputFile << ": " << buf.getError().message() << "\n";
    return 1;
  }
  ArrayRef<uint8_t> bytes(
      reinterpret_cast<const uint8_t *>((*buf)->getBufferStart()),
      (*buf)->getBufferSize());

  auto modOrErr = decodeModule(bytes);
  if (!modOrErr) {
    errs() << inputFile << ": " << toString(modOrErr.takeError()) << "\n";
    return 1;
  }
  const kraftwerk::wasm::Module &mod = **modOrErr;

  if (listFuncs) {
    for (uint32_t i = 0; i < mod.totalFuncCount(); ++i) {
      const FuncType *ft = mod.funcType(i);
      const FuncBody *fb = mod.funcBody(i);
      outs() << formatv("{0,4}  {1,-6}  {2,-32}  {3}",
                        i, mod.isImportedFunc(i) ? "import" : "def",
                        mod.funcDisplayName(i),
                        ft ? ft->format() : "(?)");
      if (fb)
        outs() << formatv("  [{0} bytes, {1} insns]", fb->byteSize, fb->insns.size());
      outs() << "\n";
    }
    return 0;
  }

  if (emitOpt == "sections") {
    outs() << printSectionsSummary(mod);
    return 0;
  }

  if (emitOpt == "strings") {
    for (const DataString &s : mod.extractStrings())
      outs() << formatv("0x{0:x-6}  seg {1}  \"{2}\"\n", s.addr, s.segIdx, s.value);
    return 0;
  }

  if (emitOpt == "wat") {
    WATPrintOptions popts;
    popts.showOffsets = showOffsets;
    if (!funcOpt.empty()) {
      auto idx = mod.findFunc(funcOpt);
      if (!idx) {
        errs() << "function not found: " << funcOpt << "\n";
        return 1;
      }
      outs() << printFunctionWAT(mod, *idx, popts).text;
    } else {
      outs() << printModuleWAT(mod, popts);
    }
    return 0;
  }

  if (emitOpt == "ir" || emitOpt == "llvm" || emitOpt == "llvm-opt" || emitOpt == "c") {
    mlir::MLIRContext ctx;
    LiftOptions lopts;
    lopts.cleanup = true;

    std::optional<uint32_t> targetIdx;
    if (!funcOpt.empty()) {
      targetIdx = mod.findFunc(funcOpt);
      if (!targetIdx) {
        errs() << "function not found: " << funcOpt << "\n";
        return 1;
      }
    }

    auto mlirMod = targetIdx ? liftFunction(ctx, mod, *targetIdx, lopts)
                             : liftModule(ctx, mod, lopts);
    if (!mlirMod) {
      errs() << "lift error: " << toString(mlirMod.takeError()) << "\n";
      return 1;
    }

    if (deobfuscateOpt) {
      DeobfuscateOptions dopts;
      dopts.mba = mbaOpt;
      dopts.opaquePredicates = mbaOpt;
      dopts.snapshot = snapshotOpt;
      DeobfuscateStats st = deobfuscateWasmIR(**mlirMod, mod, dopts);
      if (deobfStatsOpt)
        errs() << "; deobfuscation: " << st.format() << "\n";
    }

    if (emitOpt == "ir") {
      (*mlirMod)->print(outs());
      outs() << "\n";
      return 0;
    }

    LLVMContext llvmCtx;
    WasmToLLVMOptions topts;
    topts.optimize = (emitOpt == "llvm-opt" || emitOpt == "c");
    topts.emitDataInit = emitDataInit;
    auto llvmMod = translateWasmToLLVM(**mlirMod, mod, llvmCtx, topts);
    if (!llvmMod) {
      errs() << "llvm translation error: " << toString(llvmMod.takeError()) << "\n";
      return 1;
    }

    if (emitOpt == "llvm" || emitOpt == "llvm-opt") {
      (*llvmMod)->print(outs(), nullptr);
      return 0;
    }

    // Pseudo C view
    for (Function &f : **llvmMod) {
      if (f.isDeclaration() || f.getName().starts_with("__wasm_"))
        continue;
      auto pc = kraftwerk::service::printPseudoC(f, 0);
      outs() << pc.text << "\n";
    }
    return 0;
  }

  errs() << "unknown --emit=" << emitOpt << "\n";
  return 1;
}
