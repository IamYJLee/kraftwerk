//===- kraftwerk-wasm.cpp - WebAssembly front-end driver ------------------===//

#include "kraftwerk/Conversion/WasmToLLVM.h"
#include "kraftwerk/Service/PseudoC.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Target/Wasm/Deobfuscate.h"
#include "kraftwerk/Target/Wasm/LiftWasm.h"
#include "kraftwerk/Target/Wasm/VMDevirt.h"
#include "kraftwerk/Wasm/Decoder.h"
#include "kraftwerk/Wasm/Fingerprints.h"
#include "kraftwerk/Wasm/Interpreter.h"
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
    "emit", cl::desc("wat | sections | strings | libraries | ir | vmir | llvm | llvm-opt | c"),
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
static cl::opt<bool> runStartOpt(
    "run-start",
    cl::desc("run start/__wasm_call_ctors in the sandboxed interpreter before extracting strings or folding data"));
static cl::opt<std::string> emulateOpt(
    "emulate",
    cl::desc("run FUNC(arg0,arg1,...) in the sandboxed Wasm interpreter and print the result"));
static cl::opt<bool> deobfStatsOpt(
    "deobfuscate-stats",
    cl::desc("print deobfuscation statistics on stderr"));
static cl::opt<bool> devirtOpt(
    "devirtualize",
    cl::desc("devirtualize bytecode interpreters running over constant data segments"));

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

  if (!emulateOpt.empty()) {
    StringRef spec(emulateOpt);
    StringRef fnName = spec.take_until([](char c) { return c == '('; }).trim();
    auto idx = mod.findFunc(fnName);
    if (!idx) {
      errs() << "function not found: " << fnName << "\n";
      return 1;
    }
    const FuncType *ft = mod.funcType(*idx);
    std::vector<WasmVal> args;
    size_t lp = spec.find('(');
    size_t rp = spec.rfind(')');
    if (lp != StringRef::npos && rp != StringRef::npos && rp > lp + 1) {
      SmallVector<StringRef> parts;
      spec.slice(lp + 1, rp).split(parts, ',');
      for (size_t i = 0; i < parts.size(); ++i) {
        StringRef tok = parts[i].trim();
        ValType vt = (ft && i < ft->params.size()) ? ft->params[i] : ValType::I32;
        if (vt == ValType::I64) {
          int64_t v = 0;
          tok.getAsInteger(0, v);
          args.push_back(WasmVal::i64(v));
        } else if (vt == ValType::F64) {
          args.push_back(WasmVal::f64(std::stod(tok.str())));
        } else if (vt == ValType::F32) {
          args.push_back(WasmVal::f32(std::stof(tok.str())));
        } else {
          int64_t v = 0;
          tok.getAsInteger(0, v);
          args.push_back(WasmVal::i32(static_cast<int32_t>(v)));
        }
      }
    }
    Interpreter interp(mod);
    if (runStartOpt) {
      auto ir = interp.runInit();
      if (!ir.ok)
        errs() << "; warning: start/init failed: " << ir.error << "\n";
    }
    ExecResult res = interp.call(*idx, args);
    if (!res.ok) {
      errs() << "emulate failed (" << res.steps << " steps): " << res.error << "\n";
      return 1;
    }
    outs() << mod.funcDisplayName(*idx) << " -> ";
    if (res.results.empty()) {
      outs() << "void";
    } else {
      for (size_t i = 0; i < res.results.size(); ++i) {
        if (i) outs() << ", ";
        outs() << res.results[i].format();
      }
    }
    outs() << " (" << res.steps << " steps)\n";
    return 0;
  }

  if (emitOpt == "sections") {
    outs() << printSectionsSummary(mod);
    return 0;
  }

  if (emitOpt == "libraries") {
    auto libs = identifyWasmLibraries(mod);
    if (libs.empty()) {
      outs() << "; no recognized toolchains, runtimes, or crypto constants\n";
    } else {
      for (const auto &m : libs)
        outs() << m.kind << "\t" << m.name << "\t" << m.detail << "\n";
    }
    return 0;
  }

  if (emitOpt == "strings") {
    if (runStartOpt) {
      Interpreter interp(mod);
      auto ir = interp.runInit();
      if (!ir.ok)
        errs() << "; warning: start/init failed: " << ir.error << "\n";
      for (const DataString &s : interp.extractMemoryStrings())
        outs() << formatv("0x{0:x-6}  page {1}  \"{2}\"\n", s.addr, s.segIdx, s.value);
    } else {
      for (const DataString &s : mod.extractStrings())
        outs() << formatv("0x{0:x-6}  seg {1}  \"{2}\"\n", s.addr, s.segIdx, s.value);
    }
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

  if (emitOpt == "ir" || emitOpt == "vmir" || emitOpt == "llvm" ||
      emitOpt == "llvm-opt" || emitOpt == "c") {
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

    std::unique_ptr<Interpreter> startInterp;
    if (runStartOpt && (deobfuscateOpt || devirtOpt || emitOpt == "vmir")) {
      startInterp = std::make_unique<Interpreter>(mod);
      auto ir = startInterp->runInit();
      if (!ir.ok) {
        if (deobfStatsOpt)
          errs() << "; start/init not applied: " << ir.error << "\n";
        startInterp.reset();
      }
    }

    if (devirtOpt || emitOpt == "vmir") {
      VMDevirtOptions vopts;
      std::map<uint32_t, std::vector<uint8_t>> snap;
      if (startInterp) {
        for (uint32_t p = 0; p < 16; ++p) {
          if (auto sl = startInterp->readSlice(static_cast<uint64_t>(p) * 65536, 65536))
            snap[p] = std::move(*sl);
        }
        vopts.memorySnapshot = &snap;
      }
      auto runOne = [&](uint32_t fi) {
        auto vr = devirtualizeWasmFunction(mod, fi, **mlirMod, vopts);
        if (deobfStatsOpt && vr.devirtualized)
          errs() << "; " << mod.funcDisplayName(fi) << ": " << vr.note << "\n";
      };
      if (targetIdx) {
        runOne(*targetIdx);
      } else {
        for (const FuncBody &fb : mod.functions)
          runOne(fb.funcIdx);
      }
    }

    if (deobfuscateOpt) {
      DeobfuscateOptions dopts;
      dopts.mba = mbaOpt;
      dopts.opaquePredicates = mbaOpt;
      dopts.snapshot = snapshotOpt || runStartOpt;
      if (startInterp) {
        dopts.readSnapshotBytes = [&startInterp](uint64_t addr, size_t len) {
          return startInterp->readSlice(addr, len);
        };
      }
      DeobfuscateStats st = deobfuscateWasmIR(**mlirMod, mod, dopts);
      if (deobfStatsOpt)
        errs() << "; deobfuscation: " << st.format() << "\n";
    }

    if (emitOpt == "ir" || emitOpt == "vmir") {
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
