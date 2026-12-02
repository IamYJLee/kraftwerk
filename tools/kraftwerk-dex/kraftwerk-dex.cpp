//===- kraftwerk-dex.cpp - DEX/APK command line --------------------------===//
//
//   kraftwerk-dex FILE...                 list classes and methods
//   kraftwerk-dex --dexdump FILE...       listing identical to `dexdump -d`
//   kraftwerk-dex --emit=dex|smali FILE   the `dex` dialect / smali
//   kraftwerk-dex --emit=jir|jir-raw FILE jir, simplified / as lifted
//   kraftwerk-dex --emit=java FILE        structured Java-like pseudocode
//   kraftwerk-dex --emit=jni FILE         JNI C (--difftest-dispatch adds the
//                                         entry points of the JVM difftest)
// --class=DESC / --method=NAME[(PROTO)] select what is imported or lifted;
// --deobfuscate runs the deobfuscation passes on jir (strings, control-flow
// flattening, opaque predicates, MBA, reflection).
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Conversion/JIRToC.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Dex/Apk.h"
#include "kraftwerk/Dex/DexDump.h"
#include "kraftwerk/Dialect/Dex/DexOps.h"
#include "kraftwerk/Dialect/JIR/JIROps.h"
#include "kraftwerk/Target/Dalvik/DexImport.h"
#include "kraftwerk/Target/Dalvik/LiftJIR.h"
#include "kraftwerk/Target/Dalvik/Program.h"

#include "mlir/IR/MLIRContext.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace kraftwerk::dex;

static cl::list<std::string> inputs(cl::Positional, cl::desc("<dex/apk files>"), cl::OneOrMore);
static cl::opt<bool> dexdump("dexdump", cl::desc("Print the listing of `dexdump -d`"));
enum class Emit { List, Dex, Smali, JIR, JIRRaw, JNI, Java, LLVM };
static cl::opt<Emit> emit("emit", cl::desc("Output"), cl::init(Emit::List),
                          cl::values(clEnumValN(Emit::List, "list", "classes and methods"),
                                     clEnumValN(Emit::Dex, "dex", "the dex dialect"),
                                     clEnumValN(Emit::Smali, "smali", "smali"),
                                     clEnumValN(Emit::JIR, "jir", "jir (simplified)"),
                                     clEnumValN(Emit::JIRRaw, "jir-raw", "jir as lifted"),
                                     clEnumValN(Emit::JNI, "jni", "JNI C"),
                                     clEnumValN(Emit::Java, "java", "structured pseudocode"),
                                     clEnumValN(Emit::LLVM, "llvm", "LLVM IR (object operations as runtime calls)")));
static cl::opt<bool> difftestDispatch("difftest-dispatch",
                                      cl::desc("With --emit=jni: add the JVM difftest entry points"));
static cl::list<std::string> classes("class", cl::desc("Class descriptor to import (repeatable)"));
static cl::list<std::string> methods("method", cl::desc("Method name or name(proto) (repeatable)"));
static cl::opt<bool> stats("import-stats", cl::desc("Report import and lift failures"));
static cl::opt<bool> deobf("deobfuscate", cl::desc("Run the deobfuscation passes on jir"));
static cl::opt<unsigned> threads("threads", cl::desc("Threads for lifting (0: all cores)"), cl::init(0));
static cl::opt<std::string> androidJar("android-jar",
                                       cl::desc("android.jar for framework signatures (default: newest SDK platform)"));

static bool selected(StringRef cls, StringRef name, StringRef proto) {
  if (!classes.empty() && !llvm::is_contained(classes, cls.str()))
    return false;
  if (!methods.empty() && !llvm::is_contained(methods, name.str()) &&
      !llvm::is_contained(methods, (name + proto).str()))
    return false;
  return true;
}

/// --emit=list|dex|smali: per DEX file, without lifting.
static int dumpFile(mlir::MLIRContext &ctx, const LoadedDex &ld) {
  ImportOptions opts;
  if (!classes.empty())
    opts.classFilter = [](StringRef d) { return llvm::is_contained(classes, d.str()); };
  if (!methods.empty())
    opts.methodFilter = [](StringRef n, StringRef p) {
      return llvm::is_contained(methods, n.str()) || llvm::is_contained(methods, (n + p).str());
    };
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));
  if (failed(importDexFile(*module, *ld.file, opts)))
    return 1;
  int rc = 0;
  if (failed(mlir::verify(*module))) {
    errs() << "error: import produced invalid IR\n";
    rc = 1;
  }
  unsigned nMethods = 0, nFailed = 0;
  for (auto cls : module->getOps<ClassOp>()) {
    for (auto m : cls.getBody().getOps<MethodOp>()) {
      ++nMethods;
      if (auto e = m->getAttrOfType<mlir::StringAttr>("dex.error")) {
        ++nFailed;
        if (stats)
          errs() << cls.getName() << "->" << m.getName() << m.getProto() << ": " << e.getValue() << "\n";
      }
    }
    if (emit == Emit::List) {
      outs() << cls.getName() << "\n";
      for (auto m : cls.getBody().getOps<MethodOp>())
        outs() << "  " << m.getName() << m.getProto() << (m.getBody().empty() ? "  (no code)" : "") << "\n";
    } else if (emit == Emit::Smali) {
      printSmali(cls, outs());
      outs() << "\n";
    }
  }
  if (emit == Emit::Dex)
    module->print(outs());
  if (stats)
    errs() << ld.file->location() << ": " << nMethods << " methods, " << nFailed << " not imported\n";
  return rc;
}

/// --emit=jir|jir-raw|java|jni: lift the selected methods of the program.
static int liftProgram(mlir::MLIRContext &ctx, StringRef path) {
  auto prog = DexProgram::open(path, ctx, androidJar);
  if (!prog) {
    errs() << "error: " << toString(prog.takeError()) << "\n";
    return 1;
  }
  std::vector<std::string> syms;
  for (auto cls : (*prog)->dexModule().getOps<ClassOp>())
    for (auto m : cls.getBody().getOps<MethodOp>())
      if (!m.getBody().empty() && selected(cls.getName(), m.getName(), m.getProto()))
        syms.push_back((cls.getName() + "->" + m.getName() + m.getProto()).str());
  int rc = 0;
  mlir::OwningOpRef<mlir::ModuleOp> out = mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));
  unsigned nLifted = 0, nFail = 0;
  if (emit == Emit::JIRRaw) {
    for (const std::string &s : syms) {
      std::string error;
      if (failed(liftMethod((*prog)->method(s), *out, error))) {
        ++nFail;
        errs() << s << ": lift: " << error << "\n";
      } else {
        ++nLifted;
      }
    }
    if (failed(mlir::verify(*out))) {
      errs() << "error: lift produced invalid IR\n";
      rc = 1;
    }
  } else {
    // In parallel (--threads), each method in its own module; methods that
    // fail are reported and skipped.
    std::vector<std::string> failures;
    DeobfuscateStats ds;
    if (failed((*prog)->liftParallel(syms, *out, deobf, failures, &ds, threads))) {
      errs() << "error: lifting failed\n";
      rc = 1;
    }
    for (const std::string &f : failures)
      errs() << f << "\n";
    nFail = unsigned(failures.size());
    nLifted = unsigned(syms.size()) - nFail;
    if (deobf)
      errs() << "deobfuscation: " << ds.strings << " strings decrypted, " << ds.threaded << " jumps threaded, "
             << ds.predicates << " opaque predicates, " << ds.mbaSimplified << " MBA simplifications, "
             << ds.reflective << " reflective calls resolved, " << ds.rounds << " rounds\n";
  }
  if (stats)
    errs() << path << ": " << nLifted << " lifted, " << nFail << " failed\n";
  if (emit == Emit::JNI) {
    std::string error;
    kraftwerk::jir::JNIOptions jo;
    jo.difftestDispatch = difftestDispatch;
    if (failed(kraftwerk::jir::printJNIC(*out, outs(), error, jo))) {
      errs() << "error: " << error << "\n";
      rc = 1;
    }
  } else if (emit == Emit::LLVM) {
    llvm::LLVMContext llctx;
    std::unique_ptr<llvm::Module> mod;
    std::string error;
    if (failed(kraftwerk::jir::translateToLLVMIR(*out, llctx, mod, error))) {
      errs() << "error: " << error << "\n";
      rc = 1;
    } else {
      mod->print(outs(), nullptr);
    }
  } else if (emit == Emit::Java) {
    for (auto f : out->getOps<mlir::func::FuncOp>()) {
      kraftwerk::jir::printPseudoJava(f, outs());
      outs() << "\n";
    }
  } else {
    out->print(outs());
  }
  return rc;
}

int main(int argc, char **argv) {
  InitLLVM init(argc, argv);
  kraftwerk::installCopyrightVersion();
  cl::ParseCommandLineOptions(
      argc, argv, kraftwerk::withCopyright("Kraftwerk DEX tool\n").c_str());
  mlir::MLIRContext ctx;
  ctx.getOrLoadDialect<DexDialect>();
  int rc = 0;
  bool lifting = emit == Emit::JIR || emit == Emit::JIRRaw || emit == Emit::JNI || emit == Emit::Java ||
                 emit == Emit::LLVM;
  for (const std::string &path : inputs) {
    if (lifting && !dexdump) {
      rc |= liftProgram(ctx, path);
      continue;
    }
    if (dexdump)
      outs() << "Processing '" << path << "'...\n";
    auto files = loadDexFiles(path);
    if (!files) {
      errs() << "error: " << toString(files.takeError()) << "\n";
      rc = 1;
      continue;
    }
    if (dexdump) {
      for (size_t i = 0; i < files->size(); ++i)
        dumpDexFile(outs(), *(*files)[i].file, path, i, files->size());
      continue;
    }
    for (auto &ld : *files)
      rc |= dumpFile(ctx, ld);
  }
  return rc;
}
