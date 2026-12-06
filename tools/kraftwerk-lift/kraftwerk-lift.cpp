//===- kraftwerk-lift.cpp - Lift functions from a binary -----------------------===//
//
//   kraftwerk-lift BINARY --func=SYMBOL|0xADDR [--func=...] [-O] [--emit=mach|llvm]
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Dialect/Mach/MachDialect.h"
#include "kraftwerk/Emu/LoaderEmulator.h"
#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/AArch64/Decoder.h"
#include "kraftwerk/Target/AArch64/Lifter.h"
#include "kraftwerk/Target/AArch64/SemBuilder.h"
#include "kraftwerk/Target/X86/Lifter.h"
#include "kraftwerk/Target/X86/Passes.h"
#include "kraftwerk/Target/X86/Resolve.h"
#include "kraftwerk/VM/Devirtualize.h"
#ifdef KRAFTWERK_HAVE_SIMBA
#include "kraftwerk/MBA/MBA.h"
#endif
#include "kraftwerk/Target/X86/SemBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/raw_ostream.h"

#include <map>
#include <chrono>
#include <deque>
#include <set>

using namespace llvm;

static cl::opt<std::string> inputFile(cl::Positional, cl::Optional,
                                      cl::desc("<binary>"));
static cl::list<std::string> funcs("func", cl::desc("symbol or 0xADDR"));
static cl::opt<std::string> hexCode(
    "hex", cl::desc("lift raw code given as hex bytes instead of a binary"));
static cl::opt<std::string> archName(
    "arch", cl::desc("architecture of --hex code and --list-semantics: "
                     "x86-64 (default) or aarch64"),
    cl::init("x86-64"));
static cl::opt<bool> listMCOpcodes(
    "list-mc-opcodes",
    cl::desc("with --arch=aarch64: print every LLVM MC opcode name (for "
             "writing semantics)"));
static cl::opt<uint64_t> hexBase("base", cl::init(0x1000),
                                 cl::desc("load address for --hex"));
static cl::opt<bool> optimize("O", cl::desc("canonicalize + CSE"));
enum class Emit { Mach, LLVM };
static cl::opt<Emit> emit("emit", cl::init(Emit::Mach),
                          cl::values(clEnumValN(Emit::Mach, "mach", "mach"),
                                     clEnumValN(Emit::LLVM, "llvm",
                                                "LLVM IR")));
static cl::opt<bool> stateWrapper(
    "state-wrapper", cl::desc("emit <name>.state(ptr) test wrappers"));
static cl::opt<bool> survey(
    "survey", cl::desc("lift every function symbol (or each --func) and "
                       "report unsupported mnemonics instead of IR"));
static cl::opt<bool> surveyFollow(
    "survey-follow", cl::init(true),
    cl::desc("in --survey, also lift the targets of direct calls"));
static cl::opt<bool> snapshot(
    "snapshot",
    cl::desc("treat the binary as a memory snapshot (a dump): memory a "
             "function does not write keeps the image's bytes, writable or "
             "not (protected code keeps keys and jump bases there)"));
static cl::opt<std::string> slice("slice", cl::desc("universal (fat) Mach-O files: the slice to load (arm64, arm64e, x86_64, ...); default arm64, then arm64e, then x86_64"));
static cl::opt<bool> emulateLoader(
    "emulate-loader",
    cl::desc("run the image's loader stub (PE) in Unicorn first and lift "
             "from the state it hands over: decrypted memory, resolved "
             "import slots, pages made writable"));
static cl::opt<unsigned long long> stopAt(
    "stop-at", cl::init(0),
    cl::desc("with --emulate-loader: stop at this address instead of the "
             "first new section entered after an API call"));
static cl::opt<std::string> emulateArgs(
    "emulate-args", cl::init(""),
    cl::desc("with --emulate-loader: command-line arguments of the program"));
static cl::opt<bool> emulateLog(
    "emulate-log", cl::desc("with --emulate-loader: print API calls and "
                            "resolved slots"));
static cl::opt<bool> emulateAnyway(
    "emulate-anyway",
    cl::desc("use the emulated state even if the loader did not hand over"));
static cl::opt<unsigned long long> emulateLimit(
    "emulate-limit", cl::init(0),
    cl::desc("with --emulate-loader: instruction limit (0 = default)"));
static cl::opt<bool> mbaSimplify(
    "mba", cl::desc("simplify mixed boolean-arithmetic expressions with "
                    "SiMBA (implies -O; exact results only)"));
static cl::opt<bool> resolve(
    "resolve",
    cl::desc("resolve indirect jumps (jump tables, constant targets) and "
             "constant conditional branches by iterating lift and simplify"));
static cl::opt<bool> surveyUnresolved(
    "survey-unresolved",
    cl::desc("with --survey --resolve: print each indirect jump left"));
static cl::opt<unsigned> resolveIterations(
    "resolve-iterations", cl::init(256),
    cl::desc("with --resolve: maximum lift/simplify iterations"));
static cl::opt<bool> resolveStats(
    "resolve-stats", cl::desc("with --resolve: print what was resolved"));
static cl::opt<bool> devirtualizeOpt(
    "devirtualize",
    cl::desc("evaluate lifted functions through a VM interpreter"));
static cl::opt<bool> noVectorize(
    "no-vectorize",
    cl::desc("with -O/--abi: keep lane-wise SSE code scalar"));
static cl::opt<std::string> abi(
    "abi",
    cl::desc("apply a calling convention (sysv or win64): stack promotion "
             "plus pruning of state the convention makes dead (implies -O)"),
    cl::value_desc("convention"));
static cl::opt<unsigned> stackArgBytes(
    "stack-arg-bytes", cl::init(64),
    cl::desc("with --promote-stack: stack argument bytes a callee may access"));
static cl::opt<std::string> surveyPromote(
    "survey-promote",
    cl::desc("in --survey, also run stack promotion (none) or the --abi "
             "pipeline (sysv, win64) on gap-free functions and report how "
             "many ops and memory ops it removes"),
    cl::value_desc("convention"));
static cl::opt<unsigned> surveyExamples(
    "survey-examples", cl::init(1),
    cl::desc("example instructions printed per mnemonic in --survey"));
static cl::opt<std::string> promoteStack(
    "promote-stack",
    cl::desc("promote private stack slots to SSA (implies -O), assuming the "
             "calling convention none, sysv or win64"),
    cl::value_desc("convention"));
static cl::opt<bool> listFunctions(
    "list-functions", cl::desc("print the known function starts of BINARY"));
static cl::opt<bool> listSemantics(
    "list-semantics",
    cl::desc("print supported mnemonics: those with a semantic, then VEX "
             "mnemonics lifted with the semantic of their legacy SSE form"));

namespace {
/// Per-mnemonic coverage counts for --survey.
/// Lifts with the front end of the image's architecture.
static mlir::LogicalResult
liftAny(mlir::ModuleOp module, const kraftwerk::BinaryImage &image,
        uint64_t addr, StringRef name,
        const kraftwerk::common::LiftOptions &opts) {
  return kraftwerk::x86::liftForImage(module, image, addr, name, opts);
}

struct Survey {
  struct Entry {
    unsigned insns = 0;
    std::set<uint64_t> funcs;
    std::vector<std::string> examples;
  };
  std::map<std::string, Entry> byMnemonic;
  std::map<std::string, unsigned> otherErrors;
  std::map<std::string, std::vector<std::string>> otherExamples;
  unsigned functions = 0, clean = 0, followed = 0;
  unsigned rTables = 0, rConst = 0, rBranches = 0, rRevoked = 0,
           rUnresolved = 0, rImports = 0, rStubs = 0;
  unsigned promotedFns = 0, promoteFailures = 0;
  uint64_t memOpsBefore = 0, memOpsAfter = 0;
  std::map<std::string, unsigned> promoteOutcomes;
  double canonTime = 0, promoteTime = 0;
#ifdef KRAFTWERK_HAVE_SIMBA
  kraftwerk::mba::SimplifyStats mbaStats{0, 0, 0, {}, 20};
#endif
  uint64_t opsBefore = 0, opsAfter = 0;
  std::set<uint64_t> covered; // addresses of lifted instructions

  void run(const kraftwerk::BinaryImage &image, ArrayRef<uint64_t> addrs) {
    this->image = &image;
    mlir::MLIRContext ctx;
    ctx.loadDialect<kraftwerk::mach::MachDialect, mlir::arith::ArithDialect, mlir::math::MathDialect,
                    mlir::cf::ControlFlowDialect, mlir::func::FuncDialect>();
    std::string lastError;
    mlir::ScopedDiagnosticHandler handler(&ctx, [&](mlir::Diagnostic &d) {
      lastError = d.str();
      return mlir::success();
    });
    std::deque<uint64_t> work(addrs.begin(), addrs.end());
    std::set<uint64_t> queued(addrs.begin(), addrs.end());
    while (!work.empty()) {
      uint64_t addr = work.front();
      work.pop_front();
      ++functions;
      std::set<uint64_t> seen;
      bool dirty = false;
      kraftwerk::x86::LiftOptions opts;
      opts.onUnsupported = [&](uint64_t at, StringRef mnem, StringRef text,
                               StringRef reason) {
        dirty = true;
        if (!seen.insert(at).second)
          return;
        std::string key = mnem.str();
        if (reason != "no semantics")
          key += " (" + reason.str() + ")";
        Entry &e = byMnemonic[key];
        ++e.insns;
        e.funcs.insert(addr);
        if (e.examples.size() < surveyExamples)
          e.examples.push_back(text.str());
      };
      auto module = mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));
      lastError.clear();
      kraftwerk::x86::ResolveStats rs;
      bool liftFailed =
          resolve ? failed(kraftwerk::x86::liftFunctionResolved(
                        module, image, addr, "f" + utohexstr(addr), opts,
                        resolveOpts(), &rs))
                  : failed(liftAny(module, image, addr, "f" + utohexstr(addr),
                                   opts));
      if (resolve) {
        rTables += rs.tables;
        rConst += rs.constantTargets;
        rBranches += rs.foldedBranches;
        rRevoked += rs.revoked;
        module.walk([&](kraftwerk::mach::JumpIndirectOp j) {
          // Defaults of resolved switches do not count as unresolved.
          if (isa_and_present<mlir::cf::SwitchOp>(
                  j->getBlock()->getSinglePredecessor()
                      ? j->getBlock()->getSinglePredecessor()->getTerminator()
                      : nullptr))
            return;
          if (j->hasAttr("kraftwerk.import")) {
            ++rImports;
            return;
          }
          if (matchPattern(j.getTarget(), mlir::m_Constant())) {
            ++rStubs;
            return;
          }
          ++rUnresolved;
          if (surveyUnresolved) {
            std::string shape;
            llvm::raw_string_ostream os(shape);
            mlir::Value t = j.getTarget();
            for (int d = 0; d < 4 && t; ++d) {
              mlir::Operation *def = t.getDefiningOp();
              if (!def) {
                os << "block-arg";
                break;
              }
              os << def->getName().getStringRef() << " ";
              t = def->getNumOperands() ? def->getOperand(def->getNumOperands() == 2 &&
                                                          isa<kraftwerk::mach::LoadOp>(def) ? 1 : 0)
                                        : mlir::Value();
            }
            std::string at;
            llvm::raw_string_ostream as(at);
            j.getLoc().print(as);
            outs() << "unresolved in f" << utohexstr(addr) << " at " << at
                   << ": " << shape << "\n";
          }
        });
      }
      if (liftFailed) {
        // Strip the leading "ADDR: " to group by message.
        StringRef msg(lastError);
        msg = msg.split(": ").second;
        std::string key = msg.split(" '").first.str();
        ++otherErrors[key];
        auto &ex = otherExamples[key];
        if (ex.size() < surveyExamples)
          ex.push_back(lastError);
        dirty = true;
      }
      module.walk([&](mlir::Operation *op) {
        if (auto nl = dyn_cast<mlir::NameLoc>(op->getLoc())) {
          uint64_t a;
          StringRef n = nl.getName().getValue();
          n.consume_front("0x");
          if (!n.getAsInteger(16, a))
            covered.insert(a);
        }
      });
      if (surveyFollow)
        module.walk([&](kraftwerk::mach::CallOp call) {
          llvm::APInt target;
          if (mlir::matchPattern(call.getTarget(), mlir::m_ConstantInt(&target)) &&
              image.isExecutable(target.getZExtValue()) &&
              queued.insert(target.getZExtValue()).second) {
            ++followed;
            work.push_back(target.getZExtValue());
          }
        });
      if (!dirty && !surveyPromote.empty())
        promote(module);
      module.erase();
      if (!dirty)
        ++clean;
    }
  }

  static unsigned countOps(mlir::ModuleOp m) {
    unsigned n = 0;
    m.walk([&](mlir::Operation *) { ++n; });
    return n;
  }
  static unsigned countMemOps(mlir::ModuleOp m) {
    unsigned n = 0;
    m.walk([&](mlir::Operation *op) {
      n += isa<kraftwerk::mach::LoadOp, kraftwerk::mach::StoreOp>(op);
    });
    return n;
  }

  const kraftwerk::BinaryImage *image = nullptr;

  static kraftwerk::x86::ResolveOptions resolveOpts() {
    kraftwerk::x86::ResolveOptions ro;
    if (auto c = kraftwerk::common::parseConvention(surveyPromote))
      ro.stack.convention = *c;
#ifdef KRAFTWERK_HAVE_SIMBA
    if (mbaSimplify) {
      ro.proveCondition = kraftwerk::mba::proveConstantCondition;
      ro.proveConstantValue = kraftwerk::mba::proveConstantValue;
      ro.mbaPass = [] { return kraftwerk::mba::createSimplifyMBAPass({}); };
      ro.stack.proveStackOffset = kraftwerk::mba::proveStackOffset;
      ro.proveConditionUnder = kraftwerk::mba::proveConditionUnderCode;
    }
#endif
    return ro;
  }

  void promote(mlir::ModuleOp module) {
    mlir::MLIRContext *ctx = module.getContext();
    mlir::PassManager pm(ctx);
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
    auto t0 = std::chrono::steady_clock::now();
    if (failed(pm.run(module))) {
      ++promoteFailures;
      return;
    }
    auto t1 = std::chrono::steady_clock::now();
    canonTime += std::chrono::duration<double>(t1 - t0).count();
    unsigned before = countMemOps(module);
    opsBefore += countOps(module);
    mlir::PassManager pm2(ctx);
    kraftwerk::x86::PromoteStackOptions po;
    po.convention = *kraftwerk::common::parseConvention(surveyPromote);
    po.stackArgBytes = stackArgBytes;
    // The pipeline runs the pass twice; keep the last outcome per function.
    std::map<std::string, std::string> last;
    po.onResult = [&](StringRef fn, StringRef outcome, unsigned) {
      last[fn.str()] = outcome.str();
    };
    pm2.addNestedPass<mlir::func::FuncOp>(
        kraftwerk::x86::createFoldImageLoadsPass(*image));
    if (po.convention == kraftwerk::x86::Convention::None)
      kraftwerk::x86::addPromoteStackPipeline(pm2, po);
    else
      kraftwerk::x86::addAbiPipeline(pm2, po);
#ifdef KRAFTWERK_HAVE_SIMBA
    if (mbaSimplify) {
      pm2.addNestedPass<mlir::func::FuncOp>(
          kraftwerk::mba::createSimplifyMBAPass({}, &mbaStats));
      pm2.addPass(mlir::createCanonicalizerPass());
    }
#endif
    (void)mlir::applyPassManagerCLOptions(pm2);
    bool ok = succeeded(pm2.run(module)) && succeeded(mlir::verify(module));
    promoteTime += std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t1)
                       .count();
    static const bool debug = getenv("KRAFTWERK_PROMOTE_DEBUG") != nullptr;
    for (auto &[fn, outcome] : last) {
      ++promoteOutcomes[outcome];
      if (debug)
        errs() << "promote-outcome " << fn << ": " << outcome << "\n";
    }
    if (!ok) {
      ++promoteFailures;
      return;
    }
    unsigned after = countMemOps(module);
    opsAfter += countOps(module);
    memOpsBefore += before;
    memOpsAfter += after;
    if (after < before)
      ++promotedFns;
  }

  void print(const kraftwerk::BinaryImage &image, raw_ostream &os) const {
    os << "functions: " << functions << " (" << followed
       << " found through calls), lifted without gaps: " << clean << "\n";
    if (resolve)
      os << "resolution: " << rTables << " jump tables, " << rConst
         << " constant targets, " << rBranches << " constant branches ("
         << rRevoked << " revoked); left: " << rImports
         << " jumps to imports, " << rStubs
         << " stubs (constant: untaken sides, code without semantics), "
         << rUnresolved << " unresolved\n";
#ifdef KRAFTWERK_HAVE_SIMBA
    if (mbaSimplify && !surveyPromote.empty())
      os << "mba: " << mbaStats.candidates << " candidates, "
         << mbaStats.simplified << " simplified, " << mbaStats.rejected
         << " rejected\n";
    if (mbaSimplify)
      for (const std::string &ex : mbaStats.examples)
        os << "  " << ex << "\n";
#endif
    if (!surveyPromote.empty())
      os << (surveyPromote == "none" ? "stack promotion (" : "abi (")
         << surveyPromote << "): all ops " << opsBefore << " -> " << opsAfter
         << ", " << promotedFns
         << " functions changed, memory ops " << memOpsBefore << " -> "
         << memOpsAfter << ", failures " << promoteFailures
         << format(", %.1fs (canonicalize first: %.1fs)", promoteTime,
                   canonTime)
         << "\n";
    for (auto &[k, n] : promoteOutcomes)
      os << format("  %7u  ", n) << k << "\n";
    os << "lifted instructions per executable segment:\n";
    for (const auto &seg : image.segments()) {
      if (!seg.executable)
        continue;
      auto lo = covered.lower_bound(seg.addr);
      auto hi = covered.lower_bound(seg.addr + seg.bytes.size());
      os << format("  0x%llx +0x%llx: %u\n", (unsigned long long)seg.addr,
                   (unsigned long long)seg.bytes.size(),
                   unsigned(std::distance(lo, hi)));
    }
    std::vector<std::pair<std::string, const Entry *>> sorted;
    for (auto &[k, e] : byMnemonic)
      sorted.push_back({k, &e});
    llvm::sort(sorted, [](auto &a, auto &b) {
      if (a.second->funcs.size() != b.second->funcs.size())
        return a.second->funcs.size() > b.second->funcs.size();
      return a.first < b.first;
    });
    os << "\n  funcs  insns  mnemonic\n";
    for (auto &[k, e] : sorted) {
      os << format("%7u %6u  ", unsigned(e->funcs.size()), e->insns) << k;
      for (const std::string &ex : e->examples)
        os << "   [" << ex << "]";
      os << "\n";
    }
    if (!otherErrors.empty()) {
      os << "\n  funcs  other failures\n";
      for (auto &[k, n] : otherErrors) {
        os << format("%7u  ", n) << k << "\n";
        for (const std::string &e : otherExamples.at(k))
          os << "         " << e << "\n";
      }
    }
  }
};
} // namespace

int main(int argc, char **argv) {
  InitLLVM init(argc, argv);
  mlir::registerPassManagerCLOptions();
  kraftwerk::installCopyrightVersion();
  cl::ParseCommandLineOptions(
      argc, argv, kraftwerk::withCopyright("Kraftwerk lifter\n").c_str());
  auto arch = kraftwerk::common::parseArch(archName);
  if (!arch) {
    errs() << "unknown --arch '" << archName << "'\n";
    return 1;
  }
  if (listMCOpcodes) {
    kraftwerk::a64::Decoder &dec = kraftwerk::a64::Decoder::get();
    for (unsigned o = 0; o < dec.numOpcodes(); ++o)
      outs() << dec.opcodeName(o) << "\n";
    return 0;
  }
  if (listSemantics && *arch == kraftwerk::common::Arch::AArch64) {
    for (const char *const *m = kraftwerk::a64::kSupportedOpcodes; *m; ++m)
      outs() << *m << "\n";
    for (const std::string &m : kraftwerk::a64::unknownSemanticOpcodes())
      errs() << "unknown MC opcode in the semantics: " << m << "\n";
    return 0;
  }
  if (listSemantics) {
    llvm::StringSet<> own;
    for (const char *const *m = kraftwerk::x86::kSupportedMnemonics; *m; ++m) {
      outs() << *m << "\n";
      own.insert(*m);
    }
    // VEX forms through liftInstruction's legacy fallback (some 256-bit
    // forms of these are refused; see wideMode in SemBuilder.cpp).
    for (unsigned i = 1; i <= ZYDIS_MNEMONIC_MAX_VALUE; ++i) {
      StringRef name = ZydisMnemonicGetString(ZydisMnemonic(i));
      StringRef legacy = name;
      if (legacy.consume_front("v") && !own.contains(name) &&
          own.contains(legacy))
        outs() << name << " (legacy " << legacy << ")\n";
    }
    return 0;
  }

  std::optional<kraftwerk::BinaryImage> image;
  if (!hexCode.empty()) {
    std::vector<uint8_t> bytes;
    std::string digits;
    for (char c : hexCode)
      if (isHexDigit(c))
        digits += c;
    if (digits.size() % 2) {
      errs() << "--hex needs an even number of hex digits\n";
      return 1;
    }
    for (size_t i = 0; i < digits.size(); i += 2)
      bytes.push_back(hexFromNibbles(digits[i], digits[i + 1]));
    image = kraftwerk::BinaryImage::fromBytes(
        hexBase, std::move(bytes),
        *arch == kraftwerk::common::Arch::AArch64
            ? kraftwerk::BinaryImage::Arch::AArch64
            : kraftwerk::BinaryImage::Arch::X86_64);
    if (funcs.empty())
      funcs.push_back("0x" + utohexstr(hexBase, true));
  } else {
    if (inputFile.empty() || (funcs.empty() && !survey && !listFunctions)) {
      errs() << "need BINARY --func=... or --hex=...\n";
      return 1;
    }
    kraftwerk::BinaryImage::setPreferredSlice(slice);
    auto loaded = kraftwerk::BinaryImage::load(inputFile);
    if (!loaded) {
      errs() << inputFile << ": " << toString(loaded.takeError()) << "\n";
      return 1;
    }
    image = std::move(*loaded);
    for (const std::string &n : image->loadNotes())
      errs() << inputFile << ": note: " << n << "\n";
    image->setSnapshot(snapshot);
    if (emulateLoader) {
      kraftwerk::EmulateOptions eo;
      eo.stopAt = stopAt;
      if (emulateLimit)
        eo.maxInstructions = emulateLimit;
      if (!emulateArgs.empty())
        eo.commandLine += " " + emulateArgs;
      auto run = kraftwerk::emulateLoader(*image, eo);
      if (!run) {
        errs() << inputFile << ": " << toString(run.takeError()) << "\n";
        return 1;
      }
      if (emulateLog) {
        for (const std::string &call : run->apiLog)
          errs() << "  api: " << call << "\n";
        for (const auto &[slot, name] : run->resolvedSlots)
          errs() << format("  slot 0x%llx: ", (unsigned long long)slot)
                 << name << "\n";
        errs() << format("  rax=0x%llx rsp=0x%llx\n",
                         (unsigned long long)run->registers.gpr[0],
                         (unsigned long long)run->registers.gpr[4]);
      }
      errs() << "loader: " << run->stopReason
             << format(" (stopped at 0x%llx", (unsigned long long)run->stoppedAt)
             << ", " << run->apiLog.size() << " API calls, "
             << run->resolvedSlots.size() << " resolved slots)\n";
      if (!run->handedOver && !emulateAnyway) {
        errs() << "the loader did not hand over; not using its state "
                  "(--emulate-anyway to use it)\n";
        return 1;
      }
      kraftwerk::applyLoaderRun(*image, *run);
    }
  }
  bool isA64 = image->arch() == kraftwerk::BinaryImage::Arch::AArch64;
  if (!isA64 && image->arch() != kraftwerk::BinaryImage::Arch::X86_64 &&
      image->arch() != kraftwerk::BinaryImage::Arch::X86_32 &&
      image->arch() != kraftwerk::BinaryImage::Arch::ARM) {
    errs() << inputFile << ": unsupported architecture\n";
    return 1;
  }
  if (isA64 && emulateLoader) {
    errs() << "--emulate-loader is for PE (x86-64) only\n";
    return 1;
  }
  // Conventions must belong to the image's architecture.
  auto parseConv = [&](StringRef s) -> std::optional<kraftwerk::common::Convention> {
    auto c = kraftwerk::common::parseConvention(s);
    if (!c)
      return std::nullopt;
    auto ca = kraftwerk::common::conventionArch(*c);
    auto imageArch =
        isA64 ? kraftwerk::common::Arch::AArch64
        : image->arch() == kraftwerk::BinaryImage::Arch::X86_32
            ? kraftwerk::common::Arch::X86_32
        : image->arch() == kraftwerk::BinaryImage::Arch::ARM
            ? kraftwerk::common::Arch::ARM
            : kraftwerk::common::Arch::X86_64;
    if (ca && *ca != imageArch)
      return std::nullopt;
    return c;
  };

  if (listFunctions) {
    for (uint64_t a : image->functions()) {
      outs() << format("0x%llx", (unsigned long long)a);
      if (auto name = image->symbolAt(a))
        outs() << " " << *name;
      outs() << "\n";
    }
    return 0;
  }

  if (survey) {
    std::vector<uint64_t> addrs;
    for (const std::string &f : funcs) {
      uint64_t a = 0;
      if (StringRef(f).starts_with("0x")
              ? StringRef(f).drop_front(2).getAsInteger(16, a)
              : !image->symbolAddress(f)) {
        errs() << "bad function " << f << "\n";
        return 1;
      }
      addrs.push_back(a ? a : *image->symbolAddress(f));
    }
    if (addrs.empty())
      addrs = image->functions();
    Survey sv;
    sv.run(*image, addrs);
    sv.print(*image, outs());
    return 0;
  }

  mlir::MLIRContext ctx;
  ctx.loadDialect<kraftwerk::mach::MachDialect, mlir::arith::ArithDialect, mlir::math::MathDialect,
                  mlir::cf::ControlFlowDialect, mlir::func::FuncDialect,
                  mlir::LLVM::LLVMDialect>();
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));

  kraftwerk::x86::LiftOptions opts;
  opts.emitStateWrapper = stateWrapper;
  for (const std::string &f : funcs) {
    uint64_t addr = 0;
    std::string name;
    if (StringRef(f).starts_with("0x")) {
      if (StringRef(f).drop_front(2).getAsInteger(16, addr)) {
        errs() << "bad address " << f << "\n";
        return 1;
      }
      name = image->symbolAt(addr).value_or("sub_" + utohexstr(addr, true));
    } else {
      auto a = image->symbolAddress(f);
      if (!a) {
        errs() << "unknown symbol " << f << "\n";
        return 1;
      }
      addr = *a;
      name = f;
    }
    if (resolve) {
      kraftwerk::x86::ResolveStats st;
      kraftwerk::x86::ResolveOptions ro;
      ro.maxIterations = resolveIterations;
#ifdef KRAFTWERK_HAVE_SIMBA
      if (mbaSimplify) {
        ro.proveCondition = kraftwerk::mba::proveConstantCondition;
        ro.proveConstantValue = kraftwerk::mba::proveConstantValue;
        ro.mbaPass = [] { return kraftwerk::mba::createSimplifyMBAPass({}); };
        ro.stack.proveStackOffset = kraftwerk::mba::proveStackOffset;
        ro.proveConditionUnder = kraftwerk::mba::proveConditionUnderCode;
      }
#endif
      std::string conv = !abi.empty() ? abi.getValue() : promoteStack.getValue();
      if (auto c = kraftwerk::common::parseConvention(conv))
        ro.stack.convention = *c;
      if (image->arch() == kraftwerk::BinaryImage::Arch::X86_32 &&
          !image->isPE()) {
        ro.stack.entryAlign = 16; // System V i386: entry esp = 12 mod 16
        ro.stack.entryBias = 12;
      }
      if (failed(kraftwerk::x86::liftFunctionResolved(*module, *image, addr, name,
                                                  opts, ro, &st)))
        return 1;
      if (resolveStats)
        errs() << name << ": " << st.iterations << " iterations, "
               << st.tables << " jump tables, " << st.constantTargets
               << " constant targets, " << st.foldedBranches
               << " constant branches (" << st.provenBranches
               << " proven opaque predicates, " << st.revoked << " revoked), "
               << st.unresolved << " unresolved jumps\n";
    } else if (failed(liftAny(*module, *image, addr, name, opts))) {
      return 1;
    }
    if (devirtualizeOpt) {
      auto fn = module->lookupSymbol<mlir::func::FuncOp>(name);
      kraftwerk::vm::DevirtualizeOptions dvo;
      dvo.resolve.maxIterations = resolveIterations;
      std::string conv = !abi.empty() ? abi.getValue() : promoteStack.getValue();
      if (auto c = kraftwerk::common::parseConvention(conv))
        dvo.resolve.stack.convention = *c;
#ifdef KRAFTWERK_HAVE_SIMBA
      if (mbaSimplify)
        dvo.resolve.proveCondition = kraftwerk::mba::proveConstantCondition;
#endif
      kraftwerk::vm::DevirtualizeStats dvs;
      if (fn && succeeded(kraftwerk::vm::devirtualize(fn, *image, dvo, dvs))) {
        errs() << name << ": devirtualized " << dvs.insns
               << " virtual instructions in " << dvs.interpreters
               << " run(s), " << dvs.callees << " callee(s), "
               << dvs.evaluated << " ops\n";
        if (!dvs.envAssumptions.empty())
          errs() << name << ": assumed environment: "
                 << llvm::join(dvs.envAssumptions, ", ") << "\n";
      } else {
        errs() << name << ": not devirtualized: "
               << (fn ? dvs.failure : std::string("no function")) << "\n";
      }
    }
  }

  mlir::PassManager pm(&ctx);
  if (!abi.empty()) {
    auto conv = parseConv(abi);
    if (!conv || *conv == kraftwerk::x86::Convention::None) {
      errs() << (isA64 ? "--abi needs aapcs64\n"
                 : image->arch() == kraftwerk::BinaryImage::Arch::X86_32
                     ? "--abi needs cdecl\n"
                     : "--abi needs sysv or win64\n");
      return 1;
    }
    kraftwerk::x86::PromoteStackOptions po;
    po.convention = *conv;
    po.stackArgBytes = stackArgBytes;
    if (image->arch() == kraftwerk::BinaryImage::Arch::X86_32 &&
        !image->isPE()) {
      po.entryAlign = 16;
      po.entryBias = 12;
    }
#ifdef KRAFTWERK_HAVE_SIMBA
    if (mbaSimplify)
      po.proveStackOffset = kraftwerk::mba::proveStackOffset;
#endif
    kraftwerk::x86::addAbiPipeline(pm, po);
  } else if (optimize || emit == Emit::LLVM || !promoteStack.empty()) {
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
    pm.addPass(mlir::createCanonicalizerPass());
  }
  if (mbaSimplify) {
#ifdef KRAFTWERK_HAVE_SIMBA
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
    pm.addNestedPass<mlir::func::FuncOp>(kraftwerk::mba::createSimplifyMBAPass());
#else
    errs() << "--mba needs a build with -DKRAFTWERK_SIMBA_DIR\n";
    return 1;
#endif
  }
  if (optimize || emit == Emit::LLVM || !promoteStack.empty() ||
      !abi.empty() || mbaSimplify) {
    pm.addNestedPass<mlir::func::FuncOp>(
        kraftwerk::x86::createFoldImageLoadsPass(*image));
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
    if (resolve || mbaSimplify) {
      kraftwerk::x86::PureCallFoldOptions pco;
      if (!abi.empty())
        if (auto c = parseConv(abi))
          pco.convention = *c;
      pco.onlyThunkDispatchers = !mbaSimplify;
#ifdef KRAFTWERK_HAVE_SIMBA
      if (mbaSimplify) {
        pco.mbaPass = [] { return kraftwerk::mba::createSimplifyMBAPass({}); };
        pco.proveConstantValue = kraftwerk::mba::proveConstantValue;
      }
#endif
      pm.addNestedPass<mlir::func::FuncOp>(
          kraftwerk::x86::createFoldPureCallsPass(*image, pco));
      pm.addPass(mlir::createCanonicalizerPass());
      pm.addPass(mlir::createCSEPass());
      pm.addNestedPass<mlir::func::FuncOp>(
          kraftwerk::x86::createFoldImageLoadsPass(*image));
      if (!abi.empty()) {
        if (auto c = parseConv(abi)) {
          kraftwerk::x86::PromoteStackOptions po;
          po.convention = *c;
          po.stackArgBytes = stackArgBytes;
          pm.addNestedPass<mlir::func::FuncOp>(
              kraftwerk::x86::createPromoteStackPass(po));
        }
      }
    }
    if (!noVectorize)
      pm.addPass(kraftwerk::createMachVectorize());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
  }
  (void)mlir::applyPassManagerCLOptions(pm);
  if (!promoteStack.empty()) {
    auto conv = parseConv(promoteStack);
    if (!conv) {
      errs() << "unknown convention '" << promoteStack << "'\n";
      return 1;
    }
    kraftwerk::x86::PromoteStackOptions po;
    po.convention = *conv;
    po.stackArgBytes = stackArgBytes;
    kraftwerk::x86::addPromoteStackPipeline(pm, po);
  }
  if (emit == Emit::LLVM) {
    pm.addPass(kraftwerk::vm::createStripVMPass());
    pm.addPass(kraftwerk::createConvertMachToLLVM());
  }
  if (failed(pm.run(*module)))
    return 1;

  if (emit == Emit::Mach) {
    module->print(outs());
    outs() << "\n";
    return 0;
  }
  mlir::registerBuiltinDialectTranslation(ctx);
  mlir::registerLLVMDialectTranslation(ctx);
  llvm::LLVMContext llctx;
  auto llmod = mlir::translateModuleToLLVMIR(*module, llctx, "kraftwerk");
  if (!llmod)
    return 1;
  llmod->print(outs(), nullptr);
  return 0;
}
