//===- LiftPipeline.cpp - Lift a function into all output views -----------===//

#include "kraftwerk/Service/LiftPipeline.h"
#include "kraftwerk/VM/Devirtualize.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Service/Prototypes.h"
#include "kraftwerk/Service/JNI.h"
#include "kraftwerk/Service/PseudoC.h"
#include "kraftwerk/Service/LLVMMBA.h"

#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Dialect/Mach/MachDialect.h"
#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/Target/X86/Lifter.h"
#include "kraftwerk/Target/AArch64/Lifter.h"
#include "kraftwerk/Target/Common/Convention.h"
#include "kraftwerk/Target/X86/MachineState.h"
#include "kraftwerk/Target/X86/Passes.h"
#include "kraftwerk/Target/X86/Resolve.h"
#ifdef KRAFTWERK_HAVE_SIMBA
#include "kraftwerk/MBA/MBA.h"
#endif

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/Transforms/Passes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/AssemblyAnnotationWriter.h"
#include "llvm/IR/DIBuilder.h"
#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/FormattedStream.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/Utils/Cloning.h"

#include <chrono>
#include <functional>
#include <mutex>
#include <set>

using namespace kraftwerk;
using namespace kraftwerk::service;
using namespace mlir;
using kraftwerk::common::ConventionInfo;
using kraftwerk::common::conventionInfo;

namespace {

constexpr const char *kTriple = "x86_64-unknown-linux-gnu";
constexpr const char *kCpu = "x86-64-v3";

std::optional<uint64_t> addrOfLoc(Location loc) {
  if (auto nl = dyn_cast<NameLoc>(loc)) {
    llvm::StringRef n = nl.getName().getValue();
    uint64_t a;
    if (n.consume_front("0x") && !n.getAsInteger(16, a))
      return a;
    return addrOfLoc(nl.getChildLoc());
  }
  if (auto fl = dyn_cast<FusedLoc>(loc)) {
    for (Location l : fl.getLocations())
      if (auto a = addrOfLoc(l))
        return a;
  }
  return std::nullopt;
}

/// Parses the first "0x..." inside a printed location, e.g.
/// loc("0x401000") or loc(fused["0x401000", "0x401004"]).
std::optional<uint64_t> addrInLocText(llvm::StringRef s) {
  size_t q = s.find("\"0x");
  if (q == llvm::StringRef::npos)
    return std::nullopt;
  llvm::StringRef h = s.drop_front(q + 3);
  h = h.take_while(llvm::isHexDigit);
  uint64_t a;
  if (h.getAsInteger(16, a))
    return std::nullopt;
  return a;
}

/// Removes every ` loc(...)` from a line printed with debug info; returns
/// the address in the last one (the op's own location).
std::string stripLocs(
    llvm::StringRef line, uint64_t &addr,
    const std::function<std::optional<uint64_t>(llvm::StringRef)> &resolve) {
  std::string out;
  addr = 0;
  size_t i = 0;
  while (i < line.size()) {
    size_t p = line.find("loc(", i);
    if (p == llvm::StringRef::npos) {
      out += line.substr(i).str();
      break;
    }
    // Only a location if preceded by a space or '(' (block args).
    if (p > 0 && line[p - 1] != ' ' && line[p - 1] != '(') {
      out += line.substr(i, p + 4 - i).str();
      i = p + 4;
      continue;
    }
    size_t j = p + 4;
    int depth = 1;
    bool inStr = false;
    for (; j < line.size() && depth; ++j) {
      char c = line[j];
      if (inStr) {
        if (c == '\\')
          ++j;
        else if (c == '"')
          inStr = false;
      } else if (c == '"') {
        inStr = true;
      } else if (c == '(' || c == '[') {
        ++depth;
      } else if (c == ')' || c == ']') {
        --depth;
      }
    }
    size_t start = p;
    if (start > i && line[start - 1] == ' ')
      --start;
    out += line.substr(i, start - i).str();
    if (auto a = resolve(line.substr(p, j - p)))
      addr = *a;
    i = j;
  }
  return out;
}

TextView printMach(ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream os(text);
  OpPrintingFlags flags;
  flags.enableDebugInfo(/*enable=*/true, /*prettyForm=*/false);
  module->print(os, flags);
  llvm::SmallVector<llvm::StringRef> lines;
  llvm::StringRef(text).split(lines, '\n');
  // Location aliases (#loc12 = loc("0x401000"), #loc5 = loc(fused[#loc3,
  // #loc4])) are printed after the module.
  llvm::StringMap<std::string> aliases;
  for (llvm::StringRef l : lines)
    if (l.starts_with("#loc")) {
      auto [name, def] = l.split(" = ");
      aliases[name.trim()] = def.str();
    }
  std::function<std::optional<uint64_t>(llvm::StringRef, int)> resolve =
      [&](llvm::StringRef t, int depth) -> std::optional<uint64_t> {
    if (auto a = addrInLocText(t))
      return a;
    if (depth > 16)
      return std::nullopt;
    size_t p = t.find("#loc");
    while (p != llvm::StringRef::npos) {
      size_t e = p + 4;
      while (e < t.size() && (std::isalnum((unsigned char)t[e]) || t[e] == '_'))
        ++e;
      auto it = aliases.find(t.slice(p, e));
      if (it != aliases.end())
        if (auto a = resolve(it->second, depth + 1))
          return a;
      p = t.find("#loc", e);
    }
    return std::nullopt;
  };
  auto resolveTop = [&](llvm::StringRef t) { return resolve(t, 0); };
  TextView view;
  for (llvm::StringRef l : lines) {
    if (l.starts_with("#loc"))
      continue;
    uint64_t a = 0;
    std::string s = stripLocs(l, a, resolveTop);
    // Region-closing lines carry the location of their op; not useful.
    if (llvm::StringRef(s).trim().starts_with("}"))
      a = 0;
    view.text += s;
    view.text += '\n';
    view.lineAddrs.push_back(a);
  }
  while (!view.lineAddrs.empty() && llvm::StringRef(view.text).ends_with("\n\n")) {
    view.text.pop_back();
    view.lineAddrs.pop_back();
  }
  return view;
}

std::string shapeOf(Value v, int depth) {
  if (!v)
    return "?";
  Operation *def = v.getDefiningOp();
  if (!def)
    return "block-arg";
  if (matchPattern(v, m_Constant()))
    return "const";
  std::string s = def->getName().getStringRef().str();
  if (depth <= 0 || def->getNumOperands() == 0)
    return s;
  s += "(";
  for (unsigned i = 0; i < def->getNumOperands() && i < 3; ++i) {
    if (i)
      s += ", ";
    s += shapeOf(def->getOperand(i), depth - 1);
  }
  if (def->getNumOperands() > 3)
    s += ", ...";
  return s + ")";
}

//===--- LLVM side -----------------------------------------------------------===//

std::unique_ptr<llvm::TargetMachine> makeTargetMachine() {
  llvm::Triple triple(kTriple);
  std::string err;
  const llvm::Target *target = llvm::TargetRegistry::lookupTarget(triple, err);
  if (!target)
    return nullptr;
  llvm::TargetOptions to;
  to.MCOptions.OutputAsmVariant = 1; // Intel syntax
  std::unique_ptr<llvm::TargetMachine> tm(target->createTargetMachine(
      triple, kCpu, "", to, llvm::Reloc::PIC_, std::nullopt,
      llvm::CodeGenOptLevel::Default));
  return tm;
}

/// `readable`: no loop/SLP vectorization, interleaving or unrolling. The
/// lift views show the program's own loops; vectors and unrolled copies the
/// binary does not have would only mislead (Kraftwerk's mach vectorizer,
/// which recognizes SIMD the binary does use, is separate).
void optimizeModule(llvm::Module &m, llvm::TargetMachine &tm, unsigned level,
                    bool readable = true) {
  if (level == 0)
    return;
  llvm::LoopAnalysisManager lam;
  llvm::FunctionAnalysisManager fam;
  llvm::CGSCCAnalysisManager cgam;
  llvm::ModuleAnalysisManager mam;
  llvm::PipelineTuningOptions pto;
  if (readable) {
    pto.LoopVectorization = false;
    pto.SLPVectorization = false;
    pto.LoopInterleaving = false;
    pto.LoopUnrolling = false;
  }
  llvm::PassBuilder pb(&tm, pto);
  pb.registerModuleAnalyses(mam);
  pb.registerCGSCCAnalyses(cgam);
  pb.registerFunctionAnalyses(fam);
  pb.registerLoopAnalyses(lam);
  pb.crossRegisterProxies(lam, fam, cgam, mam);
  llvm::OptimizationLevel ol = level == 1   ? llvm::OptimizationLevel::O1
                               : level == 2 ? llvm::OptimizationLevel::O2
                                            : llvm::OptimizationLevel::O3;
  llvm::ModulePassManager mpm = pb.buildPerModuleDefaultPipeline(ol);
  mpm.run(m, mam);
}

/// Appends \x01ADDR to instructions with a debug line, so the printed text
/// can be split into lines and addresses afterwards.
class LineMarker : public llvm::AssemblyAnnotationWriter {
public:
  LineMarker(const llvm::DenseMap<const llvm::Instruction *, uint64_t> &m)
      : map(m) {}
  void printInfoComment(const llvm::Value &v,
                        llvm::formatted_raw_ostream &os) override {
    auto *i = llvm::dyn_cast<llvm::Instruction>(&v);
    if (!i)
      return;
    auto it = map.find(i);
    if (it != map.end())
      os << '\x01' << llvm::utohexstr(it->second);
  }

private:
  const llvm::DenseMap<const llvm::Instruction *, uint64_t> &map;
};

/// Prints `m` without debug info; lines carry the address the debug line
/// encoded (line = addr - base + 1). Strips the debug info from `m`.
TextView printLLVM(llvm::Module &m, uint64_t base) {
  llvm::DenseMap<const llvm::Instruction *, uint64_t> map;
  for (llvm::Function &f : m)
    for (llvm::Instruction &i : llvm::instructions(f))
      if (const llvm::DebugLoc &dl = i.getDebugLoc())
        if (dl.getLine())
          map[&i] = base + dl.getLine() - 1;
  llvm::StripDebugInfo(m);
  // Debug metadata nodes and flags left behind make noise.
  if (auto *flags = m.getModuleFlagsMetadata())
    flags->eraseFromParent();
  std::string text;
  llvm::raw_string_ostream os(text);
  LineMarker marker(map);
  m.print(os, &marker);
  TextView view;
  view.text = std::string("; ") + kraftwerk::kCopyright + "\n";
  view.lineAddrs.push_back(0);
  llvm::SmallVector<llvm::StringRef> lines;
  llvm::StringRef(text).split(lines, '\n');
  for (llvm::StringRef l : lines) {
    uint64_t a = 0;
    size_t p = l.find('\x01');
    std::string s;
    if (p != llvm::StringRef::npos) {
      l.substr(p + 1).getAsInteger(16, a);
      s = l.substr(0, p).rtrim().str();
    } else {
      s = l.str();
    }
    view.text += s;
    view.text += '\n';
    view.lineAddrs.push_back(a);
  }
  return view;
}

/// Assembly with .loc lines turned into addresses; debug sections, CFI and
/// temporary labels removed.
TextView assemble(llvm::Module &m, llvm::TargetMachine &tm, uint64_t base,
                  std::string &error) {
  llvm::SmallString<0> buf;
  llvm::raw_svector_ostream os(buf);
  llvm::legacy::PassManager pm;
  if (tm.addPassesToEmitFile(pm, os, nullptr,
                             llvm::CodeGenFileType::AssemblyFile)) {
    error = "the target cannot emit assembly";
    return {};
  }
  pm.run(m);
  TextView view;
  llvm::SmallVector<llvm::StringRef> lines;
  llvm::StringRef(buf).split(lines, '\n');
  uint64_t cur = 0;
  bool inDebug = false;
  for (llvm::StringRef l : lines) {
    llvm::StringRef t = l.trim();
    if (t.starts_with(".section")) {
      inDebug = t.contains(".debug_");
      if (inDebug || t.contains(".note.GNU-stack"))
        continue;
    }
    if (inDebug)
      continue;
    if (t.starts_with(".loc")) {
      llvm::SmallVector<llvm::StringRef> f;
      t.split(f, ' ', -1, false);
      // .loc FILE LINE COL ...  (tabs or spaces)
      llvm::SmallVector<llvm::StringRef> parts;
      for (llvm::StringRef x : f) {
        llvm::SmallVector<llvm::StringRef> sub;
        x.split(sub, '\t', -1, false);
        parts.append(sub.begin(), sub.end());
      }
      uint64_t line = 0;
      if (parts.size() >= 3 && !parts[2].getAsInteger(10, line) && line)
        cur = base + line - 1;
      else
        cur = 0;
      continue;
    }
    if (t.starts_with(".file") || t.starts_with(".cfi_") ||
        t.starts_with("#DEBUG_VALUE") || t.starts_with(".ident") ||
        t.starts_with(".addrsig") ||
        (t.starts_with(".Ltmp") && t.ends_with(":")) ||
        (t.starts_with(".Lfunc_begin") && t.ends_with(":")))
      continue;
    bool isInsn = !t.empty() && !t.starts_with(".") && !t.ends_with(":") &&
                  !t.starts_with("#");
    view.text += l.str();
    view.text += '\n';
    view.lineAddrs.push_back(isInsn ? cur : 0);
  }
  return view;
}

void prepareModule(llvm::Module &m, llvm::TargetMachine &tm) {
  m.setTargetTriple(llvm::Triple(kTriple));
  m.setDataLayout(tm.createDataLayout());
}

/// NameLoc("0xADDR") -> FileLineColLoc("lifted", ADDR - base + 1, 0), so
/// the LLVM translation turns addresses into debug lines.
void addressesToLines(ModuleOp module, uint64_t base) {
  MLIRContext *ctx = module.getContext();
  auto file = StringAttr::get(ctx, "lifted");
  module.walk([&](Operation *op) {
    if (auto a = addrOfLoc(op->getLoc()); a && *a >= base &&
                                          *a - base < 0xFFFFFFF0ull)
      op->setLoc(FileLineColLoc::get(file, unsigned(*a - base + 1), 0));
    else if (!isa<ModuleOp>(op))
      op->setLoc(FileLineColLoc::get(file, 0, 0));
  });
  module->setLoc(FileLineColLoc::get(file, 0, 0));
}

//===--- C signature -----------------------------------------------------===//

struct CSignature {
  std::vector<unsigned> params; // state indices, in parameter order
  /// Parallel to params: the register holding the high word of a 64-bit
  /// parameter passed in a pair (ARM r2:r3), else ~0u.
  std::vector<unsigned> paramHi;
  bool returnsRax = false;
  /// 32-bit targets: a 64-bit result in r0:r1 (eax:edx).
  bool returnsPair = false;
  unsigned returnsFP = 0; // float/double in xmm0 (when not rax)
  /// Inputs the wrapper provides itself instead of taking them as
  /// parameters: a stack of its own (rsp), the segment bases from external
  /// globals (per-thread values in C terms).
  /// fsGlobal/gsGlobal: the architecture's special state values (x86 fs
  /// and gs bases, AArch64 tpidr_el0 as fsGlobal).
  bool ownStack = false, fsGlobal = false, gsGlobal = false;
  const common::ArchInfo *arch = nullptr;
  /// For callers (CallSummary).
  unsigned intCount = 0, fpCount = 0, stackArgs = 0;
  /// i386: the stack arguments are C parameters (after params), stored by
  /// the wrapper into a stack of its own (ownStack) at their slots.
  unsigned stackParams = 0;
  /// With a prototype: the stack parameters' names and types in order (a
  /// double or 64-bit integer takes two slots); else one untyped
  /// parameter per slot.
  std::vector<std::pair<std::string, CType>> stackParamTypes;
  bool complete = true;
  std::string reason;
  /// The function's own prototype, if it has one (mangling, headers).
  std::string prototype;
  /// With a prototype: name and C type per parameter (parallel to params;
  /// an empty spelling means untyped, as a register).
  std::vector<std::pair<std::string, CType>> paramTypes;
  /// With a prototype: the declared return type (rax returns).
  CType retType;
  /// Callees seen: target address (or import slot) -> how it was treated.
  std::map<uint64_t, std::string> callees;
};

std::string stateValueName(unsigned i,
                           common::Arch arch = common::Arch::X86_64) {
  return common::archInfo(arch).valueName(i);
}

/// The convention's descriptor; None counts as SysV (what the helpers
/// below assumed for code without a convention).
ConventionInfo convInfo(x86::Convention conv) {
  return common::conventionInfo(conv == x86::Convention::None
                                    ? x86::Convention::SysV
                                    : conv);
}

void argRegs(x86::Convention conv, std::vector<unsigned> &intArgs,
             std::vector<unsigned> &fpArgs) {
  ConventionInfo ci = convInfo(conv);
  intArgs.assign(ci.intArgs.begin(), ci.intArgs.end());
  fpArgs.assign(ci.fpArgs.begin(), ci.fpArgs.end());
}

/// The special state values a C wrapper reads from globals (x86 fs/gs
/// bases, AArch64 tpidr_el0), in fsGlobal/gsGlobal order, and their names.
std::vector<std::pair<unsigned, const char *>>
specialValues(const common::ArchInfo &a) {
  if (a.arch == common::Arch::AArch64)
    return {{68, "__kraftwerk_tpidr_el0"}};
  if (a.arch == common::Arch::ARM)
    return {{61, "__kraftwerk_tpidruro"}};
  return {{38, "__kraftwerk_fsbase"}, {39, "__kraftwerk_gsbase"}};
}

/// i386: the bytes an imported callee pops (stdcall Win32 APIs, from their
/// prototypes; see x86::setImportPopsHook), for a call target that loads
/// an import slot.
std::function<unsigned(Value)> importCallPops(const BinaryImage &image) {
  return [&image](Value target) -> unsigned {
    Value t = target;
    while (true) {
      if (auto e = t.getDefiningOp<arith::ExtUIOp>())
        t = e.getIn();
      else
        break;
    }
    auto ld = t.getDefiningOp<mach::LoadOp>();
    APInt c;
    if (!ld || !matchPattern(ld.getAddr(), m_ConstantInt(&c)))
      return 0;
    auto name = image.importAt(c.getZExtValue());
    return name ? x86::importPops(*name) : 0;
  };
}

/// `base + c` with base == `v0`: c, else nullopt. i386 addresses are the
/// low 32 bits (masked, or truncated and widened) of base + c, at every
/// step.
std::optional<int64_t> offsetFrom(Value addr, Value v0, unsigned depth = 0) {
  if (depth > 16)
    return std::nullopt;
  if (addr == v0)
    return 0;
  if (auto a = addr.getDefiningOp<arith::AndIOp>()) {
    APInt m;
    if (matchPattern(a.getRhs(), m_ConstantInt(&m)) && m == 0xffffffffull)
      return offsetFrom(a.getLhs(), v0, depth + 1);
  }
  if (auto e = addr.getDefiningOp<arith::ExtUIOp>()) {
    if (auto t = e.getIn().getDefiningOp<arith::TruncIOp>();
        t && t.getType().isInteger(32))
      return offsetFrom(t.getIn(), v0, depth + 1);
    if (auto sl = e.getIn().getDefiningOp<mach::SliceOp>();
        sl && sl.getOffset() == 0 && sl.getType().isInteger(32))
      return offsetFrom(sl.getInput(), v0, depth + 1);
  }
  auto add = addr.getDefiningOp<arith::AddIOp>();
  if (!add)
    return std::nullopt;
  Value base = add.getLhs(), off = add.getRhs();
  APInt c;
  if (!matchPattern(off, m_ConstantInt(&c))) {
    std::swap(base, off);
    if (!matchPattern(off, m_ConstantInt(&c)))
      return std::nullopt;
  }
  auto b = offsetFrom(base, v0, depth + 1);
  if (!b)
    return std::nullopt;
  return *b + c.getSExtValue();
}

/// Which inputs the simplified function really reads (beyond passing them
/// through to the same return slot) and whether some return sets rax.
/// Where a prototype's parameters arrive under `conv`: state index of the
/// register (in declaration order), or ~0u for a stack slot. A hidden
/// return pointer (by-value record returns) comes first.
struct ProtoParam {
  unsigned reg;
  std::string name;
  CType type;
};
/// 32-bit targets (ARMv7, i386): whether a C type from the (LP64) header
/// database is 64 bits wide there: double, long long and the explicit
/// 64-bit typedefs. long, size_t and pointers are 32-bit.
bool wideOn32(const CType &t) {
  if (t.pointer)
    return false;
  if (t.cls == CType::FP)
    return t.size == 8;
  if (t.cls != CType::Int || t.size != 8)
    return false;
  llvm::StringRef sp = t.spelling;
  return sp.contains("long long") || sp.contains("int64") ||
         sp.contains("off64") || sp.contains("loff_t") ||
         sp.contains("u64") || sp.contains("s64") || sp == "jlong" ||
         sp == "jdouble";
}
std::vector<ProtoParam> protoParams(const Prototype &p, x86::Convention conv) {
  bool win = conv == x86::Convention::Win64;
  bool a64 = conv == x86::Convention::AAPCS64;
  bool arm32 = common::isArm32(conv);
  std::vector<unsigned> intRegs, fpRegs;
  argRegs(conv, intRegs, fpRegs);
  if (arm32) {
    // AAPCS: integer arguments in r0-r3 (64-bit values in an even/odd
    // pair), then the stack. The VFP variant (not for variadic functions)
    // passes floats and doubles in s0-s15 / d0-d7, back-filling.
    bool vfp = conv == x86::Convention::AAPCSVFP && !p.variadic;
    std::vector<ProtoParam> out;
    unsigned ints = 0;
    unsigned sUsed = 0; // bit i: s_i taken
    // Records over 4 bytes come back through a pointer passed in r0.
    if (p.hiddenReturn || (p.ret.cls == CType::Record && p.ret.size > 4)) {
      out.push_back({intRegs[0], "__return", CType{"void *", CType::Int, 4, true}});
      ints = 1;
    }
    for (auto &[name, t] : p.params) {
      if (vfp && t.cls == CType::FP && !t.pointer &&
          (t.size == 4 || t.size == 8)) {
        unsigned reg = ~0u;
        unsigned need = t.size / 4;
        for (unsigned i = 0; i + need <= 16; i += need) {
          unsigned m = ((1u << need) - 1) << i;
          if (!(sUsed & m)) {
            sUsed |= m;
            reg = fpRegs[i / 2]; // the d register holding s_i
            break;
          }
        }
        if (reg == ~0u)
          sUsed = 0xffff; // no back-filling once on the stack
        out.push_back({reg, name, t});
        continue;
      }
      unsigned words = wideOn32(t) ? 2 : 1;
      if (words == 2 && (ints & 1))
        ++ints;
      unsigned reg = ~0u;
      if (ints + words <= intRegs.size()) {
        reg = intRegs[ints];
        ints += words;
      } else {
        ints = intRegs.size();
      }
      out.push_back({reg, name, t});
    }
    return out;
  }
  std::vector<std::pair<std::string, CType>> list;
  bool hidden = !p.hiddenReturn && p.ret.cls == CType::Record &&
                (win ? !(p.ret.size == 1 || p.ret.size == 2 ||
                         p.ret.size == 4 || p.ret.size == 8)
                     : p.ret.size > 16);
  std::vector<ProtoParam> out;
  // AAPCS64 passes the result address in x8, outside the argument list.
  if (hidden && a64)
    out.push_back({8, "__return", CType{"void *", CType::Int, 8, true}});
  else if (hidden)
    list.push_back({"__return", CType{"void *", CType::Int, 8, true}});
  for (auto &pp : p.params)
    list.push_back(pp);
  unsigned pos = 0, ints = 0, fps = 0;
  for (auto &[name, t] : list) {
    bool fp = t.cls == CType::FP && t.size <= 8;
    unsigned reg = ~0u;
    if (win) {
      if (pos < 4)
        reg = fp ? fpRegs[pos] : intRegs[pos];
      ++pos;
    } else if (fp) {
      if (fps < fpRegs.size())
        reg = fpRegs[fps++];
    } else if (t.cls != CType::Record || t.size <= 8) {
      if (ints < intRegs.size())
        reg = intRegs[ints++];
    }
    out.push_back({reg, name, t});
  }
  return out;
}

/// The prototype of the function at `addr` from its own symbol: a C++
/// mangling, or a C name the platform headers declare.
std::optional<Prototype> ownPrototype(const BinaryImage &image, uint64_t addr,
                                      x86::Convention conv) {
  if (conv == x86::Convention::None)
    return std::nullopt;
  auto sym = image.symbolAt(addr);
  if (!sym || sym->empty())
    return std::nullopt;
  return PrototypeDB::forConvention(conv).function(*sym);
}

/// Virtual calls typed by the union of what some vtable has in their slot
/// (CallSummary.h, setVtableUnion); off in the first analysis pass.
thread_local bool tlVtableUnion = true;

/// `callees` gives the argument counts of called functions.
std::optional<CSignature> computeCSignature(func::FuncOp fn,
                                            x86::Convention conv,
                                            const BinaryImage &image,
                                            const SummaryLookup &callees) {
  using x86::Convention;
  ConventionInfo ci = conventionInfo(conv);
  const common::ArchInfo *arch = common::archOf(fn);
  if (fn.getBody().empty() || !arch || arch != ci.arch || ci.intRets.empty())
    return std::nullopt;
  // The state indices this function needs, from the descriptors.
  const unsigned kNumStateValues = arch->numValues;
  const unsigned kMemIdx = arch->memIdx;
  const unsigned kSp = arch->spIdx;
  const unsigned kRet = ci.intRets[0];   // rax, x0
  // xmm0, v0 (none on i386 yet: float results are in st0).
  const unsigned kFpRet = ci.fpRets.empty() ? ~0u : ci.fpRets[0];
  auto specials = specialValues(*arch);
  auto valueName = [&](unsigned i) { return arch->valueName(i); };
  Block &entry = fn.front();
  CSignature sig;
  sig.arch = arch;
  std::vector<unsigned> intArgs, fpArgs;
  argRegs(conv, intArgs, fpArgs);
  Value entryRsp = entry.getArgument(kSp);
  const auto &starts = image.functions();
  auto isStart = [&](uint64_t a) {
    return std::binary_search(starts.begin(), starts.end(), a);
  };
  auto incomplete = [&](const std::string &why) {
    if (sig.complete) {
      sig.complete = false;
      sig.reason = why;
    }
  };

  // Methods: the mangled class of `this` ("?f@Class@@..." -> "Class") and
  // its vftable ("??_7Class@@6B@"), for virtual calls on `this`.
  std::optional<uint64_t> thisVftable;
  bool thisClass = false;
  if (auto entryAttr = fn->getAttrOfType<IntegerAttr>("kraftwerk.entry"))
    if (auto sym = image.symbolAt(entryAttr.getValue().getZExtValue());
        sym && llvm::StringRef(*sym).starts_with("?") &&
        !llvm::StringRef(*sym).starts_with("??"))
      if (auto own = prototypeFromMangledName(*sym); own && own->hasThis) {
        llvm::StringRef rest = llvm::StringRef(*sym).drop_front(1);
        size_t at = rest.find('@'), end = rest.find("@@");
        if (at != llvm::StringRef::npos && end != llvm::StringRef::npos && at < end) {
          std::string cls = rest.slice(at + 1, end).str();
          thisVftable = image.symbolAddress("??_7" + cls + "@@6B@");
          thisClass = thisVftable.has_value();
        }
      }
  Value entryThis = intArgs.empty() ? Value() : entry.getArgument(intArgs[0]);
  // target = load(load(this) + N): the function in slot N of the vftable.
  auto virtualTarget = [&](Value target) -> std::optional<uint64_t> {
    auto ld = target.getDefiningOp<mach::LoadOp>();
    if (!ld || !thisVftable)
      return std::nullopt;
    Value addr = ld.getAddr();
    int64_t off = 0;
    if (auto add = addr.getDefiningOp<arith::AddIOp>()) {
      IntegerAttr k;
      if (!matchPattern(add.getRhs(), m_Constant(&k)))
        return std::nullopt;
      off = k.getValue().getSExtValue();
      addr = add.getLhs();
    }
    auto vptr = addr.getDefiningOp<mach::LoadOp>();
    if (!vptr || vptr.getAddr() != entryThis || off < 0 || off % 8)
      return std::nullopt;
    llvm::ArrayRef<uint8_t> b = image.bytesAt(*thisVftable + uint64_t(off));
    if (b.size() < 8)
      return std::nullopt;
    uint64_t fnAddr = llvm::support::endian::read64le(b.data());
    if (!fnAddr)
      return std::nullopt;
    return fnAddr;
  };

  // The summary of a call or tail-call target, if known and trustworthy.
  // Records how the target was treated for the diagnostics.
  auto calleeSummary = [&](Value target,
                           StringAttr importAttr) -> std::optional<CallSummary> {
    std::optional<CallSummary> s;
    uint64_t key = 0;
    std::string label;
    IntegerAttr k;
    if (importAttr) {
      label = importAttr.getValue().str();
      s = importSummary(label, conv);
    } else if (matchPattern(target, m_Constant(&k))) {
      key = k.getValue().getZExtValue();
      // An import thunk (PLT entry): the import's prototype.
      if (auto t = image.importThunks().find(key);
          t != image.importThunks().end()) {
        label = t->second;
        s = importSummary(label, conv);
      } else if (callees) {
        s = callees(key);
      }
    } else if (auto ld = target.getDefiningOp<mach::LoadOp>();
               ld && matchPattern(ld.getAddr(), m_Constant(&k))) {
      key = k.getValue().getZExtValue();
      if (auto imp = image.importAt(key)) {
        label = *imp;
        s = importSummary(*imp, conv);
      }
    }
    // A virtual call on `this` in a method of class C: `call [[this] + N]`
    // goes to slot N/8 of C's vftable or of an override, which has the
    // same prototype. Only a slot function with a prototype of its own is
    // used (not pure-virtual stubs).
    if (!s && !importAttr && thisClass)
      if (auto slotFn = virtualTarget(target)) {
        if (auto p = ownPrototype(image, *slotFn, conv)) {
          s = summaryFromPrototype(*p, conv);
          s->source = "virtual: " + p->text();
          key = *slotFn;
          label = "vcall";
        }
      }
    // Another virtual call (load(load(obj) + N)): the target is in slot
    // N/ptr of some vtable of the image. With every function found in that
    // slot summarized, the call reads what any of them reads and returns
    // what any of them returns. (A vtable of another module would escape
    // this; the image's own classes are what its code mostly calls.)
    if (!s && !importAttr && !key && label.empty() && tlVtableUnion) {
      const unsigned pb = arch->pointerBytes;
      Value t = target;
      if (auto a = t.getDefiningOp<arith::AndIOp>()) // ARM interworking
        t = a.getLhs();
      while (auto e = t.getDefiningOp<arith::ExtUIOp>())
        t = e.getIn();
      std::optional<uint64_t> slot;
      if (auto ld = t.getDefiningOp<mach::LoadOp>()) {
        Value a = ld.getAddr();
        while (auto e = a.getDefiningOp<arith::ExtUIOp>())
          a = e.getIn();
        int64_t off = 0;
        if (auto add = a.getDefiningOp<arith::AddIOp>()) {
          IntegerAttr k2;
          if (matchPattern(add.getRhs(), m_Constant(&k2))) {
            off = k2.getValue().getSExtValue();
            a = add.getLhs();
          }
        }
        if (a.getDefiningOp<mach::LoadOp>() && off >= 0 && off % pb == 0)
          slot = uint64_t(off) / pb;
      }
      const auto &slots = image.vtableSlots();
      if (slot && *slot < slots.size() && !slots[*slot].empty() &&
          slots[*slot].size() <= 2048) {
        CallSummary u;
        u.complete = true;
        bool ok = true, anyRax = false, anyPair = false, fpMixed = false;
        unsigned fp = 0;
        for (uint64_t f : slots[*slot]) {
          std::optional<CallSummary> fs;
          if (auto th = image.importThunks().find(f);
              th != image.importThunks().end())
            fs = importSummary(th->second, conv);
          else if (callees)
            fs = callees(f);
          if (!fs || !fs->complete) {
            ok = false;
            if (getenv("KRAFTWERK_SIG_DEBUG"))
              llvm::errs() << "vslot-fail " << *slot << " " << llvm::utohexstr(f)
                           << " " << (fs ? fs->source : "no summary") << "\n";
            break;
          }
          u.intArgs = std::max(u.intArgs, fs->intArgs);
          u.fpArgs = std::max(u.fpArgs, fs->fpArgs);
          u.stackArgs = std::max(u.stackArgs, fs->stackArgs);
          anyRax |= fs->returnsRax;
          anyPair |= fs->returnsPair;
          if (!fs->returnsRax && fs->returnsFP) {
            if (fp && fp != fs->returnsFP)
              fpMixed = true;
            fp = fs->returnsFP;
          }
        }
        if (ok) {
          u.returnsRax = anyRax || fpMixed;
          u.returnsPair = anyPair;
          u.returnsFP = u.returnsRax ? 0 : fp;
          u.source = llvm::formatv("vtable slot {0}: {1} functions", *slot,
                                   slots[*slot].size())
                         .str();
          label = "vcall slot " + std::to_string(*slot);
          s = u;
        }
      }
    }
    static const bool debug = getenv("KRAFTWERK_SIG_DEBUG") != nullptr;
    if (debug && (!s || !s->complete)) {
      auto shape = [&]() -> std::string {
        auto ld = target.getDefiningOp<mach::LoadOp>();
        if (!ld)
          return "register";
        Value a = ld.getAddr();
        int64_t off = 0;
        if (auto add = a.getDefiningOp<arith::AddIOp>()) {
          IntegerAttr k2;
          if (matchPattern(add.getRhs(), m_Constant(&k2)))
            off = k2.getValue().getSExtValue(), a = add.getLhs();
        }
        if (a.getDefiningOp<mach::LoadOp>())
          return "vcall+" + std::to_string(off);
        if (isa<BlockArgument>(a))
          return "argfield+" + std::to_string(off);
        return "load-other";
      };
      std::string why = !label.empty()  ? "import " + label
                        : !key          ? "indirect " + shape()
                        : !s            ? "no summary for " + llvm::utohexstr(key)
                                        : "incomplete callee: " + s->source;
      llvm::errs() << "sig-unknown " << fn.getSymName() << " " << why << "\n";
    }
    if (s && !s->complete)
      s.reset();
    if (key || !label.empty()) {
      std::string how = s ? s->prototype(conv) + " (" + s->source + ")"
                          : std::string("unknown: all argument registers");
      sig.callees[key] = (label.empty() ? "" : label + ": ") + how;
    }
    return s;
  };

  // Tail calls (jump_indirect to a known function or an import) return
  // what the callee returns.
  auto tailTarget = [&](mach::JumpIndirectOp j, std::optional<CallSummary> &s) {
    Block *pred = j->getBlock()->getSinglePredecessor();
    if (pred && isa<cf::SwitchOp>(pred->getTerminator()))
      return std::string("switch-default");
    if (auto imp = j->getAttrOfType<StringAttr>("kraftwerk.import")) {
      s = calleeSummary(j.getTarget(), imp);
      return std::string("tail");
    }
    IntegerAttr k;
    if (matchPattern(j.getTarget(), m_Constant(&k))) {
      uint64_t t = k.getValue().getZExtValue();
      if (isStart(t)) {
        s = calleeSummary(j.getTarget(), nullptr);
        return std::string("tail");
      }
      return llvm::formatv("stub at {0:x}", t).str();
    }
    return std::string("unresolved jump");
  };

  // 1. Does some path return rax?
  fn.walk([&](Operation *op) {
    if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      if (ret.getNumOperands() != kNumStateValues)
        return;
      Value rax = ret.getOperand(kRet);
      if (rax == entry.getArgument(kRet) ||
          rax.getDefiningOp<mach::UndefOp>())
        return;
      // rax after a call to a function known to return nothing in rax
      // (void, or float/double in xmm0) is leftover, not a result.
      if (auto call = rax.getDefiningOp<mach::CallOp>();
          call && cast<OpResult>(rax).getResultNumber() == kRet &&
          call.getArgs().size() == kNumStateValues)
        if (auto cs = calleeSummary(call.getTarget(), nullptr);
            cs && !cs->returnsRax)
          return;
      sig.returnsRax = true;
    } else if (auto j = dyn_cast<mach::JumpIndirectOp>(op)) {
      std::optional<CallSummary> s;
      std::string kind = tailTarget(j, s);
      if (kind == "switch-default")
        return;
      if (kind == "tail") {
        // Unknown tail callee: assume it returns something.
        if (!s || s->returnsRax)
          sig.returnsRax = true;
        if (!s)
          incomplete("tail call to an unknown function");
      } else {
        sig.returnsRax = true;
        incomplete(kind);
      }
    }
  });

  // 1-64. 32-bit targets: is the result 64 bits in r0:r1 (eax:edx)? On
  // every return r1 is the high half of the value whose low half is r0, or
  // both are the result of a callee that returns 64 bits.
  if (sig.returnsRax && arch->pointerBytes == 4 && ci.intRets.size() > 1) {
    const unsigned kHi = ci.intRets[1];
    auto peelExt = [](Value v) {
      while (auto e = v.getDefiningOp<arith::ExtUIOp>())
        v = e.getIn();
      return v;
    };
    // The 64-bit value v is the low half of (trunc / slice 0 / & 2^32-1).
    auto lowOf = [&](Value v) -> Value {
      v = peelExt(v);
      if (auto t = v.getDefiningOp<arith::TruncIOp>())
        return t.getIn().getType().getIntOrFloatBitWidth() == 64 ? t.getIn() : Value();
      if (auto sl = v.getDefiningOp<mach::SliceOp>())
        return sl.getOffset() == 0 &&
                       sl.getInput().getType().getIntOrFloatBitWidth() == 64
                   ? sl.getInput()
                   : Value();
      if (auto a = v.getDefiningOp<arith::AndIOp>()) {
        APInt k;
        if (matchPattern(a.getRhs(), m_ConstantInt(&k)) && k == 0xffffffffull)
          return a.getLhs();
      }
      return Value();
    };
    auto highOf = [&](Value v) -> Value {
      v = peelExt(v);
      if (auto t = v.getDefiningOp<arith::TruncIOp>())
        v = t.getIn();
      else if (auto sl = v.getDefiningOp<mach::SliceOp>())
        return sl.getOffset() == 32 &&
                       sl.getInput().getType().getIntOrFloatBitWidth() == 64
                   ? sl.getInput()
                   : Value();
      if (auto sh = v.getDefiningOp<arith::ShRUIOp>()) {
        APInt k;
        if (matchPattern(sh.getRhs(), m_ConstantInt(&k)) && k == 32)
          return sh.getLhs();
      }
      return Value();
    };
    bool all = true, any = false;
    fn.walk([&](func::ReturnOp ret) {
      if (ret.getNumOperands() != kNumStateValues)
        return;
      any = true;
      Value lo = ret.getOperand(kRet), hi = ret.getOperand(kHi);
      if (auto call = lo.getDefiningOp<mach::CallOp>();
          call && hi.getDefiningOp<mach::CallOp>() == call &&
          cast<OpResult>(lo).getResultNumber() == kRet &&
          cast<OpResult>(hi).getResultNumber() == kHi) {
        auto cs = calleeSummary(call.getTarget(), nullptr);
        if (!cs || !cs->returnsPair)
          all = false;
        return;
      }
      Value x = lowOf(lo), y = highOf(hi);
      if (x && x == y)
        return;
      // Multi-word arithmetic: r1 is computed from the carry (or borrow) of
      // the operation that produces r0, or from the high half of the value
      // whose low half is r0 (umull, adds/adc, subs/sbc).
      Operation *loDef = peelExt(lo).getDefiningOp();
      bool found = false;
      llvm::SmallVector<std::pair<Value, unsigned>> work{{hi, 0}};
      llvm::DenseSet<Value> seenV;
      while (!work.empty() && !found) {
        auto [v, depth] = work.pop_back_val();
        if (depth > 10 || !seenV.insert(v).second || seenV.size() > 96)
          continue;
        if (x && highOf(v) == x) {
          found = true;
          break;
        }
        Operation *d = v.getDefiningOp();
        if (!d)
          continue;
        if (auto fl = dyn_cast<mach::FlagOpOp>(d);
            fl && loDef && loDef->getNumOperands() == fl->getNumOperands() &&
            llvm::equal(loDef->getOperands(), fl->getOperands())) {
          found = true;
          break;
        }
        for (Value o : d->getOperands())
          work.push_back({o, depth + 1});
      }
      if (!found)
        all = false;
    });
    sig.returnsPair = any && all;
  }

  // 1a. i386: a function that returns no float leaves the x87 stack as it
  // found it (the logical stack rotates back, X87.cpp), so st0 at a return
  // that differs from st0 at entry is a float result, whatever eax holds.
  // (Only a value computed by floating-point code counts: st0 after a call
  // is the callee's leftover unless the callee returns a float.)
  bool i386FloatResult = false;
  if (arch->arch == common::Arch::X86_32 && kFpRet != ~0u)
    fn.walk([&](func::ReturnOp ret) {
      if (ret.getNumOperands() == kNumStateValues &&
          ret.getOperand(kFpRet) != entry.getArgument(kFpRet))
        i386FloatResult = true;
    });

  // 1b. No path returns rax: does every path return a float or double in
  // xmm0 (computed by floating-point code, or the result of a callee that
  // returns one)?
  auto fpWidth = [&](Value v) -> unsigned {
    llvm::SmallVector<std::pair<Value, unsigned>> work{{v, 0}};
    llvm::DenseSet<Value> seenV;
    unsigned bits = 0;
    while (!work.empty()) {
      auto [x, depth] = work.pop_back_val();
      if (depth > 12 || !seenV.insert(x).second)
        continue;
      if (auto ft = dyn_cast<FloatType>(x.getType()))
        return ft.getWidth() <= 64 ? ft.getWidth()
               : ft.getWidth() == 80 && arch->arch == common::Arch::X86_32
                   ? 80 // x87 st0
                   : 0;
      if (auto arg = dyn_cast<BlockArgument>(x)) {
        if (arg.getOwner() == &entry)
          return 0;
        for (auto it = arg.getOwner()->pred_begin();
             it != arg.getOwner()->pred_end(); ++it)
          if (auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator()))
            if (Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                               [arg.getArgNumber()])
              work.push_back({in, depth + 1});
        continue;
      }
      Operation *d = x.getDefiningOp();
      if (!d)
        return 0;
      if (auto call = dyn_cast<mach::CallOp>(d)) {
        if (cast<OpResult>(x).getResultNumber() == kFpRet &&
            call.getArgs().size() == kNumStateValues)
          if (auto cs = calleeSummary(call.getTarget(), nullptr); cs && cs->returnsFP)
            return cs->returnsFP;
        return 0;
      }
      if (auto ins = dyn_cast<mach::InsertOp>(d)) {
        if (ins.getOffset() == 0)
          work.push_back({ins.getValue(), depth + 1});
        continue;
      }
      if (isa<arith::BitcastOp, arith::ExtUIOp, arith::TruncIOp, mach::SliceOp,
              mach::BitcastOp>(d)) {
        work.push_back({d->getOperand(0), depth + 1});
        continue;
      }
      if (isa<arith::SelectOp>(d)) {
        work.push_back({d->getOperand(1), depth + 1});
        work.push_back({d->getOperand(2), depth + 1});
        continue;
      }
    }
    return bits;
  };
  if (i386FloatResult) {
    bool computed = false;
    fn.walk([&](func::ReturnOp ret) {
      if (ret.getNumOperands() == kNumStateValues &&
          ret.getOperand(kFpRet) != entry.getArgument(kFpRet) &&
          fpWidth(ret.getOperand(kFpRet)))
        computed = true;
    });
    if (computed)
      sig.returnsRax = false;
  }
  if (!sig.returnsRax && kFpRet != ~0u) {
    bool all = true, any = false;
    unsigned bits = 0;
    Value entryX = entry.getArgument(kFpRet);
    fn.walk([&](func::ReturnOp ret) {
      if (ret.getNumOperands() != kNumStateValues) {
        all = false;
        return;
      }
      Value x = ret.getOperand(kFpRet);
      unsigned b = x == entryX ? 0 : fpWidth(x);
      if (!b) {
        all = false;
        return;
      }
      any = true;
      bits = std::max(bits, b);
    });
    if (all && any)
      sig.returnsFP = bits;
  }

  // 2. Inputs the kept outputs depend on: a backward slice from rax (if
  // returned), the returned memory (stores), branch conditions and ops with
  // side effects. Other returned registers are dropped by the wrapper, so
  // what only feeds them (rsp + 8 in the epilogue) is not an input.
  // Stack arguments start above what the call pushed (the x86 return
  // address) and the home space.
  const int64_t pushed = arch->callPushBytes;
  int64_t firstArgSlot = pushed + ci.homeSpace;
  std::set<int64_t> homeLoads; // home-space slots read back (va_start)
  unsigned stackSlots = 0;
  fn.walk([&](mach::LoadOp ld) {
    auto off = offsetFrom(ld.getAddr(), entryRsp);
    if (!off)
      return;
    // Slots up to the last byte read (a double is two i386 slots).
    int64_t size = ld.getType().getIntOrFloatBitWidth() / 8;
    if (*off >= firstArgSlot)
      stackSlots = std::max<unsigned>(
          stackSlots, unsigned((*off + std::max<int64_t>(size, 1) - 1 -
                                firstArgSlot) /
                                   arch->pointerBytes +
                               1));
    else if (*off >= pushed)
      homeLoads.insert(*off & ~7);
  });
  // Win64: spills into the caller's home space ([entry rsp + 8, + 40)) are
  // invisible to the caller unless the function reads them back.
  auto isPrivateSpill = [&](Value addr) {
    if (!ci.homeSpace)
      return false;
    auto off = offsetFrom(addr, entryRsp);
    return off && *off >= pushed && *off < firstArgSlot &&
           !homeLoads.count(*off & ~7);
  };

  // Narrow writes (al, ax) on the way to a returned rax: the upper bits are
  // leftover register contents a C caller of a bool/char/short function
  // never reads, so what they come from is not an input.
  llvm::DenseSet<Operation *> narrowRaxWrites;
  if (sig.returnsRax) {
    llvm::DenseSet<Value> chainSeen;
    llvm::SmallVector<Value> chain;
    fn.walk([&](func::ReturnOp ret) {
      if (ret.getNumOperands() == kNumStateValues)
        chain.push_back(ret.getOperand(kRet));
    });
    while (!chain.empty()) {
      Value v = chain.pop_back_val();
      if (!chainSeen.insert(v).second)
        continue;
      if (auto ins = v.getDefiningOp<mach::InsertOp>()) {
        if (ins.getOffset() == 0 &&
            ins.getValue().getType().getIntOrFloatBitWidth() <= 16)
          narrowRaxWrites.insert(ins);
        continue;
      }
      if (auto arg = dyn_cast<BlockArgument>(v); arg && arg.getOwner() != &entry)
        for (auto it = arg.getOwner()->pred_begin();
             it != arg.getOwner()->pred_end(); ++it)
          if (auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator()))
            if (Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                               [arg.getArgNumber()])
              chain.push_back(in);
    }
  }

  llvm::BitVector used(kNumStateValues);
  llvm::DenseSet<Value> seen;
  llvm::SmallVector<Value> work;
  auto push = [&](Value v) {
    if (v && seen.insert(v).second)
      work.push_back(v);
  };
  // What a call reads: with a summary its arguments, else every argument
  // register (callee-saved registers only pass through; PruneState
  // forwards them). Always rsp, the segment bases and memory.
  // v is the entry value of a callee-saved register, possibly with narrow
  // writes (mach.insert) over it, also through merges.
  auto overCalleeSavedEntry = [&](Value v0) {
    llvm::SmallVector<Value> work{v0};
    llvm::DenseSet<Value> seenV;
    unsigned reg = ~0u;
    while (!work.empty()) {
      Value v = work.pop_back_val();
      if (!seenV.insert(v).second)
        continue;
      if (seenV.size() > 64)
        return false;
      if (auto arg = dyn_cast<BlockArgument>(v)) {
        if (arg.getOwner() == &entry) {
          unsigned n = arg.getArgNumber();
          if (!ci.calleeSaved.test(n) || n == kSp || n == kMemIdx ||
              (reg != ~0u && reg != n))
            return false;
          reg = n;
          continue;
        }
        for (auto it = arg.getOwner()->pred_begin();
             it != arg.getOwner()->pred_end(); ++it) {
          auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator());
          if (!br)
            return false;
          Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                         [arg.getArgNumber()];
          if (!in)
            return false;
          work.push_back(in);
        }
        continue;
      }
      if (auto ins = v.getDefiningOp<mach::InsertOp>()) {
        work.push_back(ins.getDest());
        continue;
      }
      return false;
    }
    return reg != ~0u;
  };
  auto pushCallInputs = [&](Value target, ValueRange state,
                            const std::optional<CallSummary> &s) {
    push(target);
    if (s) {
      for (unsigned j = 0; j < s->intArgs && j < intArgs.size(); ++j)
        push(state[intArgs[j]]);
      for (unsigned j = 0; j < s->fpArgs && j < fpArgs.size(); ++j)
        push(state[fpArgs[j]]);
    } else {
      for (unsigned i = 0; i < kNumStateValues; ++i)
        if (ci.arguments.test(i))
          push(state[i]);
    }
    push(state[kSp]);
    for (auto &sp : specials)
      push(state[sp.first]);
    push(state[kMemIdx]);
  };
  llvm::DenseMap<Operation *, std::optional<CallSummary>> callSummaries;
  auto summaryOfCall = [&](mach::CallOp call) -> std::optional<CallSummary> & {
    auto it = callSummaries.find(call);
    if (it == callSummaries.end())
      it = callSummaries.try_emplace(call, calleeSummary(call.getTarget(), nullptr))
               .first;
    return it->second;
  };
  // The returned rax: followed through the merges of its own chain. Where
  // it arrives at the incoming rax, that path does not set rax and returns
  // whatever the caller had there (unspecified, like a C function that
  // falls off its end); that is not a read of the incoming rax. A real use
  // of it elsewhere still reaches it through the slice below.
  llvm::DenseSet<Value> raxChainSeen;
  auto pushReturnedRax = [&](Value v) {
    llvm::SmallVector<Value> chain{v};
    while (!chain.empty()) {
      Value x = chain.pop_back_val();
      if (!raxChainSeen.insert(x).second)
        continue;
      if (x == entry.getArgument(kRet))
        continue;
      if (auto arg = dyn_cast<BlockArgument>(x); arg && arg.getOwner() != &entry) {
        for (auto it = arg.getOwner()->pred_begin();
             it != arg.getOwner()->pred_end(); ++it)
          if (auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator()))
            if (Value in = br.getSuccessorOperands(it.getSuccessorIndex())
                               [arg.getArgNumber()])
              chain.push_back(in);
        continue;
      }
      push(x);
    }
  };
  fn.walk([&](Operation *op) {
    if (auto ret = dyn_cast<func::ReturnOp>(op)) {
      if (ret.getNumOperands() == kNumStateValues) {
        push(ret.getOperand(kMemIdx));
        if (sig.returnsRax)
          pushReturnedRax(ret.getOperand(kRet));
        if (sig.returnsRax && sig.returnsPair)
          push(ret.getOperand(ci.intRets[1])); // the high word (r1, edx)
        if (!sig.returnsRax && sig.returnsFP)
          push(ret.getOperand(kFpRet));
      } else {
        for (Value v : ret.getOperands())
          push(v);
      }
      return;
    }
    if (auto j = dyn_cast<mach::JumpIndirectOp>(op);
        j && j.getState().size() == kNumStateValues) {
      std::optional<CallSummary> s;
      std::string kind = tailTarget(j, s);
      if (kind == "switch-default")
        return; // out-of-table targets of a resolved switch
      if (kind == "tail") {
        pushCallInputs(j.getTarget(), j.getState(), s);
        return;
      }
      for (Value v : op->getOperands())
        push(v);
      return;
    }
    if (auto br = dyn_cast<BranchOpInterface>(op)) {
      llvm::DenseSet<unsigned> forwarded;
      for (unsigned i = 0; i < op->getNumSuccessors(); ++i) {
        OperandRange r = br.getSuccessorOperands(i).getForwardedOperands();
        for (unsigned k = 0; k < r.size(); ++k)
          forwarded.insert(r.getBeginOperandIndex() + k);
      }
      for (OpOperand &o : op->getOpOperands())
        if (!forwarded.count(o.getOperandNumber()))
          push(o.get());
      return;
    }
    if (auto call = dyn_cast<mach::CallOp>(op);
        call && call.getArgs().size() == kNumStateValues) {
      pushCallInputs(call.getTarget(), call.getArgs(), summaryOfCall(call));
      return;
    }
    if (op->hasTrait<OpTrait::IsTerminator>() || !isMemoryEffectFree(op))
      for (Value v : op->getOperands())
        push(v);
  });
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      Block *b = arg.getOwner();
      if (b == &entry) {
        used.set(arg.getArgNumber());
        continue;
      }
      for (auto it = b->pred_begin(); it != b->pred_end(); ++it)
        if (auto br = dyn_cast<BranchOpInterface>((*it)->getTerminator()))
          push(br.getSuccessorOperands(it.getSuccessorIndex())
                   [arg.getArgNumber()]);
      continue;
    }
    if (Operation *d = v.getDefiningOp()) {
      if (auto st = dyn_cast<mach::StoreOp>(d);
          st && isPrivateSpill(st.getAddr())) {
        push(st.getMem());
        continue;
      }
      // Saving the incoming value of a callee-saved register (push rbx in
      // a prologue) is not a use: under the convention that value means
      // nothing to the function except that it is restored.
      // AAPCS64 also saves the link register (stp x29, x30) and the low
      // halves of v8-v15 (stp d8, d9): those are saves, not inputs either.
      if (auto st = dyn_cast<mach::StoreOp>(d)) {
        Value saved = st.getValue();
        bool lowHalf = false;
        if (auto sl = saved.getDefiningOp<mach::SliceOp>();
            sl && sl.getOffset() == 0 && arch->arch == common::Arch::AArch64 &&
            sl.getType().getIntOrFloatBitWidth() == 64) {
          saved = sl.getInput();
          lowHalf = true;
        }
        // i386: push ebx stores the 32-bit register, the whole value of
        // its container.
        bool i386Low = false;
        if (auto sl = saved.getDefiningOp<mach::SliceOp>();
            sl && sl.getOffset() == 0 && arch->pointerBytes == 4 &&
            sl.getType().getIntOrFloatBitWidth() == 32) {
          saved = sl.getInput();
          i386Low = true;
        } else if (auto tr = saved.getDefiningOp<arith::TruncIOp>();
                   tr && arch->pointerBytes == 4 &&
                   tr.getType().getIntOrFloatBitWidth() == 32) {
          saved = tr.getIn();
          i386Low = true;
        }
        (void)i386Low;
        auto arg = dyn_cast<BlockArgument>(saved);
        unsigned n = arg ? arg.getArgNumber() : ~0u;
        bool v8to15 = arch->arch == common::Arch::AArch64 && n >= 36 + 8 &&
                      n <= 36 + 15; // v8-v15 (MachineState: v0 at 36)
        bool isSave = arg && arg.getOwner() == &entry &&
                      ((!lowHalf && ci.calleeSaved.test(n) && n != kSp &&
                        n != kMemIdx) ||
                       (!lowHalf && arch->linkReg && n == *arch->linkReg) ||
                       (lowHalf && v8to15));
        if (isSave) {
          push(st.getMem());
          push(st.getAddr());
          continue;
        }
      }
      if (auto call = dyn_cast<mach::CallOp>(d);
          call && call.getArgs().size() == kNumStateValues) {
        pushCallInputs(call.getTarget(), call.getArgs(), summaryOfCall(call));
        continue;
      }
      // `setz al` / `mov al, 1` into the incoming rax: the upper bits are
      // the caller's own garbage; a C caller of a bool/char function reads
      // only the low part, so this is not a use of the incoming rax.
      if (auto ins = dyn_cast<mach::InsertOp>(d);
          ins && (narrowRaxWrites.count(d) ||
                  (ins.getOffset() == 0 &&
                   ins.getDest() == entry.getArgument(kRet)))) {
        push(ins.getValue());
        continue;
      }
      // A narrow write into a callee-saved register used as scratch (`mov
      // sil, 1` in a loop): the rest of the register is its entry value,
      // which under the convention is only something to restore, never
      // data. Only the written part is a use.
      if (auto ins = dyn_cast<mach::InsertOp>(d);
          ins && overCalleeSavedEntry(ins.getDest())) {
        push(ins.getValue());
        continue;
      }
      for (Value o : d->getOperands())
        push(o);
    }
  }

  // 3. Parameters: argument registers in convention order, up to the last
  // one used, so positions match a C prototype.
  llvm::BitVector taken(kNumStateValues);
  auto addPrefix = [&](const std::vector<unsigned> &regs) {
    int last = -1;
    for (unsigned j = 0; j < regs.size(); ++j)
      if (used.test(regs[j]))
        last = int(j);
    for (int j = 0; j <= last; ++j) {
      sig.params.push_back(regs[j]);
      taken.set(regs[j]);
    }
    return unsigned(last + 1);
  };
  sig.intCount = addPrefix(intArgs);
  sig.fpCount = addPrefix(fpArgs);
  sig.stackArgs = stackSlots;
  unsigned rsp = kSp;
  sig.ownStack = used.test(rsp) && stackSlots == 0;
  // i386 (all arguments) and ARM (the fifth word on): stack slots; the
  // wrapper takes them as parameters and passes a stack of its own with
  // them stored in place.
  if (arch->pointerBytes == 4 && used.test(rsp)) {
    sig.ownStack = true;
    sig.stackParams = stackSlots;
  }
  auto special = [&](unsigned k) {
    return k < specials.size() ? std::optional<unsigned>(specials[k].first)
                               : std::nullopt;
  };
  sig.fsGlobal = special(0) && used.test(*special(0));
  sig.gsGlobal = special(1) && used.test(*special(1));
  // Anything else the code reads stays a parameter (rsp when there are
  // stack arguments, callee-saved registers it uses as inputs): replacing
  // a real input by poison would change the meaning. For callers such a
  // function is not described by an argument count.
  // i386: the x87 control word (r8, X87.cpp) is the ABI default at entry.
  auto defaultCw = [&](unsigned i) {
    return arch->arch == common::Arch::X86_32 && i == 8;
  };
  for (unsigned i = 0; i < kNumStateValues; ++i)
    if (used.test(i) && !taken.test(i) && i != kMemIdx &&
        !(i == rsp && sig.ownStack) && !(special(0) == i && sig.fsGlobal) &&
        !(special(1) == i && sig.gsGlobal) && !defaultCw(i)) {
      sig.params.push_back(i);
      // i386 fastcall (ecx, edx) and thiscall (ecx) pass arguments there.
      bool regArg = arch->arch == common::Arch::X86_32 && (i == 1 || i == 2);
      if (i != rsp && !regArg)
        incomplete("reads " + valueName(i) + " on entry");
    }

  // 4. The function's own prototype (its C++ mangling, or a C name from the
  // platform headers) is what its callers rely on: it decides the argument
  // registers and the return, whatever the code passes on to unknown
  // callees. What the code reads besides argument registers stays a
  // parameter.
  if (auto entryAttr = fn->getAttrOfType<IntegerAttr>("kraftwerk.entry"))
    if (auto own = ownPrototype(image, entryAttr.getValue().getZExtValue(), conv)) {
      CallSummary ps = summaryFromPrototype(*own, conv);
      llvm::BitVector isArg(kNumStateValues);
      for (unsigned r : intArgs)
        isArg.set(r);
      for (unsigned r : fpArgs)
        isArg.set(r);
      std::vector<unsigned> params;
      std::vector<std::pair<std::string, CType>> types;
      bool typed = !own->variadic;
      std::vector<unsigned> his;
      std::vector<std::pair<std::string, CType>> armStack;
      bool armStackOk = true;
      if (typed) {
        for (const ProtoParam &pp : protoParams(*own, conv)) {
          if (pp.reg != ~0u) {
            params.push_back(pp.reg);
            types.push_back({pp.name, pp.type});
            // A 64-bit value in a core register pair (jlong, soft double).
            his.push_back(arch->arch == common::Arch::ARM &&
                                  pp.reg < arch->numGPRs && wideOn32(pp.type)
                              ? pp.reg + 1
                              : ~0u);
          } else if (arch->arch == common::Arch::ARM) {
            if (pp.type.cls == CType::Record)
              armStackOk = false;
            armStack.push_back({pp.name, pp.type});
          }
        }
      } else {
        for (unsigned j = 0; j < ps.intArgs && j < intArgs.size(); ++j)
          params.push_back(intArgs[j]);
        for (unsigned j = 0; j < ps.fpArgs && j < fpArgs.size(); ++j)
          params.push_back(fpArgs[j]);
        types.resize(params.size());
      }
      bool armOwnStack = arch->arch == common::Arch::ARM && typed &&
                         !armStack.empty() && armStackOk;
      for (unsigned i : sig.params)
        if (!isArg.test(i) &&
            !(armOwnStack && i == arch->spIdx) &&
            std::find(params.begin(), params.end(), i) == params.end()) {
          params.push_back(i);
          types.push_back({});
        }
      his.resize(params.size(), ~0u);
      sig.params = std::move(params);
      sig.paramTypes = std::move(types);
      sig.paramHi = std::move(his);
      if (armOwnStack) {
        // The declared stack parameters, in order (4-byte slots, 64-bit
        // values 8-byte aligned).
        unsigned off = 0;
        for (auto &[pn, t] : armStack)
          off = (wideOn32(t) ? (off + 7) / 8 * 8 + 8 : off + 4);
        sig.stackParamTypes = std::move(armStack);
        sig.stackParams = off / 4;
        sig.ownStack = true;
      }
      sig.intCount = ps.intArgs;
      sig.fpCount = ps.fpArgs;
      sig.stackArgs = ps.stackArgs;
      // An unknown return type (Itanium mangling): what the code returns.
      if (!own->retUnknown) {
        sig.returnsRax = ps.returnsRax;
        sig.returnsPair = ps.returnsPair;
        sig.returnsFP = ps.returnsFP;
      }
      sig.complete = true;
      sig.reason.clear();
      sig.prototype = own->text() + " (" + own->source + ")";
      if (ps.returnsRax && !own->hiddenReturn && own->ret.cls == CType::Int)
        sig.retType = own->ret;
      else if (ps.returnsRax && own->ret.cls == CType::Record)
        sig.retType = CType{own->ret.spelling + " *", CType::Int, 8, true}; // hidden pointer
      else if (!ps.returnsRax && ps.returnsFP && own->ret.cls == CType::FP)
        sig.retType = own->ret; // the declared spelling (jfloat, FLOAT, ...)
      // i386: the declared parameters are the stack slots, in order.
      if (arch->arch == common::Arch::X86_32 && !own->variadic) {
        unsigned slots = 0;
        bool ok = true;
        std::vector<std::pair<std::string, CType>> st;
        for (auto &[pname, t] : own->params) {
          unsigned size = t.pointer ? 4
                          : t.cls == CType::Int && t.size == 8 && !wideOn32(t)
                              ? 4
                              : t.size;
          if (!size || (t.cls == CType::Record && size > 8)) {
            ok = false;
            break;
          }
          st.push_back({pname, t});
          slots += (size + 3) / 4;
        }
        if (ok && slots) {
          sig.stackParamTypes = std::move(st);
          sig.stackParams = slots;
          sig.ownStack = true;
          sig.stackArgs = slots;
        }
      }
    }
  return sig;
}

/// Renames the lifted function to NAME.state (internal, always inlined)
/// and adds `NAME` with the C signature calling it.
bool addCWrapper(llvm::Module &m, const std::string &name,
                 const CSignature &sig, uint64_t base, uint64_t entryAddr,
                 std::string &error) {
  const common::ArchInfo &arch =
      sig.arch ? *sig.arch : common::archInfo(common::Arch::X86_64);
  llvm::Function *st = m.getFunction(name);
  if (!st || st->arg_size() != arch.numValues) {
    error = "unexpected signature of the lifted function";
    return false;
  }
  st->setName(name + ".state");
  st->setLinkage(llvm::GlobalValue::InternalLinkage);
  st->addFnAttr(llvm::Attribute::AlwaysInline);
  llvm::LLVMContext &ctx = m.getContext();
  // Parameter types: the prototype's (pointers, narrow integers, float and
  // double) where there is one, else the register's.
  auto cType = [&](const CType &t) -> llvm::Type * {
    if (t.spelling.empty())
      return nullptr;
    if (t.pointer)
      return llvm::PointerType::get(ctx, 0);
    if (t.cls == CType::FP)
      return t.size == 4 ? llvm::Type::getFloatTy(ctx)
             : t.size == 8 ? llvm::Type::getDoubleTy(ctx)
                           : nullptr;
    if (t.size == 1 || t.size == 2 || t.size == 4 || t.size == 8)
      return llvm::Type::getIntNTy(ctx, t.size * 8);
    return nullptr;
  };
  std::vector<llvm::Type *> types;
  for (unsigned j = 0; j < sig.params.size(); ++j) {
    llvm::Type *t = j < sig.paramTypes.size() ? cType(sig.paramTypes[j].second)
                                              : nullptr;
    // i386 registers hold 32-bit values.
    if (!t && arch.pointerBytes == 4 && sig.params[j] < arch.numGPRs)
      t = llvm::Type::getInt32Ty(ctx);
    types.push_back(t ? t : st->getFunctionType()->getParamType(sig.params[j]));
  }
  // Stack slots as parameters (i386): the prototype's (pointers as 32-bit
  // values: the lifted code reads 4-byte slots), else one integer each.
  std::vector<unsigned> stackOffsets; // per stack parameter
  if (!sig.stackParamTypes.empty()) {
    unsigned off = 0;
    for (auto &[pname, t] : sig.stackParamTypes) {
      unsigned size = t.pointer ? 4
                      : t.cls == CType::Int && t.size == 8 && !wideOn32(t)
                          ? 4
                          : t.size;
      if (arch.arch == common::Arch::ARM && size == 8)
        off = (off + 7) / 8 * 8; // AAPCS: 8-byte aligned
      llvm::Type *ty = t.pointer ? llvm::Type::getInt32Ty(ctx)
                       : t.cls == CType::FP
                           ? (size == 4 ? llvm::Type::getFloatTy(ctx)
                                        : llvm::Type::getDoubleTy(ctx))
                           : llvm::Type::getIntNTy(ctx, 8 * size);
      types.push_back(ty);
      stackOffsets.push_back(off);
      off += (size + 3) / 4 * 4;
    }
  } else {
    for (unsigned j = 0; j < sig.stackParams; ++j) {
      types.push_back(llvm::Type::getIntNTy(ctx, 8 * arch.pointerBytes));
      stackOffsets.push_back(j * arch.pointerBytes);
    }
  }
  llvm::Type *declaredRet = sig.returnsRax ? cType(sig.retType) : nullptr;
  llvm::Type *ret = declaredRet ? declaredRet
                    : sig.returnsRax
                        ? llvm::Type::getIntNTy(
                              ctx, sig.returnsPair ? 64 : 8 * arch.pointerBytes)
                    : sig.returnsFP == 80 ? llvm::Type::getX86_FP80Ty(ctx)
                    : sig.returnsFP == 64 ? llvm::Type::getDoubleTy(ctx)
                    : sig.returnsFP == 32 ? llvm::Type::getFloatTy(ctx)
                                          : llvm::Type::getVoidTy(ctx);
  auto *w = llvm::Function::Create(llvm::FunctionType::get(ret, types, false),
                                   llvm::GlobalValue::ExternalLinkage, name, m);
  for (unsigned j = 0; j < sig.params.size(); ++j) {
    std::string pname = j < sig.paramTypes.size() ? sig.paramTypes[j].first : "";
    w->getArg(j)->setName(pname.empty() ? arch.valueName(sig.params[j]) : pname);
  }
  for (unsigned j = 0; j < stackOffsets.size(); ++j)
    w->getArg(unsigned(sig.params.size()) + j)
        ->setName(j < sig.stackParamTypes.size() &&
                          !sig.stackParamTypes[j].first.empty()
                      ? sig.stackParamTypes[j].first
                      : "arg" + std::to_string(j + 1));
  llvm::IRBuilder<> b(llvm::BasicBlock::Create(ctx, "entry", w));
  llvm::Type *i64 = llvm::Type::getInt64Ty(ctx);
  // A typed parameter as the register value the lifted code expects.
  auto toState = [&](llvm::Value *v, llvm::Type *t) -> llvm::Value * {
    if (v->getType() == t)
      return v;
    if (v->getType()->isPointerTy())
      v = b.CreatePtrToInt(v, i64);
    else if (v->getType()->isFloatingPointTy())
      v = b.CreateBitCast(v, b.getIntNTy(v->getType()->getPrimitiveSizeInBits()));
    return b.CreateZExtOrTrunc(v, t);
  };
  llvm::Value *ownRsp = nullptr;
  if (sig.ownStack) {
    // 64 KB of stack; the stack pointer has 64 bytes (home space,
    // alignment) above it and points at the return-address slot on x86
    // (8 mod 16 as after a call), 16-byte aligned on AArch64.
    constexpr uint64_t kStack = 0x10000;
    auto *frame = b.CreateAlloca(llvm::ArrayType::get(b.getInt8Ty(), kStack),
                                 nullptr, "stack");
    frame->setAlignment(llvm::Align(16));
    ownRsp = b.CreateAdd(b.CreatePtrToInt(frame, i64),
                         b.getInt64(kStack - 64 - arch.callPushBytes),
                         arch.valueName(arch.spIdx));
    // The stack arguments in their slots above the return address.
    for (unsigned j = 0; j < stackOffsets.size(); ++j) {
      llvm::Value *slot = b.CreateAdd(
          ownRsp, b.getInt64(arch.callPushBytes + stackOffsets[j]));
      b.CreateStore(w->getArg(unsigned(sig.params.size()) + j),
                    b.CreateIntToPtr(slot, llvm::PointerType::get(ctx, 0)));
    }
  }
  auto segGlobal = [&](const char *gname) -> llvm::Value * {
    llvm::GlobalVariable *g = m.getGlobalVariable(gname);
    if (!g)
      g = new llvm::GlobalVariable(m, i64, /*isConstant=*/false,
                                   llvm::GlobalValue::ExternalLinkage,
                                   nullptr, gname);
    return b.CreateLoad(i64, g, llvm::StringRef(gname).drop_front(12));
  };
  auto specials = specialValues(arch);
  auto specialAt = [&](unsigned k, unsigned i) {
    return k < specials.size() && specials[k].first == i;
  };
  std::vector<llvm::Value *> args;
  for (unsigned i = 0; i < arch.numValues; ++i) {
    llvm::Type *t = st->getFunctionType()->getParamType(i);
    auto it = std::find(sig.params.begin(), sig.params.end(), i);
    auto hiIt = std::find(sig.paramHi.begin(), sig.paramHi.end(), i);
    auto asI64 = [&](llvm::Value *v) -> llvm::Value * {
      if (v->getType()->isFloatingPointTy())
        v = b.CreateBitCast(v, b.getIntNTy(v->getType()->getPrimitiveSizeInBits()));
      return b.CreateZExtOrTrunc(v, i64);
    };
    if (it != sig.params.end()) {
      unsigned j = unsigned(it - sig.params.begin());
      if (j < sig.paramHi.size() && sig.paramHi[j] != ~0u)
        args.push_back(b.CreateZExtOrTrunc(
            b.CreateAnd(asI64(w->getArg(j)), 0xffffffffull), t));
      else
        args.push_back(toState(w->getArg(j), t));
    } else if (i != ~0u && hiIt != sig.paramHi.end()) {
      unsigned j = unsigned(hiIt - sig.paramHi.begin());
      args.push_back(b.CreateZExtOrTrunc(b.CreateLShr(asI64(w->getArg(j)), 32), t));
    }
    else if (i == arch.spIdx && ownRsp)
      args.push_back(ownRsp);
    else if (specialAt(0, i) && sig.fsGlobal)
      args.push_back(segGlobal(specials[0].second));
    else if (specialAt(1, i) && sig.gsGlobal)
      args.push_back(segGlobal(specials[1].second));
    else if (i == arch.memIdx)
      args.push_back(llvm::Constant::getNullValue(t)); // token placeholder
    else if (arch.arch == common::Arch::X86_32 && i == 8)
      args.push_back(llvm::ConstantInt::get(t, 0x37f)); // x87 control word
    else
      args.push_back(llvm::PoisonValue::get(t));
  }
  llvm::CallInst *call = b.CreateCall(st, args);
  // A subprogram for the wrapper keeps the inlined debug lines (the
  // addresses) valid.
  if (llvm::DISubprogram *sp = st->getSubprogram()) {
    llvm::DIBuilder dib(m, /*AllowUnresolved=*/false, sp->getUnit());
    unsigned line = entryAddr >= base ? unsigned(entryAddr - base + 1) : 0;
    llvm::DISubprogram *wsp = dib.createFunction(
        sp->getFile(), name, name, sp->getFile(), line,
        dib.createSubroutineType(dib.getOrCreateTypeArray({})), line,
        llvm::DINode::FlagZero, llvm::DISubprogram::SPFlagDefinition);
    w->setSubprogram(wsp);
    call->setDebugLoc(llvm::DILocation::get(ctx, line, 0, wsp));
    dib.finalize();
  }
  ConventionInfo wci = common::conventionInfo(
      arch.arch == common::Arch::AArch64  ? x86::Convention::AAPCS64
      : arch.arch == common::Arch::X86_32 ? x86::Convention::Cdecl
      : arch.arch == common::Arch::ARM
          ? (sig.returnsFP ? x86::Convention::AAPCSVFP : x86::Convention::AAPCS)
          : x86::Convention::SysV);
  if (sig.returnsRax) {
    unsigned r0 = wci.intRets[0];
    llvm::Value *rax = call->getType()->isStructTy()
                           ? b.CreateExtractValue(call, {r0},
                                                  arch.valueName(r0))
                           : static_cast<llvm::Value *>(call);
    if (sig.returnsPair && call->getType()->isStructTy() &&
        wci.intRets.size() > 1) {
      // r0:r1 (eax:edx): low and high words of the 64-bit result.
      unsigned r1 = wci.intRets[1];
      llvm::Value *hi = b.CreateExtractValue(call, {r1}, arch.valueName(r1));
      rax = b.CreateOr(b.CreateAnd(rax, 0xffffffffull), b.CreateShl(hi, 32));
    }
    if (ret->isPointerTy())
      rax = b.CreateIntToPtr(rax, ret);
    else if (ret != rax->getType())
      rax = b.CreateTrunc(rax, ret);
    b.CreateRet(rax);
  } else if (sig.returnsFP && call->getType()->isStructTy()) {
    unsigned f0 = wci.fpRets[0];
    llvm::Value *x = b.CreateExtractValue(call, {f0}, arch.valueName(f0));
    x = b.CreateTrunc(x, b.getIntNTy(sig.returnsFP));
    b.CreateRet(b.CreateBitCast(x, ret));
  } else {
    b.CreateRetVoid();
  }
  return true;
}

/// An import call with its header prototype: the parameters in declaration
/// order from the registers or stack slots the convention assigns, as the
/// declared types (pointers, narrow integers, float/double from the low
/// bits of the xmm register), and the result into rax or xmm0. Returns
/// false (nothing changed) for what it cannot type: SysV records passed by
/// value, x87 long double.
llvm::CallInst *typedImportCall(llvm::CallInst *c, const Prototype &proto,
                                x86::Convention conv, llvm::StringRef import,
                                llvm::Value *indirectTarget = nullptr,
                                llvm::StringRef overloadName = "") {
  using x86::Convention;
  bool win = conv == Convention::Win64;
  bool arm32 = common::isArm32(conv);
  bool armVfp = conv == Convention::AAPCSVFP && !proto.variadic;
  unsigned sUsed = 0; // AAPCS-VFP: bit i set when s_i is taken
  llvm::LLVMContext &ctx = c->getContext();
  llvm::Module &m = *c->getModule();
  llvm::Type *i64 = llvm::Type::getInt64Ty(ctx), *i128 = llvm::Type::getInt128Ty(ctx);
  llvm::Type *ptr = llvm::PointerType::get(ctx, 0);
  ConventionInfo ci = convInfo(conv);
  const common::ArchInfo &archI = *ci.arch;
  const unsigned kNumStateValues = archI.numValues, kMemIdx = archI.memIdx,
                 kSp = archI.spIdx, kRet = ci.intRets[0],
                 kFpRet = ci.fpRets.empty() ? ~0u : ci.fpRets[0];
  const int64_t kFirstArgSlot = int64_t(archI.callPushBytes) + ci.homeSpace;
  (void)kNumStateValues;
  std::vector<unsigned> intRegs, fpRegs;
  argRegs(conv, intRegs, fpRegs);
  auto state = [&](unsigned i) { return c->getArgOperand(1 + i); };

  // LLVM type of a C type as passed (nullptr: cannot type it).
  auto passType = [&](const CType &t) -> llvm::Type * {
    if (t.pointer)
      return ptr;
    if (arm32) { // ILP32: only the explicitly 64-bit types are 8 bytes
      if (t.cls == CType::Record) // up to 4 bytes in one register
        return t.size && t.size <= 4 ? llvm::Type::getInt32Ty(ctx) : nullptr;
      if (t.cls == CType::Int && t.size == 8 && !wideOn32(t))
        return llvm::Type::getInt32Ty(ctx);
    }
    switch (t.cls) {
    case CType::Void:
      return llvm::Type::getVoidTy(ctx);
    case CType::FP:
      return t.size == 4 ? llvm::Type::getFloatTy(ctx)
             : t.size == 8 ? llvm::Type::getDoubleTy(ctx)
                           : nullptr;
    case CType::Record:
      if (win)
        return t.size == 1 || t.size == 2 || t.size == 4 || t.size == 8
                   ? llvm::Type::getIntNTy(ctx, t.size * 8)
                   : ptr; // by reference
      return t.size && t.size <= 8 ? i64 : nullptr;
    case CType::Int:
      return t.size == 1 || t.size == 2 || t.size == 4 || t.size == 8
                 ? llvm::Type::getIntNTy(ctx, t.size * 8)
                 : i64;
    }
    return nullptr;
  };

  std::vector<CType> params;
  bool hidden = proto.hiddenReturn;
  // AAPCS: records over 4 bytes are returned through a pointer the caller
  // passes in r0 (r0 is not meaningful afterwards); smaller ones in r0.
  bool armHidden = arm32 && (hidden || (proto.ret.cls == CType::Record &&
                                         proto.ret.size > 4));
  if (armHidden) {
    hidden = false;
    params.push_back(CType{"void *", CType::Int, 4, true});
  }
  if (!arm32 && !hidden && proto.ret.cls == CType::Record &&
      (win ? !(proto.ret.size == 1 || proto.ret.size == 2 ||
               proto.ret.size == 4 || proto.ret.size == 8)
           : proto.ret.size > 8)) {
    if (!win && proto.ret.size <= 16)
      return nullptr; // rax:rdx pair
    if (conv == Convention::AAPCS64)
      return nullptr; // result address in x8 (not modelled yet)
    hidden = true;
    params.push_back(CType{"void *", CType::Int, 8, true});
  }
  for (auto &[n, t] : proto.params)
    params.push_back(t);

  llvm::IRBuilder<> b(c);
  std::vector<llvm::Value *> args;
  std::vector<llvm::Type *> types;
  int64_t firstSlot = kFirstArgSlot;
  unsigned pos = 0, ints = 0, fps = 0, slot = 0;
  auto fromReg = [&](llvm::Value *v, llvm::Type *ty) -> llvm::Value * {
    if (ty->isPointerTy())
      return b.CreateIntToPtr(v, ty);
    if (ty->isFloatingPointTy()) {
      unsigned bits = ty->getPrimitiveSizeInBits();
      return b.CreateBitCast(b.CreateTrunc(v, b.getIntNTy(bits)), ty);
    }
    unsigned bits = ty->getIntegerBitWidth();
    return bits < v->getType()->getIntegerBitWidth() ? b.CreateTrunc(v, ty) : v;
  };
  auto fromStack = [&](llvm::Type *ty) -> llvm::Value * {
    llvm::Value *at = b.CreateAdd(
        state(kSp), b.getInt64(firstSlot + archI.pointerBytes * slot));
    if (archI.pointerBytes == 4) {
      // i386: 4-byte slots; a pointer is a 32-bit value, a double or a
      // 64-bit integer takes two slots.
      unsigned size = ty->isPointerTy() ? 4 : ty->getPrimitiveSizeInBits() / 8;
      slot += std::max(1u, (size + 3) / 4);
      if (ty->isPointerTy())
        return b.CreateIntToPtr(
            b.CreateZExt(b.CreateLoad(b.getInt32Ty(), b.CreateIntToPtr(at, ptr)),
                         i64),
            ty);
      return b.CreateLoad(ty, b.CreateIntToPtr(at, ptr));
    }
    ++slot;
    return b.CreateLoad(ty, b.CreateIntToPtr(at, ptr));
  };
  for (const CType &t : params) {
    llvm::Type *ty = passType(t);
    if (!ty || ty->isVoidTy())
      return nullptr;
    bool fp = ty->isFloatingPointTy();
    llvm::Value *v;
    if (armVfp && fp) {
      // s0-s15 / d0-d7 with back-filling; s(2k+1) is the high half of dk.
      unsigned need = ty->isDoubleTy() ? 2 : 1, at = ~0u;
      for (unsigned i = 0; i + need <= 16; i += need) {
        unsigned m = ((1u << need) - 1) << i;
        if (!(sUsed & m)) {
          sUsed |= m;
          at = i;
          break;
        }
      }
      if (at == ~0u) {
        sUsed = 0xffff;
        v = fromStack(ty);
      } else {
        llvm::Value *d = state(fpRegs[at / 2]);
        if (need == 2)
          v = b.CreateBitCast(d, ty);
        else
          v = b.CreateBitCast(
              b.CreateTrunc(b.CreateLShr(d, (at & 1) ? 32 : 0), b.getInt32Ty()),
              ty);
      }
    } else if (arm32) {
      // r0-r3, 64-bit values in an even/odd pair (low word first).
      bool wide = ty->isDoubleTy() || ty->isIntegerTy(64);
      if (wide && (ints & 1))
        ++ints;
      if (ints + (wide ? 2 : 1) <= intRegs.size()) {
        if (wide) {
          llvm::Value *lo = b.CreateAnd(state(intRegs[ints]), 0xffffffffull);
          llvm::Value *hi = b.CreateShl(state(intRegs[ints + 1]), 32);
          llvm::Value *v64 = b.CreateOr(lo, hi);
          v = ty->isDoubleTy() ? b.CreateBitCast(v64, ty) : v64;
          ints += 2;
        } else {
          v = fromReg(state(intRegs[ints++]), ty);
        }
      } else {
        ints = intRegs.size();
        v = fromStack(ty);
      }
    } else if (win) {
      if (pos < 4)
        v = fromReg(state(fp ? fpRegs[pos] : intRegs[pos]), ty);
      else
        v = fromStack(ty);
      ++pos;
    } else if (fp) {
      v = fps < fpRegs.size() ? fromReg(state(fpRegs[fps++]), ty) : fromStack(ty);
    } else {
      v = ints < intRegs.size() ? fromReg(state(intRegs[ints++]), ty) : fromStack(ty);
    }
    args.push_back(v);
    types.push_back(ty);
  }
  if (proto.variadic) {
    // Further arguments the caller may pass: the remaining integer argument
    // registers (Win64 copies variadic floats there too).
    unsigned from = win ? pos : ints;
    for (unsigned j = from; j < intRegs.size(); ++j)
      args.push_back(state(intRegs[j]));
  }

  llvm::Type *retTy = armHidden ? llvm::Type::getVoidTy(ctx)
                     : hidden  ? ptr
                     : proto.retUnknown
                         ? llvm::Type::getIntNTy(ctx, 8 * archI.pointerBytes)
                         : passType(proto.ret);
  if (!retTy)
    return nullptr;
  auto *fty = llvm::FunctionType::get(retTy, types, proto.variadic);
  llvm::CallInst *nc;
  if (indirectTarget) {
    // A call through a function pointer (a vftable slot) with the slot's
    // prototype.
    llvm::Value *fp = indirectTarget->getType()->isPointerTy()
                          ? indirectTarget
                          : b.CreateIntToPtr(indirectTarget, ptr);
    nc = b.CreateCall(fty, fp, args, retTy->isVoidTy() ? "" : "ret");
  } else {
    std::string sym = llvm::StringRef(import).rsplit('!').second.str();
    if (sym.empty())
      sym = import.str();
    // Overloads share a readable name: another type under it takes the
    // exact (mangled) name.
    if (llvm::Function *ex = m.getFunction(sym);
        ex && ex->getFunctionType() != fty && !overloadName.empty())
      sym = overloadName.str();
    llvm::FunctionCallee callee = m.getOrInsertFunction(sym, fty);
    nc = b.CreateCall(fty, callee.getCallee(), args,
                      retTy->isVoidTy() ? "" : "ret");
  }
  nc->setDebugLoc(c->getDebugLoc());

  // The result in the state: rax for integers and pointers, xmm0 for
  // floating point; other caller-saved registers become poison.
  llvm::Value *rax = nullptr, *xmm0 = nullptr, *r1 = nullptr;
  llvm::Value *d0 = nullptr;
  if (armVfp && retTy->isFloatingPointTy()) {
    // s0 / d0.
    unsigned bits = retTy->getPrimitiveSizeInBits();
    d0 = b.CreateZExt(b.CreateBitCast(nc, b.getIntNTy(bits)), i64);
  } else if (arm32 && !retTy->isVoidTy()) {
    // Soft-float: r0 (and r1 for 64-bit results), 32-bit values zero-
    // extended in their containers.
    unsigned bits = retTy->isPointerTy() ? 32 : retTy->getPrimitiveSizeInBits();
    llvm::Value *v = retTy->isPointerTy() ? b.CreatePtrToInt(nc, i64)
                     : retTy->isFloatingPointTy()
                         ? b.CreateZExt(b.CreateBitCast(nc, b.getIntNTy(bits)), i64)
                         : b.CreateZExtOrTrunc(nc, i64);
    rax = b.CreateAnd(v, 0xffffffffull);
    if (bits == 64 && ci.intRets.size() > 1)
      r1 = b.CreateLShr(v, 32);
  } else if (retTy->isPointerTy())
    rax = b.CreatePtrToInt(nc, i64);
  else if (retTy->isFloatingPointTy())
    xmm0 = b.CreateZExt(b.CreateBitCast(nc, b.getIntNTy(retTy->getPrimitiveSizeInBits())), i128);
  else if (retTy->isIntegerTy())
    rax = retTy->getIntegerBitWidth() < 64 ? b.CreateZExt(nc, i64) : nc;
  std::vector<llvm::ExtractValueInst *> uses;
  for (llvm::User *u : c->users())
    uses.push_back(llvm::cast<llvm::ExtractValueInst>(u));
  for (llvm::ExtractValueInst *ev : uses) {
    unsigned i = ev->getIndices()[0];
    llvm::Value *r;
    if (i == kRet && rax)
      r = rax;
    else if (r1 && i == ci.intRets[1])
      r = r1;
    else if (d0 && i == ci.fpRets[0])
      r = d0;
    else if (i == kFpRet && xmm0)
      r = xmm0;
    else if (ci.calleeSaved.test(i) || i == kSp || i == kMemIdx)
      r = state(i);
    else if (ci.calleeSavedLow64.test(i) && ev->getType()->isIntegerTy(128))
      r = b.CreateZExt(b.CreateTrunc(state(i), b.getInt64Ty()), ev->getType());
    else
      r = llvm::PoisonValue::get(ev->getType());
    if (r->getType() != ev->getType())
      r = llvm::PoisonValue::get(ev->getType());
    ev->replaceAllUsesWith(r);
    ev->eraseFromParent();
  }
  c->eraseFromParent();
  return nc;
}

/// C view: a stack object passed where a prototype expects a pointer to a
/// known struct (`CreateProcessW(..., &si, &pi)`) gets its accesses named
/// after the struct and its fields: `%_STARTUPINFOW.cb = getelementptr i8,
/// ptr %stack, i64 N`. Only names change. Returns the number of named
/// values.
unsigned nameStructArgs(llvm::Module &m, x86::Convention conv) {
  const PrototypeDB &db = PrototypeDB::forConvention(conv);
  unsigned named = 0;
  for (llvm::Function &f : m) {
    if (f.isDeclaration())
      continue;
    // Constant-offset addresses into an alloca: base, offset.
    auto stackOffset = [](llvm::Value *v)
        -> std::optional<std::pair<llvm::AllocaInst *, int64_t>> {
      // inttoptr(ptrtoint(alloca) + C)
      if (auto *ip = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
        llvm::Value *x = ip->getOperand(0);
        int64_t off = 0;
        if (auto *add = llvm::dyn_cast<llvm::BinaryOperator>(x);
            add && add->getOpcode() == llvm::Instruction::Add)
          if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1))) {
            off = k->getSExtValue();
            x = add->getOperand(0);
          }
        if (auto *pi = llvm::dyn_cast<llvm::PtrToIntInst>(x))
          if (auto *base = llvm::dyn_cast<llvm::AllocaInst>(pi->getOperand(0)))
            return std::make_pair(base, off);
        return std::nullopt;
      }
      auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(v);
      if (!g || g->getNumIndices() != 1 || !g->getSourceElementType()->isIntegerTy(8))
        return std::nullopt;
      auto *base = llvm::dyn_cast<llvm::AllocaInst>(g->getPointerOperand());
      auto *k = llvm::dyn_cast<llvm::ConstantInt>(g->getOperand(1));
      if (!base || !k)
        return std::nullopt;
      return std::make_pair(base, k->getSExtValue());
    };
    struct Obj {
      llvm::AllocaInst *base;
      int64_t off;
      const RecordType *rec;
      std::string var;
    };
    std::vector<Obj> objs;
    std::map<std::string, unsigned> counts;
    llvm::DominatorTree dt(f);
    for (llvm::Instruction &i : llvm::instructions(f)) {
      auto *c = llvm::dyn_cast<llvm::CallInst>(&i);
      llvm::Function *callee = c ? c->getCalledFunction() : nullptr;
      if (!callee || !callee->isDeclaration())
        continue;
      auto proto = db.function(callee->getName());
      if (!proto)
        continue;
      for (unsigned a = 0; a < c->arg_size() && a < proto->params.size(); ++a) {
        const CType &t = proto->params[a].second;
        if (!t.pointer)
          continue;
        const RecordType *rec = db.recordForType(t.spelling, /*throughPointer=*/true);
        auto so = stackOffset(c->getArgOperand(a));
        if (!rec || !so || rec->fields.empty())
          continue;
        // Pass the object as an address into the stack (as a getelementptr,
        // like fixStackProvenance does for loads and stores).
        if (llvm::isa<llvm::IntToPtrInst>(c->getArgOperand(a))) {
          llvm::Value *gep = nullptr;
          for (llvm::Instruction &j : llvm::instructions(f))
            if (auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(&j))
              if (dt.dominates(g, c))
                if (auto go = stackOffset(g); go && *go == *so) {
                  gep = g;
                  break;
                }
          if (!gep) {
            llvm::IRBuilder<> b(c);
            gep = b.CreateInBoundsGEP(b.getInt8Ty(), so->first,
                                      b.getInt64(so->second));
          }
          c->setArgOperand(a, gep);
        }
        bool dup = false;
        for (const Obj &o : objs)
          dup |= o.base == so->first && o.off == so->second;
        if (dup)
          continue;
        unsigned n = counts[rec->name]++;
        objs.push_back({so->first, so->second, rec,
                        rec->name + (n ? std::to_string(n + 1) : "")});
      }
    }
    // Globals passed as struct pointers (a constant address): a named
    // external object, and constant addresses inside it as named fields.
    struct GlobalObj {
      uint64_t addr;
      const RecordType *rec;
      llvm::GlobalVariable *gv;
    };
    std::vector<GlobalObj> globals;
    auto constAddr = [](llvm::Value *v) -> std::optional<uint64_t> {
      if (auto *ce = llvm::dyn_cast<llvm::ConstantExpr>(v))
        if (ce->getOpcode() == llvm::Instruction::IntToPtr)
          if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)))
            return k->getZExtValue();
      return std::nullopt;
    };
    for (llvm::Instruction &i : llvm::instructions(f)) {
      auto *c = llvm::dyn_cast<llvm::CallInst>(&i);
      llvm::Function *callee = c ? c->getCalledFunction() : nullptr;
      if (!callee || !callee->isDeclaration())
        continue;
      auto proto = db.function(callee->getName());
      if (!proto)
        continue;
      for (unsigned a = 0; a < c->arg_size() && a < proto->params.size(); ++a) {
        const CType &t = proto->params[a].second;
        auto addr = constAddr(c->getArgOperand(a));
        const RecordType *rec =
            t.pointer && addr ? db.recordForType(t.spelling, true) : nullptr;
        if (!rec || rec->fields.empty())
          continue;
        bool dup = false;
        for (const GlobalObj &g : globals)
          dup |= g.addr == *addr;
        if (dup)
          continue;
        std::string gname = rec->name + "_" + llvm::utohexstr(*addr, true);
        llvm::GlobalVariable *gv = m.getGlobalVariable(gname);
        if (!gv)
          gv = new llvm::GlobalVariable(
              m, llvm::ArrayType::get(llvm::Type::getInt8Ty(m.getContext()), rec->size),
              false, llvm::GlobalValue::ExternalLinkage, nullptr, gname);
        {
          std::string first;
          for (const RecordField &fd : rec->fields)
            if (fd.bitOffset == 0 && !fd.name.empty())
              first = fd.name;
          gv->setMetadata("kraftwerk.struct",
                          llvm::MDNode::get(m.getContext(),
                                            {llvm::MDString::get(m.getContext(), first)}));
        }
        globals.push_back({*addr, rec, gv});
      }
    }
    for (llvm::Instruction &i : llvm::instructions(f))
      for (llvm::Use &u : i.operands()) {
        auto addr = constAddr(u.get());
        if (!addr || llvm::isa<llvm::PHINode>(i))
          continue;
        for (const GlobalObj &g : globals) {
          if (*addr < g.addr || *addr >= g.addr + g.rec->size)
            continue;
          int64_t rel = int64_t(*addr - g.addr);
          llvm::Value *r = g.gv;
          if (rel) {
            std::string field;
            for (const RecordField &fd : g.rec->fields)
              if (fd.bitOffset == rel * 8 && !fd.name.empty())
                field = fd.name;
            // An instruction, not a folded constant: it carries the name.
            llvm::Type *i8 = llvm::Type::getInt8Ty(m.getContext());
            auto *gep = llvm::GetElementPtrInst::Create(
                i8, g.gv,
                {llvm::ConstantInt::get(llvm::Type::getInt64Ty(m.getContext()), rel)},
                g.gv->getName() + "." + (field.empty() ? std::to_string(rel) : field),
                i.getIterator());
            if (!field.empty())
              gep->setMetadata("kraftwerk.struct", llvm::MDNode::get(m.getContext(), {}));
            r = gep;
          }
          u.set(r);
          ++named;
          break;
        }
      }
    if (objs.empty())
      continue;
    for (llvm::Instruction &i : llvm::instructions(f)) {
      if (!llvm::isa<llvm::GetElementPtrInst>(i))
        continue;
      auto so = stackOffset(&i);
      if (!so)
        continue;
      for (const Obj &o : objs) {
        if (o.base != so->first || so->second < o.off ||
            so->second >= o.off + int64_t(o.rec->size))
          continue;
        int64_t rel = (so->second - o.off) * 8;
        std::string field;
        for (const RecordField &fd : o.rec->fields)
          if (fd.bitOffset == rel && !fd.name.empty()) {
            field = fd.name;
            break;
          }
        // Offset 0 is also the object itself (what the call receives).
        if (rel == 0)
          i.setName(o.var);
        else if (!field.empty())
          i.setName(o.var + "." + field);
        else
          i.setName(o.var + "+" + std::to_string(rel / 8));
        // For the pseudo C: printed as the object / field by name (an object
        // carries the name of its first field, at offset 0).
        if (rel == 0) {
          std::string first;
          for (const RecordField &fd : o.rec->fields)
            if (fd.bitOffset == 0 && !fd.name.empty())
              first = fd.name;
          i.setMetadata("kraftwerk.struct",
                        llvm::MDNode::get(m.getContext(),
                                          {llvm::MDString::get(m.getContext(), first)}));
        } else if (!field.empty()) {
          i.setMetadata("kraftwerk.struct", llvm::MDNode::get(m.getContext(), {}));
        }
        ++named;
        break;
      }
    }
  }
  return named;
}

/// In the C view of a method `?f@Class@@...` whose first parameter is
/// `this`: if `target` is `load(inttoptr(load(this) + N))`, the prototype
/// of the function in slot N of Class's vftable and its name.
/// `load(load(%env) + off)` in a function with a JNIEnv parameter named
/// env: the JNI function in that table slot.
std::optional<Prototype> jniCall(llvm::CallInst *c, llvm::Value *target) {
  llvm::Function *f = c->getFunction();
  llvm::Argument *env = nullptr;
  for (llvm::Argument &a : f->args())
    if (a.getName() == "env")
      env = &a;
  if (!env)
    return std::nullopt;
  auto strip = [](llvm::Value *v) {
    while (true) {
      if (auto *ci = llvm::dyn_cast<llvm::CastInst>(v))
        v = ci->getOperand(0);
      else
        return v;
    }
  };
  // ARM interworking: blx clears bit 0 of the target (and x, ~1).
  llvm::Value *t = strip(target);
  if (auto *andi = llvm::dyn_cast<llvm::BinaryOperator>(t);
      andi && andi->getOpcode() == llvm::Instruction::And)
    if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(andi->getOperand(1));
        k && (k->getSExtValue() == -2 || k->getZExtValue() == 0xfffffffe))
      t = strip(andi->getOperand(0));
  auto *ld = llvm::dyn_cast<llvm::LoadInst>(t);
  if (!ld)
    return std::nullopt;
  unsigned pb = ld->getType()->isIntegerTy(32) ? 4 : 8;
  llvm::Value *p = strip(ld->getPointerOperand());
  int64_t off = 0;
  if (auto *add = llvm::dyn_cast<llvm::BinaryOperator>(p);
      add && add->getOpcode() == llvm::Instruction::Add)
    if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1))) {
      off = k->getSExtValue();
      p = strip(add->getOperand(0));
    }
  if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(p))
    if (gep->getNumIndices() == 1)
      if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1))) {
        off += k->getSExtValue() *
               int64_t(gep->getSourceElementType()->getPrimitiveSizeInBits() / 8 ?: 1);
        p = strip(gep->getPointerOperand());
      }
  auto *table = llvm::dyn_cast<llvm::LoadInst>(p);
  if (!table || off < 0 || off % pb)
    return std::nullopt;
  // env itself, or (i386) env reloaded from the stack slot the wrapper
  // stored it to.
  auto isEnv = [&](llvm::Value *v) {
    v = strip(v);
    if (v == env)
      return true;
    auto *reload = llvm::dyn_cast<llvm::LoadInst>(v);
    if (!reload)
      return false;
    auto addrKey = [&](llvm::Value *a) -> std::pair<llvm::Value *, int64_t> {
      a = strip(a);
      int64_t o = 0;
      if (auto *add = llvm::dyn_cast<llvm::BinaryOperator>(a);
          add && add->getOpcode() == llvm::Instruction::Add)
        if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1))) {
          o = k->getSExtValue();
          a = strip(add->getOperand(0));
        }
      return {a, o};
    };
    auto want = addrKey(reload->getPointerOperand());
    for (llvm::Instruction &i : f->getEntryBlock())
      if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&i))
        if (strip(st->getValueOperand()) == env &&
            addrKey(st->getPointerOperand()) == want)
          return true;
    return false;
  };
  if (!isEnv(table->getPointerOperand()))
    return std::nullopt;
  return service::jniFunction(unsigned(off / pb));
}

std::optional<std::pair<Prototype, std::string>>
virtualCallPrototype(llvm::CallInst *c, llvm::Value *target,
                     const BinaryImage &image, x86::Convention conv) {
  llvm::Function *f = c->getFunction();
  llvm::StringRef fname = f->getName();
  if (!fname.starts_with("?") || fname.starts_with("??") || f->arg_empty() ||
      f->getArg(0)->getName() != "this")
    return std::nullopt;
  llvm::StringRef rest = fname.drop_front(1);
  size_t at = rest.find('@'), end = rest.find("@@");
  if (at == llvm::StringRef::npos || end == llvm::StringRef::npos || at >= end)
    return std::nullopt;
  auto vft = image.symbolAddress(("??_7" + rest.slice(at + 1, end) + "@@6B@").str());
  if (!vft)
    return std::nullopt;
  auto *ld = llvm::dyn_cast<llvm::LoadInst>(target);
  if (!ld)
    return std::nullopt;
  llvm::Value *p = ld->getPointerOperand();
  if (auto *ip = llvm::dyn_cast<llvm::IntToPtrInst>(p))
    p = ip->getOperand(0);
  else
    return std::nullopt;
  int64_t off = 0;
  if (auto *add = llvm::dyn_cast<llvm::BinaryOperator>(p);
      add && add->getOpcode() == llvm::Instruction::Add)
    if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1))) {
      off = k->getSExtValue();
      p = add->getOperand(0);
    }
  auto *vptr = llvm::dyn_cast<llvm::LoadInst>(p);
  if (!vptr || off < 0 || off % 8)
    return std::nullopt;
  llvm::Value *obj = vptr->getPointerOperand();
  if (auto *ip = llvm::dyn_cast<llvm::IntToPtrInst>(obj))
    if (auto *pi = llvm::dyn_cast<llvm::PtrToIntInst>(ip->getOperand(0)))
      obj = pi->getOperand(0);
  if (obj != f->getArg(0))
    return std::nullopt;
  llvm::ArrayRef<uint8_t> b = image.bytesAt(*vft + uint64_t(off));
  if (b.size() < 8)
    return std::nullopt;
  uint64_t slotFn = llvm::support::endian::read64le(b.data());
  auto sym = image.symbolAt(slotFn);
  if (!sym)
    return std::nullopt;
  auto proto = PrototypeDB::forConvention(conv).function(*sym);
  if (!proto)
    return std::nullopt;
  return std::make_pair(*proto, proto->name);
}

/// C view: addresses computed from a pointer parameter as integers
/// (`inttoptr(ptrtoint(%p) + C)`) become `getelementptr i8, ptr %p, C`;
/// when the parameter's declared type points to a known struct, they are
/// named after its fields (`%info.dwFlags`). Returns the number rewritten.
unsigned pointerParamGEPs(llvm::Module &m, const std::string &name,
                          const std::vector<std::pair<std::string, CType>> &paramTypes,
                          x86::Convention conv) {
  llvm::Function *f = m.getFunction(name);
  if (!f || f->isDeclaration())
    return 0;
  const PrototypeDB &db = PrototypeDB::forConvention(conv);
  unsigned n = 0;
  for (llvm::Argument &a : f->args()) {
    if (!a.getType()->isPointerTy())
      continue;
    const RecordType *rec = nullptr;
    if (a.getArgNo() < paramTypes.size() && !paramTypes[a.getArgNo()].second.spelling.empty())
      rec = db.recordForType(paramTypes[a.getArgNo()].second.spelling, true);
    // Fields through the pointer: "rcx->dwFlags".
    std::string base = a.getName().str();
    auto fieldName = [&](int64_t off) -> std::string {
      if (!rec || off < 0 || off >= int64_t(rec->size))
        return "";
      for (const RecordField &fd : rec->fields)
        if (fd.bitOffset == off * 8 && !fd.name.empty())
          return base + "->" + fd.name;
      return "";
    };
    std::vector<llvm::PtrToIntInst *> casts;
    for (llvm::User *u : a.users())
      if (auto *pi = llvm::dyn_cast<llvm::PtrToIntInst>(u))
        casts.push_back(pi);
    for (llvm::PtrToIntInst *pi : casts) {
      std::vector<std::pair<llvm::IntToPtrInst *, int64_t>> sites;
      for (llvm::User *u : pi->users()) {
        if (auto *ip = llvm::dyn_cast<llvm::IntToPtrInst>(u)) {
          sites.push_back({ip, 0});
          continue;
        }
        auto *add = llvm::dyn_cast<llvm::BinaryOperator>(u);
        auto *k = add && add->getOpcode() == llvm::Instruction::Add
                      ? llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1))
                      : nullptr;
        if (!k)
          continue;
        for (llvm::User *v : add->users())
          if (auto *ip = llvm::dyn_cast<llvm::IntToPtrInst>(v))
            sites.push_back({ip, k->getSExtValue()});
      }
      for (auto [ip, off] : sites) {
        llvm::Value *r = &a;
        if (off) {
          llvm::IRBuilder<> b(ip);
          std::string fname = fieldName(off);
          r = b.CreateGEP(b.getInt8Ty(), &a, b.getInt64(off), fname);
          if (!fname.empty())
            if (auto *gi = llvm::dyn_cast<llvm::Instruction>(r))
              gi->setMetadata("kraftwerk.struct", llvm::MDNode::get(m.getContext(), {}));
        }
        ip->replaceAllUsesWith(r);
        ip->eraseFromParent();
        ++n;
      }
    }
  }
  // Integer arithmetic left without users.
  for (llvm::BasicBlock &bb : *f)
    for (llvm::Instruction &i : llvm::make_early_inc_range(llvm::reverse(bb)))
      if ((llvm::isa<llvm::PtrToIntInst>(i) || llvm::isa<llvm::BinaryOperator>(i)) &&
          i.use_empty())
        i.eraseFromParent();
  return n;
}

/// C view of tail calls to imports (`jmp [iat slot]`): the
/// `__kraftwerk_jump_indirect(target, state...)` + `unreachable` left in
/// the C function becomes a typed call of the import and a return of its
/// result (rax; an unspecified value if the import returns nothing in rax).
unsigned rewriteImportTailJumps(llvm::Module &m, x86::Convention conv,
                                const BinaryImage &image) {
  if (conv == x86::Convention::None)
    return 0;
  const unsigned kNumStateValues = convInfo(conv).arch->numValues;
  std::vector<llvm::CallInst *> jumps;
  for (llvm::Function &f : m)
    for (llvm::Instruction &i : llvm::instructions(f))
      if (auto *c = llvm::dyn_cast<llvm::CallInst>(&i))
        if (llvm::Function *callee = c->getCalledFunction())
          if (callee->getName() == "__kraftwerk_jump_indirect" &&
              c->arg_size() == kNumStateValues + 1 &&
              llvm::isa_and_nonnull<llvm::UnreachableInst>(c->getNextNode()))
            jumps.push_back(c);
  const common::ArchInfo &archI = *convInfo(conv).arch;
  std::vector<unsigned> intArgs, fpArgs;
  argRegs(conv, intArgs, fpArgs);
  auto sanitize = [](std::string n) {
    size_t bang = n.find('!');
    if (bang != std::string::npos)
      n = n.substr(bang + 1);
    for (char &c : n)
      if (!(std::isalnum((unsigned char)c) || c == '_' || c == '.'))
        c = '_';
    return n;
  };
  unsigned n = 0;
  for (llvm::CallInst *c : jumps) {
    auto *ld = llvm::dyn_cast<llvm::LoadInst>(c->getArgOperand(0));
    auto *ce = ld ? llvm::dyn_cast<llvm::ConstantExpr>(ld->getPointerOperand())
                  : nullptr;
    auto *k = ce && ce->getOpcode() == llvm::Instruction::IntToPtr
                  ? llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0))
                  : nullptr;
    auto imp = k ? image.importAt(k->getZExtValue()) : std::nullopt;
    if (!imp)
      continue;
    llvm::Instruction *unreachable = c->getNextNode();
    llvm::Function *f = c->getFunction();
    llvm::CallInst *nc = nullptr;
    if (auto proto = PrototypeDB::forConvention(conv).function(*imp)) {
      std::string targetImp = *imp;
      std::string shortName = llvm::StringRef(*imp).rsplit('!').second.str();
      if (shortName.empty())
        shortName = *imp;
      if (m.getFunction(shortName) == f)
        targetImp = "__imp_" + shortName;
      nc = typedImportCall(c, *proto, conv, targetImp);
    }
    if (!nc) {
      std::string sym = sanitize(*imp);
      if (sym.empty())
        continue;
      if (m.getFunction(sym) == f)
        sym = "__imp_" + sym;
      auto state = [&](unsigned i) { return c->getArgOperand(1 + i); };
      std::vector<llvm::Value *> args;
      std::vector<llvm::Type *> types;
      auto add = [&](llvm::Value *v) {
        args.push_back(v);
        types.push_back(v->getType());
      };
      std::vector<llvm::Value *> liveFp;
      for (unsigned r : fpArgs) {
        llvm::Value *v = state(r);
        if (llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::UndefValue>(v))
          continue;
        liveFp.push_back(v);
      }
      size_t intEnd = intArgs.size();
      if (liveFp.empty()) {
        while (intEnd > 0) {
          llvm::Value *v = state(intArgs[intEnd - 1]);
          if (llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::UndefValue>(v))
            --intEnd;
          else
            break;
        }
      }
      for (size_t j = 0; j < intEnd; ++j)
        add(state(intArgs[j]));
      for (llvm::Value *v : liveFp)
        add(v);
      llvm::IRBuilder<> cb(c);
      llvm::Type *retTy = cb.getIntNTy(8 * archI.pointerBytes);
      auto *fty = llvm::FunctionType::get(retTy, types, false);
      llvm::FunctionCallee callee = m.getOrInsertFunction(sym, fty);
      nc = cb.CreateCall(fty, callee.getCallee(), args, "ret");
      nc->setDebugLoc(c->getDebugLoc());
      c->eraseFromParent();
      if (ld && ld->use_empty())
        ld->eraseFromParent();
    }
    if (!nc)
      continue;
    nc->setTailCall();
    llvm::IRBuilder<> b(unreachable);
    llvm::Type *rt = f->getReturnType();
    if (rt->isVoidTy()) {
      b.CreateRetVoid();
    } else {
      llvm::Value *v = nullptr;
      llvm::Type *t = nc->getType();
      if (t->isPointerTy() && rt->isIntegerTy())
        v = b.CreatePtrToInt(nc, rt);
      else if (t->isIntegerTy() && rt->isIntegerTy())
        v = b.CreateZExtOrTrunc(nc, rt);
      else
        v = b.CreateFreeze(llvm::PoisonValue::get(rt));
      b.CreateRet(v);
    }
    unreachable->eraseFromParent();
    ++n;
  }
  return n;
}

/// C view of calls: `__kraftwerk_call.*(target, state...)` becomes
/// `i64|void NAME(args)` with NAME the callee's symbol, import or sub_ADDR.
/// With a complete summary the arguments are exactly the callee's (stack
/// arguments loaded from the call's stack); otherwise all argument
/// registers (vector ones only where a value is passed). Under the
/// convention the call returns rax and keeps the callee-saved registers,
/// rsp and memory; other registers become poison. Only calls whose results
/// are all read through extractvalue are rewritten.
unsigned rewriteStateCalls(llvm::Module &m, x86::Convention conv,
                           const BinaryImage &image,
                           const SummaryLookup &callees,
                           const std::function<std::string(uint64_t)> &nameOf) {
  using x86::Convention;
  ConventionInfo ci = convInfo(conv);
  const common::ArchInfo &archI = *ci.arch;
  const unsigned kNumStateValues = archI.numValues, kMemIdx = archI.memIdx,
                 kSp = archI.spIdx, kRet = ci.intRets[0],
                 kFpRet = ci.fpRets.empty() ? ~0u : ci.fpRets[0];
  const int64_t kFirstArgSlot = int64_t(archI.callPushBytes) + ci.homeSpace;
  std::vector<unsigned> intArgs, fpArgs;
  argRegs(conv, intArgs, fpArgs);
  int64_t firstArgSlot = kFirstArgSlot;
  auto sanitize = [](std::string n) {
    size_t bang = n.find('!');
    if (bang != std::string::npos)
      n = n.substr(bang + 1);
    for (char &c : n)
      if (!(std::isalnum((unsigned char)c) || c == '_' || c == '.'))
        c = '_';
    return n;
  };
  std::vector<llvm::CallInst *> calls;
  for (llvm::Function &f : m)
    for (llvm::Instruction &i : llvm::instructions(f))
      if (auto *c = llvm::dyn_cast<llvm::CallInst>(&i))
        if (llvm::Function *callee = c->getCalledFunction())
          if (callee->getName().starts_with("__kraftwerk_call.") &&
              c->arg_size() == kNumStateValues + 1)
            calls.push_back(c);
  // LLVM -O2 can sink extractvalue past a struct-typed phi or select that
  // merges multiple __kraftwerk_call results (e.g. a shared cleanup block).
  // Splitting those back into per-field phis/selects leaves each call with
  // direct extractvalue users so the loop below can rewrite it.
  llvm::SmallPtrSet<llvm::Type *, 4> stateStructTys;
  for (llvm::CallInst *c : calls)
    if (c->getType()->isStructTy())
      stateStructTys.insert(c->getType());
  auto isSingleExtract = [](llvm::User *u) {
    auto *ev = llvm::dyn_cast<llvm::ExtractValueInst>(u);
    return ev && ev->getNumIndices() == 1;
  };
  bool splitChanged = !stateStructTys.empty();
  while (splitChanged) {
    splitChanged = false;
    for (llvm::Function &f : m) {
      if (f.isDeclaration())
        continue;
      std::vector<llvm::Instruction *> work;
      for (llvm::Instruction &i : llvm::instructions(f)) {
        if (!stateStructTys.count(i.getType()))
          continue;
        if (!llvm::isa<llvm::PHINode>(&i) && !llvm::isa<llvm::SelectInst>(&i))
          continue;
        bool ok = true;
        for (llvm::User *u : i.users())
          if (!isSingleExtract(u)) {
            ok = false;
            break;
          }
        if (ok)
          work.push_back(&i);
      }
      for (llvm::Instruction *inst : work) {
        if (inst->use_empty()) {
          inst->eraseFromParent();
          splitChanged = true;
          continue;
        }
        std::map<unsigned, std::vector<llvm::ExtractValueInst *>> byIdx;
        for (llvm::User *u : inst->users()) {
          auto *ev = llvm::cast<llvm::ExtractValueInst>(u);
          byIdx[ev->getIndices()[0]].push_back(ev);
        }
        if (auto *phi = llvm::dyn_cast<llvm::PHINode>(inst)) {
          bool canPlace = true;
          for (unsigned j = 0; j < phi->getNumIncomingValues(); ++j)
            if (llvm::isa<llvm::CatchSwitchInst>(
                    phi->getIncomingBlock(j)->getTerminator()))
              canPlace = false;
          if (!canPlace)
            continue;
          for (auto &[idx, evs] : byIdx) {
            llvm::Type *elemTy = evs[0]->getType();
            auto *nphi = llvm::PHINode::Create(
                elemTy, phi->getNumIncomingValues(), "", phi->getIterator());
            std::map<std::pair<llvm::BasicBlock *, llvm::Value *>,
                     llvm::Value *>
                edgeVal;
            for (unsigned j = 0; j < phi->getNumIncomingValues(); ++j) {
              llvm::Value *iv = phi->getIncomingValue(j);
              llvm::BasicBlock *ib = phi->getIncomingBlock(j);
              llvm::Value *&cached = edgeVal[{ib, iv}];
              if (!cached) {
                if (iv == phi)
                  cached = nphi;
                else if (llvm::isa<llvm::PoisonValue>(iv))
                  cached = llvm::PoisonValue::get(elemTy);
                else if (llvm::isa<llvm::UndefValue>(iv))
                  cached = llvm::UndefValue::get(elemTy);
                else
                  cached = llvm::ExtractValueInst::Create(
                      iv, {idx}, "", ib->getTerminator()->getIterator());
              }
              nphi->addIncoming(cached, ib);
            }
            for (llvm::ExtractValueInst *ev : evs) {
              ev->replaceAllUsesWith(nphi);
              ev->eraseFromParent();
            }
          }
          phi->eraseFromParent();
          splitChanged = true;
        } else if (auto *sel = llvm::dyn_cast<llvm::SelectInst>(inst)) {
          llvm::IRBuilder<> b(sel);
          for (auto &[idx, evs] : byIdx) {
            llvm::Value *tv = b.CreateExtractValue(sel->getTrueValue(), {idx});
            llvm::Value *fv = b.CreateExtractValue(sel->getFalseValue(), {idx});
            llvm::Value *nsel = b.CreateSelect(sel->getCondition(), tv, fv);
            for (llvm::ExtractValueInst *ev : evs) {
              ev->replaceAllUsesWith(nsel);
              ev->eraseFromParent();
            }
          }
          sel->eraseFromParent();
          splitChanged = true;
        }
      }
    }
  }
  unsigned rewritten = 0;
  llvm::LLVMContext &ctx = m.getContext();
  for (llvm::CallInst *c : calls) {
    bool ok = c->getType()->isStructTy();
    for (llvm::User *u : c->users())
      ok = ok && llvm::isa<llvm::ExtractValueInst>(u) &&
           llvm::cast<llvm::ExtractValueInst>(u)->getNumIndices() == 1;
    if (!ok)
      continue;
    llvm::Value *target = c->getArgOperand(0);
    auto state = [&](unsigned i) { return c->getArgOperand(1 + i); };
    std::string name;
    std::optional<CallSummary> s;
    if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(target)) {
      uint64_t a = k->getZExtValue();
      std::string user = nameOf ? nameOf(a) : std::string();
      // A function with a prototype of its own (C++ mangling, or a C name
      // the headers declare): a typed call under its symbol (or the user's
      // name for it).
      if (conv != Convention::None)
        if (auto own = ownPrototype(image, a, conv)) {
          std::string sym = *image.symbolAt(a);
          // The user's name if they gave one, else the readable qualified
          // name ("QMutex::lock").
          std::string callName = !user.empty() && user != sym ? sanitize(user)
                                 : !own->name.empty()          ? own->name
                                                               : sym;
          if (typedImportCall(c, *own, conv, callName, nullptr, sym)) {
            ++rewritten;
            continue;
          }
        }
      if (!user.empty())
        name = sanitize(user);
      else if (auto sym = image.symbolAt(a))
        name = sanitize(*sym);
      else
        name = "sub_" + llvm::utohexstr(a, true);
      if (callees)
        s = callees(a);
    } else if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(
                   llvm::isa<llvm::ZExtInst>(target)
                       ? llvm::cast<llvm::ZExtInst>(target)->getOperand(0)
                       : target)) {
      // call [slot]: an import (i386: the 32-bit slot widened).
      llvm::Value *p = ld->getPointerOperand();
      bool win32 = archI.arch == common::Arch::X86_32 && image.isPE();
      if (auto *ce = llvm::dyn_cast<llvm::ConstantExpr>(p))
        if (ce->getOpcode() == llvm::Instruction::IntToPtr)
          if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(ce->getOperand(0)))
            if (auto imp = image.importAt(k->getZExtValue())) {
              name = sanitize(*imp);
              s = importSummary(*imp, conv, win32);
              if (conv != Convention::None)
                if (auto proto = PrototypeDB::forConvention(
                                     win32 ? Convention::Win64 : conv)
                                     .function(*imp))
                  if (typedImportCall(c, *proto, conv,
                                      proto->source.find("mangling") != std::string::npos
                                          ? proto->name
                                          : std::string(*imp),
                                      nullptr,
                                      llvm::StringRef(*imp).rsplit('!').second)) {
                    ++rewritten;
                    continue;
                  }
            }
    }
    // A call through the JNI function table (`(*env)->Fn(env, ...)`:
    // load(load(%env) + slot * pointer size)) in a JNI function.
    if (name.empty() && conv != Convention::None)
      if (auto jc = jniCall(c, target)) {
        if (llvm::CallInst *nc = typedImportCall(c, *jc, conv, "", target)) {
          if (auto *ti = llvm::dyn_cast<llvm::Instruction>(nc->getCalledOperand()))
            ti->setName("env->" + jc->name);
          ++rewritten;
          continue;
        }
      }
    // A virtual call on `this` in a method (`load(load(%this) + N)`): typed
    // with the prototype of the function in that slot of the class's
    // vftable (overrides share it), still called through the pointer.
    if (name.empty() && conv != Convention::None)
      if (auto vc = virtualCallPrototype(c, target, image, conv)) {
        if (llvm::CallInst *nc =
                typedImportCall(c, vc->first, conv, "", target)) {
          if (auto *ti = llvm::dyn_cast<llvm::Instruction>(nc->getCalledOperand()))
            ti->setName("vfn." + vc->second);
          ++rewritten;
          continue;
        }
      }
    if (s && !s->complete)
      s.reset();
    llvm::IRBuilder<> b(c);
    std::vector<llvm::Value *> args;
    std::vector<llvm::Type *> types;
    auto add = [&](llvm::Value *v) {
      args.push_back(v);
      types.push_back(v->getType());
    };
    if (s) {
      for (unsigned j = 0; j < s->intArgs && j < intArgs.size(); ++j)
        add(state(intArgs[j]));
      for (unsigned j = 0; j < s->fpArgs && j < fpArgs.size(); ++j)
        add(state(fpArgs[j]));
      // Stack arguments: the callee's entry rsp is the call's rsp.
      for (unsigned j = 0; j < s->stackArgs; ++j) {
        llvm::Value *at = b.CreateAdd(
            state(kSp), b.getInt64(firstArgSlot + archI.pointerBytes * j));
        add(b.CreateLoad(b.getIntNTy(8 * archI.pointerBytes),
                         b.CreateIntToPtr(at, b.getPtrTy()),
                         "stack_arg" + std::to_string(j + 1)));
      }
    } else {
      std::vector<llvm::Value *> liveFp;
      for (unsigned r : fpArgs) {
        llvm::Value *v = state(r);
        if (llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::UndefValue>(v))
          continue;
        liveFp.push_back(v);
      }
      size_t intEnd = intArgs.size();
      if (liveFp.empty()) {
        while (intEnd > 0) {
          llvm::Value *v = state(intArgs[intEnd - 1]);
          if (llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::UndefValue>(v))
            --intEnd;
          else
            break;
        }
      }
      for (size_t j = 0; j < intEnd; ++j)
        add(state(intArgs[j]));
      for (llvm::Value *v : liveFp)
        add(v);
    }
    std::vector<llvm::ExtractValueInst *> uses;
    bool usesIntRet = false, usesFpRet = false;
    unsigned inferredFpBits = 0;
    for (llvm::User *u : c->users()) {
      auto *ev = llvm::cast<llvm::ExtractValueInst>(u);
      uses.push_back(ev);
      if (ev->use_empty())
        continue;
      unsigned idx = ev->getIndices()[0];
      if (idx == kRet)
        usesIntRet = true;
      else if (idx == kFpRet) {
        usesFpRet = true;
        // Infer float (32), double (64), or vector (128) return width from how
        // the caller slices the FP return register.
        unsigned maxBits = 0;
        for (llvm::User *eu : ev->users()) {
          if (auto *tr = llvm::dyn_cast<llvm::TruncInst>(eu))
            maxBits = std::max(maxBits, tr->getType()->getIntegerBitWidth());
          else if (auto *bc = llvm::dyn_cast<llvm::BitCastInst>(eu))
            maxBits = std::max(
                maxBits,
                unsigned(bc->getType()->getPrimitiveSizeInBits().getFixedValue()));
          else
            maxBits = std::max(maxBits, ev->getType()->getIntegerBitWidth());
        }
        inferredFpBits = std::max(inferredFpBits, maxBits);
      }
    }
    bool returns = !s || s->returnsRax;
    bool pair = s && s->returnsRax && s->returnsPair && ci.intRets.size() > 1;
    unsigned fpRet = s && !s->returnsRax ? s->returnsFP : 0;
    if (!s && !usesIntRet && usesFpRet && kFpRet != ~0u) {
      returns = false;
      fpRet = (inferredFpBits == 32 || inferredFpBits == 64 ||
               inferredFpBits == 80 || inferredFpBits == 128)
                  ? inferredFpBits
                  : 64;
    }
    llvm::Type *retTy = returns ? b.getIntNTy(pair ? 64 : 8 * archI.pointerBytes)
                        : fpRet == 128 ? llvm::Type::getInt128Ty(ctx)
                        : fpRet == 80  ? llvm::Type::getX86_FP80Ty(ctx)
                        : fpRet == 64  ? llvm::Type::getDoubleTy(ctx)
                        : fpRet == 32  ? llvm::Type::getFloatTy(ctx)
                                       : llvm::Type::getVoidTy(ctx);
    auto *fty = llvm::FunctionType::get(retTy, types, false);
    llvm::CallInst *nc;
    if (!name.empty()) {
      llvm::FunctionCallee callee = m.getOrInsertFunction(name, fty);
      nc = b.CreateCall(fty, callee.getCallee(), args,
                        retTy->isVoidTy() ? "" : "ret");
    } else {
      llvm::Value *fp = b.CreateIntToPtr(target, b.getPtrTy());
      nc = b.CreateCall(fty, fp, args, retTy->isVoidTy() ? "" : "ret");
    }
    nc->setDebugLoc(c->getDebugLoc());
    llvm::Value *xmm0 = nullptr; // the FP result bits (xmm0, d0)
    if (fpRet)
      xmm0 = retTy->isIntegerTy()
                 ? static_cast<llvm::Value *>(nc)
                 : b.CreateBitCast(nc, b.getIntNTy(fpRet));
    for (llvm::ExtractValueInst *ev : uses) {
      unsigned i = ev->getIndices()[0];
      llvm::Value *r;
      if (i == kRet && returns && pair)
        r = b.CreateAnd(nc, 0xffffffffull);
      else if (pair && i == ci.intRets[1])
        r = b.CreateLShr(nc, 32);
      else if (i == kRet && returns)
        r = nc->getType() == ev->getType()
                ? static_cast<llvm::Value *>(nc)
                : b.CreateZExt(nc, ev->getType()); // i386: eax in rax
      else if (i == kFpRet && xmm0)
        r = ev->getType()->getIntegerBitWidth() > fpRet
                ? b.CreateZExt(xmm0, ev->getType())
                : xmm0;
      else if (ci.calleeSaved.test(i) || i == kSp || i == kMemIdx)
        r = state(i);
      else if (ci.calleeSavedLow64.test(i) && ev->getType()->isIntegerTy(128))
        r = b.CreateZExt(b.CreateTrunc(state(i), b.getInt64Ty()), ev->getType());
      else if (!s && !ev->use_empty())
        r = b.CreateFreeze(llvm::PoisonValue::get(ev->getType()));
      else
        r = llvm::PoisonValue::get(ev->getType());
      if (r->getType() != ev->getType())
        r = llvm::PoisonValue::get(ev->getType());
      ev->replaceAllUsesWith(r);
      ev->eraseFromParent();
    }
    c->eraseFromParent();
    ++rewritten;
  }
  return rewritten;
}


/// Eliminates dead stores into the synthetic C-view `stack` alloca when its
/// address only escapes through arithmetic-only `ptrtoint` hashing (e.g.
/// obfuscated anti-tamper stack entropy mixed into globals via xor/mul) and
/// never as a dereferenceable pointer.
unsigned eliminateDeadStackStores(llvm::Module &m) {
  unsigned erased = 0;
  const llvm::DataLayout &dl = m.getDataLayout();
  for (llvm::Function &f : m) {
    if (f.isDeclaration())
      continue;
    for (llvm::Instruction &i : f.getEntryBlock()) {
      auto *alloca = llvm::dyn_cast<llvm::AllocaInst>(&i);
      if (!alloca || alloca->getName() != "stack")
        continue;
      bool pointerEscapes = false;
      struct Range {
        int64_t lo, hi;
      };
      std::vector<Range> reads;
      std::vector<std::pair<llvm::StoreInst *, Range>> writes;

      // Verify any ptrtoint(stack) is strictly mixed by non-pointer integer
      // arithmetic (xor/mul) before any store, and never reaches inttoptr or
      // a call argument.
      auto checkPtrToInt = [&](llvm::PtrToIntInst *pi) -> bool {
        llvm::SmallVector<std::pair<llvm::Value *, bool>, 16> work{{pi, false}};
        llvm::DenseSet<llvm::Value *> seen;
        while (!work.empty()) {
          auto [v, mixed] = work.pop_back_val();
          if (!seen.insert(v).second)
            continue;
          for (llvm::User *u : v->users()) {
            if (llvm::isa<llvm::IntToPtrInst, llvm::CallBase>(u))
              return false;
            if (auto *st = llvm::dyn_cast<llvm::StoreInst>(u)) {
              // Only allow storing an already-hashed (xor/mul) value into a
              // non-stack address, never the raw pointer or pointer + const.
              if (st->getPointerOperand() == v || !mixed)
                return false;
              continue;
            }
            if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(u)) {
              bool nextMixed = mixed ||
                               bo->getOpcode() == llvm::Instruction::Xor ||
                               bo->getOpcode() == llvm::Instruction::Mul;
              work.push_back({bo, nextMixed});
              continue;
            }
            if (llvm::isa<llvm::TruncInst, llvm::ZExtInst, llvm::SExtInst,
                          llvm::ICmpInst, llvm::SelectInst, llvm::PHINode>(u)) {
              work.push_back({u, mixed});
              continue;
            }
            return false;
          }
        }
        return true;
      };

      for (llvm::User *u : alloca->users()) {
        if (auto *pi = llvm::dyn_cast<llvm::PtrToIntInst>(u)) {
          if (!checkPtrToInt(pi)) {
            pointerEscapes = true;
            break;
          }
          continue;
        }
        if (auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(u)) {
          llvm::APInt off(64, 0);
          if (!g->accumulateConstantOffset(dl, off)) {
            pointerEscapes = true;
            break;
          }
          int64_t baseOff = off.getSExtValue();
          for (llvm::User *gu : g->users()) {
            if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(gu)) {
              int64_t sz = int64_t(dl.getTypeStoreSize(ld->getType()));
              reads.push_back({baseOff, baseOff + sz});
            } else if (auto *st = llvm::dyn_cast<llvm::StoreInst>(gu);
                       st && st->getPointerOperand() == g) {
              int64_t sz =
                  int64_t(dl.getTypeStoreSize(st->getValueOperand()->getType()));
              writes.push_back({st, {baseOff, baseOff + sz}});
            } else {
              pointerEscapes = true;
              break;
            }
          }
          if (pointerEscapes)
            break;
          continue;
        }
        if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(u)) {
          int64_t sz = int64_t(dl.getTypeStoreSize(ld->getType()));
          reads.push_back({0, sz});
          continue;
        }
        if (auto *st = llvm::dyn_cast<llvm::StoreInst>(u);
            st && st->getPointerOperand() == alloca) {
          int64_t sz =
              int64_t(dl.getTypeStoreSize(st->getValueOperand()->getType()));
          writes.push_back({st, {0, sz}});
          continue;
        }
        pointerEscapes = true;
        break;
      }
      if (pointerEscapes)
        continue;
      for (auto &[st, wr] : writes) {
        bool readOverlap = false;
        for (const Range &rd : reads)
          if (wr.lo < rd.hi && rd.lo < wr.hi) {
            readOverlap = true;
            break;
          }
        if (!readOverlap) {
          llvm::Value *ptr = st->getPointerOperand();
          st->eraseFromParent();
          if (auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr);
              g && g->use_empty())
            g->eraseFromParent();
          ++erased;
        }
      }
    }
  }
  return erased;
}

/// After LLVM -O2 collapses phi nodes from rewritten state calls into poison,
/// trim trailing poison/undef arguments from calls to unsummarized `sub_*`
/// helpers (e.g. `sub_1003e6a20(*x0, poison, ...)` -> `sub_1003e6a20(*x0)`).
unsigned trimTrailingUndefSubCalls(llvm::Module &m) {
  unsigned trimmed = 0;
  std::vector<llvm::CallInst *> work;
  for (llvm::Function &f : m)
    for (llvm::Instruction &i : llvm::instructions(f))
      if (auto *c = llvm::dyn_cast<llvm::CallInst>(&i))
        if (llvm::Function *callee = c->getCalledFunction())
          if (callee->isDeclaration() &&
              callee->getName().starts_with("sub_") && c->arg_size() > 0) {
            llvm::Value *last = c->getArgOperand(c->arg_size() - 1);
            if (llvm::isa<llvm::PoisonValue>(last) ||
                llvm::isa<llvm::UndefValue>(last))
              work.push_back(c);
          }
  for (llvm::CallInst *c : work) {
    unsigned n = c->arg_size();
    while (n > 0) {
      llvm::Value *v = c->getArgOperand(n - 1);
      if (llvm::isa<llvm::PoisonValue>(v) || llvm::isa<llvm::UndefValue>(v))
        --n;
      else
        break;
    }
    if (n == c->arg_size())
      continue;
    std::vector<llvm::Value *> args;
    std::vector<llvm::Type *> tys;
    for (unsigned j = 0; j < n; ++j) {
      args.push_back(c->getArgOperand(j));
      tys.push_back(c->getArgOperand(j)->getType());
    }
    auto *fty = llvm::FunctionType::get(c->getType(), tys, false);
    llvm::IRBuilder<> b(c);
    auto *nc = b.CreateCall(fty, c->getCalledOperand(), args, c->getName());
    nc->setTailCallKind(c->getTailCallKind());
    nc->setDebugLoc(c->getDebugLoc());
    c->replaceAllUsesWith(nc);
    c->eraseFromParent();
    ++trimmed;
  }
  return trimmed;
}

/// Removes parameters of the C-view function `name` that the optimized
/// code no longer uses (inputs an obfuscation read and cancelled out).
/// Returns the remaining parameter names, or nullopt if nothing changed.
std::optional<std::vector<std::string>> dropUnusedParams(llvm::Module &m,
                                                         const std::string &name) {
  llvm::Function *f = m.getFunction(name);
  if (!f || f->isDeclaration())
    return std::nullopt;
  // Bail out if the function's address is taken (non-call use or mismatched arity).
  llvm::SmallVector<llvm::CallInst *> selfCalls;
  for (llvm::Use &u : f->uses()) {
    auto *ci = llvm::dyn_cast<llvm::CallInst>(u.getUser());
    if (!ci || ci->getCalledOperand() != f || ci->arg_size() != f->arg_size())
      return std::nullopt;
    selfCalls.push_back(ci);
  }
  std::vector<unsigned> keep;
  for (llvm::Argument &a : f->args())
    if (!a.use_empty())
      keep.push_back(a.getArgNo());
  if (keep.size() == f->arg_size())
    return std::nullopt;
  std::vector<llvm::Type *> types;
  for (unsigned i : keep)
    types.push_back(f->getArg(i)->getType());
  auto *nf = llvm::Function::Create(
      llvm::FunctionType::get(f->getReturnType(), types, false),
      f->getLinkage(), "", &m);
  nf->copyAttributesFrom(f);
  nf->setAttributes(llvm::AttributeList());
  nf->setSubprogram(f->getSubprogram());
  f->setSubprogram(nullptr);
  nf->splice(nf->begin(), f);
  std::vector<std::string> names;
  for (unsigned j = 0; j < keep.size(); ++j) {
    llvm::Argument *old = f->getArg(keep[j]);
    nf->getArg(j)->setName(old->getName());
    names.push_back(old->getName().str());
    old->replaceAllUsesWith(nf->getArg(j));
  }
  for (llvm::CallInst *ci : selfCalls) {
    llvm::SmallVector<llvm::Value *> newArgs;
    for (unsigned i : keep)
      newArgs.push_back(ci->getArgOperand(i));
    auto *nc = llvm::CallInst::Create(nf, newArgs, ci->getName(), ci->getIterator());
    nc->setTailCallKind(ci->getTailCallKind());
    nc->setDebugLoc(ci->getDebugLoc());
    ci->replaceAllUsesWith(nc);
    ci->eraseFromParent();
  }
  f->eraseFromParent();
  nf->setName(name);
  return names;
}


/// C view: vector-register parameters the function only reads as a float
/// or double (`bitcast (trunc i128 %xmm0 to i64) to double`) become float
/// or double parameters. Returns how many were retyped.
unsigned retypeFPParams(llvm::Module &m, const std::string &name) {
  llvm::Function *f = m.getFunction(name);
  if (!f || f->isDeclaration())
    return 0;
  // Per argument: the bitcasts that give its float value (all uses).
  std::vector<llvm::Type *> types;
  std::vector<std::vector<llvm::Instruction *>> casts(f->arg_size());
  unsigned changed = 0;
  for (llvm::Argument &a : f->args()) {
    llvm::Type *nt = a.getType();
    if (a.getType()->isIntegerTy(128) && !a.use_empty()) {
      llvm::Type *fpTy = nullptr;
      bool ok = true;
      std::vector<llvm::Instruction *> found;
      for (llvm::User *u : a.users()) {
        auto *tr = llvm::dyn_cast<llvm::TruncInst>(u);
        unsigned bits = tr ? tr->getType()->getIntegerBitWidth() : 0;
        ok &= bits == 32 || bits == 64;
        if (!ok)
          break;
        for (llvm::User *v : tr->users()) {
          auto *bc = llvm::dyn_cast<llvm::BitCastInst>(v);
          llvm::Type *t = bc ? bc->getType() : nullptr;
          ok &= t && t->isFloatingPointTy() && (!fpTy || fpTy == t);
          if (!ok)
            break;
          fpTy = t;
          found.push_back(bc);
        }
        if (!ok)
          break;
      }
      // One float type, read at its own width (a float parameter read as
      // double would be a different value).
      if (ok && fpTy && !found.empty()) {
        nt = fpTy;
        casts[a.getArgNo()] = std::move(found);
        ++changed;
      }
    }
    types.push_back(nt);
  }
  if (!changed)
    return 0;
  auto *nf = llvm::Function::Create(
      llvm::FunctionType::get(f->getReturnType(), types, false),
      f->getLinkage(), "", &m);
  nf->copyAttributesFrom(f);
  nf->setAttributes(llvm::AttributeList());
  nf->setSubprogram(f->getSubprogram());
  f->setSubprogram(nullptr);
  nf->splice(nf->begin(), f);
  for (llvm::Argument &a : f->args()) {
    llvm::Argument *na = nf->getArg(a.getArgNo());
    na->setName(a.getName());
    if (!casts[a.getArgNo()].empty()) {
      for (llvm::Instruction *bc : casts[a.getArgNo()])
        bc->replaceAllUsesWith(na);
      for (llvm::Instruction *bc : casts[a.getArgNo()]) {
        llvm::Instruction *tr = llvm::cast<llvm::Instruction>(bc->getOperand(0));
        bc->eraseFromParent();
        if (tr->use_empty())
          tr->eraseFromParent();
      }
    } else {
      a.replaceAllUsesWith(na);
    }
  }
  f->eraseFromParent();
  nf->setName(name);
  return changed;
}

} // namespace

void service::initializeLiftPipeline() {
  static std::once_flag once;
  std::call_once(once, [] {
    // Studio emits x86-64 assembly regardless of the host or input architecture.
    LLVMInitializeX86TargetInfo();
    LLVMInitializeX86Target();
    LLVMInitializeX86TargetMC();
    LLVMInitializeX86AsmPrinter();
    LLVMInitializeX86AsmParser();
  });
}

/// Lift (with resolution if asked) and the simplification pipeline of the
/// mach view. Errors go to `res.error`.
bool liftAndSimplify(ModuleOp module, const BinaryImage &image,
                     const LiftRequest &req,
                     std::optional<x86::Convention> conv,
                     const std::string &name, LiftResult &res,
                     const std::string &diagText) {
  x86::LiftOptions opts;
  opts.stubUntranslatable = true;
  if (image.arch() != BinaryImage::Arch::X86_64 &&
      image.arch() != BinaryImage::Arch::X86_32 && !req.resolve) {
    if (failed(x86::liftForImage(module, image, req.addr, name, opts))) {
      res.error = diagText.empty() ? "lifting failed" : diagText;
      return false;
    }
  } else if (req.resolve) { // either architecture
    x86::ResolveOptions ro;
    ro.maxIterations = req.resolveIterations;
    ro.cancel = req.cancel;
    if (conv)
      ro.stack.convention = *conv;
    // System V i386: 16-byte aligned at calls (entry esp = 12 mod 16).
    if (image.arch() == BinaryImage::Arch::X86_32 && !image.isPE()) {
      ro.stack.entryAlign = 16;
      ro.stack.entryBias = 12;
    }
    if (image.arch() == BinaryImage::Arch::X86_32)
      ro.stack.callPops = importCallPops(image);
#ifdef KRAFTWERK_HAVE_SIMBA
    if (req.mba) {
      ro.proveCondition = mba::proveConstantCondition;
      ro.proveConstantValue = mba::proveConstantValue;
      ro.mbaPass = [] { return mba::createSimplifyMBAPass({}); };
      ro.stack.proveStackOffset = mba::proveStackOffset;
      ro.proveConditionUnder = mba::proveConditionUnderCode;
    }
#endif
    if (failed(x86::liftFunctionResolved(module, image, req.addr, name, opts,
                                         ro, &res.stats))) {
      res.error = diagText.empty() ? "lifting failed" : diagText;
      return false;
    }
  } else if (failed(x86::liftFunction(module, image, req.addr, name, opts))) {
    res.error = diagText.empty() ? "lifting failed" : diagText;
    return false;
  }
  if (req.devirtualize) {
    // The function, evaluated through the interpreter it runs.
    func::FuncOp fn = module.lookupSymbol<func::FuncOp>(name);
    vm::DevirtualizeOptions dvo;
    dvo.resolve.maxIterations = req.resolveIterations;
    dvo.resolve.cancel = req.cancel;
    if (conv)
      dvo.resolve.stack.convention = *conv;
#ifdef KRAFTWERK_HAVE_SIMBA
    if (req.mba)
      dvo.resolve.proveCondition = mba::proveConstantCondition;
#endif
    vm::DevirtualizeStats dvs;
    if (fn && succeeded(vm::devirtualize(fn, image, dvo, dvs))) {
      res.diagnostics.push_back(
          {0, "note",
           llvm::formatv("devirtualized: {0} virtual instructions in {1} "
                         "interpreter run(s), {2} callee(s) evaluated, {3} "
                         "operations",
                         dvs.insns, dvs.interpreters, dvs.callees,
                         dvs.evaluated)
               .str()});
      if (!dvs.assumptions.empty())
        res.diagnostics.push_back(
            {0, "note",
             "devirtualized assuming writable memory held its initial value "
             "at entry: " +
                 llvm::join(vm::assumedRanges(dvs), ", ")});
      if (!dvs.envAssumptions.empty())
        res.diagnostics.push_back(
            {0, "note",
             "devirtualized assuming environment: " +
                 llvm::join(dvs.envAssumptions, ", ")});
    } else
      res.diagnostics.push_back(
          {0, "note", "not devirtualized: " +
                          (fn ? dvs.failure : std::string("no function"))});
  }
  if (req.cancel && req.cancel->load()) {
    res.error = "cancelled";
    return false;
  }

  {
    std::set<uint64_t> addrs;
    module->walk([&](Operation *op) {
      if (auto a = addrOfLoc(op->getLoc()))
        addrs.insert(*a);
    });
    res.instructions = addrs.size();
  }

#ifdef KRAFTWERK_HAVE_SIMBA
  mba::SimplifyStats mbaPassStats;
#endif
  PassManager pm(module.getContext());
  bool cleanup = req.optimize || conv || req.mba;
  if (cleanup) {
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addNestedPass<func::FuncOp>(x86::createFoldImageLoadsPass(image));
  }
  if (conv && *conv != x86::Convention::None) {
    x86::PromoteStackOptions po;
    po.convention = *conv;
    po.stackArgBytes = 64;
    if (image.arch() == BinaryImage::Arch::X86_32 && !image.isPE()) {
      po.entryAlign = 16;
      po.entryBias = 12;
    }
    if (image.arch() == BinaryImage::Arch::X86_32)
      po.callPops = importCallPops(image);
#ifdef KRAFTWERK_HAVE_SIMBA
    if (req.mba)
      po.proveStackOffset = mba::proveStackOffset;
#endif
    x86::addAbiPipeline(pm, po);
  } else if (req.optimize || req.mba) {
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    pm.addPass(createCanonicalizerPass());
  }
  if (req.mba) {
#ifdef KRAFTWERK_HAVE_SIMBA
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    res.mba.ran = true;
    pm.addNestedPass<func::FuncOp>(mba::createSimplifyMBAPass({}, &mbaPassStats));
#else
    res.diagnostics.push_back(
        {0, "note", "MBA simplification needs a build with SiMBA"});
#endif
  }
  std::map<uint64_t, std::pair<unsigned, uint64_t>> pureConstants;
  if (cleanup) {
    pm.addNestedPass<func::FuncOp>(x86::createFoldImageLoadsPass(image));
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    if (req.vectorize)
      pm.addPass(createMachVectorize());
    for (int r = 0; r < 3; ++r) {
      if ((req.mba || req.resolve) && r < 2) {
        x86::PureCallFoldOptions pco;
        if (conv)
          pco.convention = *conv;
        pco.onlyThunkDispatchers = !req.mba;
#ifdef KRAFTWERK_HAVE_SIMBA
        if (req.mba) {
          pco.mbaPass = [] { return mba::createSimplifyMBAPass({}); };
          pco.proveConstantValue = mba::proveConstantValue;
        }
#endif
        pco.detectedConstants = &pureConstants;
        pm.addNestedPass<func::FuncOp>(x86::createFoldPureCallsPass(image, pco));
      }
      pm.addPass(createCanonicalizerPass());
      pm.addPass(createCSEPass());
      pm.addNestedPass<func::FuncOp>(x86::createFoldImageLoadsPass(image));
    }
    if ((req.resolve || req.mba) && conv) {
      x86::PromoteStackOptions po;
      po.convention = *conv;
      pm.addNestedPass<func::FuncOp>(x86::createPromoteStackPass(po));
    }
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
  }
  {
    if (failed(pm.run(module))) {
      res.error = diagText.empty() ? "the pass pipeline failed" : diagText;
      return false;
    }
  }
  for (const auto &[addr, info] : pureConstants)
    res.diagnostics.push_back(
        {addr, "note",
         llvm::formatv("mba: constant-returning pure callee {0:x} -> {1:x} (i{2})",
                       addr, info.second, info.first)
             .str()});
#ifdef KRAFTWERK_HAVE_SIMBA
  res.mba.candidates = mbaPassStats.candidates;
  res.mba.simplified = mbaPassStats.simplified;
  res.mba.rejected = mbaPassStats.rejected;
#endif

  return true;
}

LiftResult service::runLift(const BinaryImage &image, const LiftRequest &req) {
  BinaryImage::ScopedSnapshot snapScope(req.snapshot);
  initializeLiftPipeline();
  auto t0 = std::chrono::steady_clock::now();
  LiftResult res;
  auto finish = [&]() -> LiftResult & {
    res.seconds = std::chrono::duration<double>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
    return res;
  };

  MLIRContext ctx(MLIRContext::Threading::DISABLED);
  ctx.loadDialect<mach::MachDialect, arith::ArithDialect, math::MathDialect,
                  cf::ControlFlowDialect, func::FuncDialect,
                  LLVM::LLVMDialect>();
  registerBuiltinDialectTranslation(ctx);
  registerLLVMDialectTranslation(ctx);

  std::string diagText;
  ScopedDiagnosticHandler handler(&ctx, [&](Diagnostic &d) {
    LiftDiagnostic ld;
    ld.addr = addrOfLoc(d.getLocation()).value_or(0);
    ld.kind = d.getSeverity() == DiagnosticSeverity::Error ? "error" : "note";
    ld.message = d.str();
    res.diagnostics.push_back(ld);
    if (d.getSeverity() == DiagnosticSeverity::Error) {
      if (!diagText.empty())
        diagText += "\n";
      diagText += d.str();
    }
    return success();
  });

  OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(&ctx));
  std::string name =
      req.name.empty() ? "sub_" + llvm::utohexstr(req.addr, true) : req.name;

  std::optional<x86::Convention> conv;
  if (!req.abi.empty()) {
    conv = common::parseConvention(req.abi);
    if (!conv) {
      res.error = "unknown calling convention '" + req.abi + "'";
      return finish();
    }
    common::Arch ia = image.arch() == BinaryImage::Arch::AArch64
                          ? common::Arch::AArch64
                      : image.arch() == BinaryImage::Arch::ARM
                          ? common::Arch::ARM
                      : image.arch() == BinaryImage::Arch::X86_32
                          ? common::Arch::X86_32
                          : common::Arch::X86_64;
    if (auto ca = common::conventionArch(*conv); ca && *ca != ia) {
      res.error = "calling convention '" + req.abi + "' does not belong to " +
                  common::archInfo(ia).name.str() + " code";
      return finish();
    }
  }
  if (!liftAndSimplify(*module, image, req, conv, name, res, diagText))
    return finish();

  // Diagnostics: what is left as jumps out of the lifted code.
  module->walk([&](mach::JumpIndirectOp j) {
    Block *pred = j->getBlock()->getSinglePredecessor();
    if (pred && isa<cf::SwitchOp>(pred->getTerminator()))
      return; // default of a resolved switch
    uint64_t at = addrOfLoc(j->getLoc()).value_or(0);
    if (auto imp = j->getAttrOfType<StringAttr>("kraftwerk.import")) {
      res.diagnostics.push_back({at, "import", imp.getValue().str()});
      return;
    }
    IntegerAttr k;
    if (matchPattern(j.getTarget(), m_Constant(&k))) {
      res.diagnostics.push_back(
          {at, "stub",
           llvm::formatv("continues at {0:x} (not lifted: untaken side, "
                         "unmapped or no semantics)",
                         k.getValue().getZExtValue())
               .str()});
      return;
    }
    res.diagnostics.push_back(
        {at, "unresolved", "target " + shapeOf(j.getTarget(), 3)});
  });
  module->walk([&](Operation *) { ++res.ops; });

  res.mach = printMach(*module);
  if (req.inspectMach)
    req.inspectMach(module->getOperation());

  if (!(req.wantLLVM || req.wantLLVMOpt || req.wantAsm)) {
    res.ok = true;
    return finish();
  }

  uint64_t base = image.segments().empty()
                      ? 0
                      : image.segments().front().addr & ~0xFFFFull;
  std::optional<CSignature> csig;
  if (req.returnRax) {
    if (!conv || *conv == x86::Convention::None)
      res.diagnostics.push_back(
          {0, "note", "returning rax needs a calling convention (abi); "
                      "showing the full state signature"});
    else if (auto fn = module->lookupSymbol<func::FuncOp>(name))
      csig = computeCSignature(fn, *conv, image, req.callees);
  }
  addressesToLines(*module, base);
  PassManager lower(&ctx);
  lower.addPass(vm::createStripVMPass());
  lower.addPass(createConvertMachToLLVM());
  lower.addPass(LLVM::createDIScopeForLLVMFuncOpPass());
  if (failed(lower.run(*module))) {
    res.error = "lowering to the LLVM dialect failed: " + diagText;
    return finish();
  }
  llvm::LLVMContext llctx;
  std::unique_ptr<llvm::Module> llmod =
      translateModuleToLLVMIR(*module, llctx, name);
  if (!llmod) {
    res.error = "translation to LLVM IR failed: " + diagText;
    return finish();
  }
  auto tm = makeTargetMachine();
  if (!tm) {
    res.error = "no x86-64 target machine";
    return finish();
  }
  prepareModule(*llmod, *tm);
  if (csig) {
    std::string err;
    if (!addCWrapper(*llmod, name, *csig, base, req.addr, err))
      res.diagnostics.push_back({0, "note", err});
    else {
      std::string proto =
          (csig->returnsRax ? (csig->arch->pointerBytes == 4 && !csig->returnsPair
                                   ? "i32 "
                                   : "i64 ")
           : csig->returnsFP == 80 ? "long double "
           : csig->returnsFP == 64 ? "double "
           : csig->returnsFP == 32 ? "float "
                                   : "void ") +
          name + "(";
      unsigned np = 0;
      for (unsigned j = 0; j < csig->params.size(); ++j)
        proto += (np++ ? ", " : "") + csig->arch->valueName(csig->params[j]);
      // i386 stack parameters: their names, else the slot offsets.
      if (!csig->stackParamTypes.empty()) {
        for (auto &[pn, t] : csig->stackParamTypes)
          proto += (np++ ? ", " : "") + t.spelling + (pn.empty() ? "" : " " + pn);
      } else {
        for (unsigned j = 0; j < csig->stackParams; ++j)
          proto += (np++ ? ", " : "") +
                   ("[esp+" + std::to_string(4 + 4 * j) + "]");
      }
      res.diagnostics.push_back({0, "note", "C signature: " + proto + ")"});
      if (!csig->prototype.empty())
        res.diagnostics.push_back(
            {0, "note", "declared prototype: " + csig->prototype});
      for (auto &[t, how] : csig->callees)
        res.diagnostics.push_back({t, "callee", how});
      if (!csig->complete)
        res.diagnostics.push_back(
            {0, "note", "callers cannot rely on this signature: " + csig->reason});
    }
  }

  std::unique_ptr<llvm::Module> optMod;
  if (req.wantLLVMOpt || req.wantAsm) {
    optMod = llvm::CloneModule(*llmod);
    optimizeModule(*optMod, *tm, req.llvmOptLevel);
    // C view: calls to other functions as C calls too, and the function's
    // own stack addressed so that LLVM can promote its slots; then clean
    // up.
    if (csig && req.llvmOptLevel > 0) {
      bool again =
          rewriteStateCalls(*optMod, *conv, image, req.callees, req.nameOf);
      again |= rewriteImportTailJumps(*optMod, *conv, image) > 0;
      again |= fixStackProvenance(*optMod) > 0;
      if (again)
        optimizeModule(*optMod, *tm, req.llvmOptLevel);
      bool clean2 = eliminateDeadStackStores(*optMod) > 0;
      clean2 |= trimTrailingUndefSubCalls(*optMod) > 0;
      if (clean2)
        optimizeModule(*optMod, *tm, req.llvmOptLevel);
    }
    // Readability, always (exact and cheap): truncated arithmetic narrowed,
    // split sign extensions joined, and expressions / conditions over at
    // most 16 input bits simplified by evaluating every input.
    if (csig && req.llvmOptLevel > 0)
      for (int round = 0; round < 3; ++round) {
        unsigned n = readableCleanups(*optMod);
        unsigned small = simplifyLLVMMBA(*optMod, nullptr, /*smallOnly=*/true);
        res.mba.small += small;
        n += small;
        n += simplifySmallConditions(*optMod);
        if (!n)
          break;
        optimizeModule(*optMod, *tm, req.llvmOptLevel);
      }
    // MBAs hidden in carries and wide intermediate values: fitted and
    // proven at the LLVM level (a second round sees what the first one
    // and the cleanup exposed).
    if (req.mba && req.llvmOptLevel > 0) {
      std::vector<std::string> examples;
      unsigned total = 0;
      unsigned opaque = 0;
      for (int round = 0; round < 3; ++round) {
        unsigned n = simplifyLLVMMBA(*optMod, &examples);
        unsigned k = proveConstantConditions(*optMod, &examples, base);
        if (!n && !k)
          break;
        total += n;
        opaque += k;
        optimizeModule(*optMod, *tm, req.llvmOptLevel);
      }
      res.mba.llvmSimplified += total;
      res.mba.llvmOpaque += opaque;
      if (opaque)
        res.diagnostics.push_back(
            {0, "note",
             llvm::formatv("mba: {0} opaque predicates proven constant",
                           opaque)
                 .str()});
      total += opaque;
      if (total) {
        // Inputs the obfuscation read and cancelled are gone now.
        // (A declared prototype keeps its parameters.)
        if (csig && csig->prototype.empty())
          if (auto names = dropUnusedParams(*optMod, name)) {
            std::string proto =
                (csig->returnsRax ? "i64 " : "void ") + name + "(";
            for (unsigned j = 0; j < names->size(); ++j)
              proto += (j ? ", " : "") + (*names)[j];
            for (auto &dg : res.diagnostics)
              if (llvm::StringRef(dg.message).starts_with("C signature: "))
                dg.message = "C signature: " + proto +
                             ") (after MBA simplification)";
          }
        res.diagnostics.push_back(
            {0, "note",
             llvm::formatv("mba: {0} expressions proven simpler in LLVM IR",
                           total)
                 .str()});
        for (auto &e : examples)
          res.diagnostics.push_back({0, "note", "mba: " + e});
      }
    }
  }
  if (req.wantLLVM)
    res.llvm = printLLVM(*llmod, base);
  if (req.wantAsm && optMod) {
    auto asmMod = llvm::CloneModule(*optMod);
    std::string err;
    res.assembly = assemble(*asmMod, *tm, base, err);
    if (!err.empty())
      res.diagnostics.push_back({0, "error", err});
  }
  if (req.wantLLVMOpt && optMod) {
    if (csig && conv && *conv != x86::Convention::None) {
      retypeFPParams(*optMod, name);
      pointerParamGEPs(*optMod, name, csig->paramTypes, *conv);
      nameStructArgs(*optMod, *conv);
    }
    // Pseudo C of the C view (printer from remill-ir2c), before printLLVM
    // strips the debug lines that give its lines their addresses.
    if (csig)
      if (llvm::Function *cf = optMod->getFunction(name); cf && !cf->isDeclaration()) {
        std::vector<std::string> ptypes, firsts;
        // Register parameters, then the stack parameters (i386, ARM).
        std::vector<std::pair<std::string, CType>> allTypes = csig->paramTypes;
        allTypes.insert(allTypes.end(), csig->stackParamTypes.begin(),
                        csig->stackParamTypes.end());
        if (cf->arg_size() == allTypes.size())
          for (auto &[pn, pt] : allTypes) {
            ptypes.push_back(pt.spelling);
            std::string first;
            if (pt.pointer)
              if (const RecordType *r =
                      PrototypeDB::forConvention(*conv).recordForType(pt.spelling, true))
                for (const RecordField &fd : r->fields)
                  if (fd.bitOffset == 0 && !fd.name.empty())
                    first = fd.name;
            firsts.push_back(first);
          }
        PseudoC pc = printPseudoC(*cf, base, ptypes,
                                  csig->returnsRax || csig->returnsFP
                                      ? csig->retType.spelling
                                      : "",
                                  firsts);
        // Win32 decorations are not C names: _f@8 (stdcall), @f@12
        // (fastcall) print as f.
        if (llvm::StringRef n = name;
            (n.starts_with("_") || n.starts_with("@")) && n.contains('@')) {
          llvm::StringRef core = n.drop_front(1);
          size_t at = core.rfind('@');
          unsigned bytes;
          if (at != llvm::StringRef::npos &&
              !core.drop_front(at + 1).getAsInteger(10, bytes)) {
            std::string from = name + "(", to = core.take_front(at).str() + "(";
            if (size_t pos = pc.text.find(from); pos != std::string::npos)
              pc.text.replace(pos, from.size(), to);
          }
        }
        res.pseudoC = {std::move(pc.text), std::move(pc.lineAddrs)};
      }
    res.llvmOpt = printLLVM(*optMod, base);
  }
  res.ok = true;
  return finish();
}

CallSummary service::summarizeFunction(const BinaryImage &image, uint64_t addr,
                                       x86::Convention conv,
                                       const SummaryLookup &callees,
                                       bool resolve,
                                       const std::atomic<bool> *cancel) {
  CallSummary out;
  out.source = "lifted";
  if (auto own = ownPrototype(image, addr, conv)) {
    out = summaryFromPrototype(*own, conv);
    out.source = "prototype: " + own->source;
    return out;
  }
  MLIRContext ctx(MLIRContext::Threading::DISABLED);
  ctx.loadDialect<mach::MachDialect, arith::ArithDialect, math::MathDialect,
                  cf::ControlFlowDialect, func::FuncDialect>();
  std::string diagText;
  ScopedDiagnosticHandler handler(&ctx, [&](Diagnostic &d) {
    if (d.getSeverity() == DiagnosticSeverity::Error && diagText.empty())
      diagText = d.str();
    return success();
  });
  OwningOpRef<ModuleOp> module = ModuleOp::create(UnknownLoc::get(&ctx));
  std::string name = "sub_" + llvm::utohexstr(addr, true);
  LiftRequest req;
  req.addr = addr;
  req.resolve = resolve;
  req.cancel = cancel;
  req.optimize = true;
  LiftResult res;
  if (!liftAndSimplify(*module, image, req, conv, name, res, diagText)) {
    out.source = "lift failed: " + res.error.substr(0, 200);
    return out;
  }
  auto fn = module->lookupSymbol<func::FuncOp>(name);
  std::optional<CSignature> sig =
      fn ? computeCSignature(fn, conv, image, callees) : std::nullopt;
  if (!sig) {
    out.source = "unexpected function shape";
    return out;
  }
  out.intArgs = sig->intCount;
  out.fpArgs = sig->fpCount;
  out.stackArgs = sig->stackArgs;
  out.returnsRax = sig->returnsRax;
  out.returnsPair = sig->returnsPair;
  out.returnsFP = sig->returnsFP;
  out.complete = sig->complete;
  if (!sig->complete)
    out.source = sig->reason;
  return out;
}

std::string CallSummary::prototype(x86::Convention conv) const {
  std::vector<unsigned> intRegs, fpRegs;
  argRegs(conv, intRegs, fpRegs);
  common::Arch arch = convInfo(conv).arch->arch;
  bool narrow = convInfo(conv).arch->pointerBytes == 4 && !returnsPair;
  std::string p = returnsRax         ? (narrow ? "i32 (" : "i64 (")
                  : returnsFP == 64  ? "double ("
                  : returnsFP == 32  ? "float ("
                                     : "void (";
  bool first = true;
  auto add = [&](const std::string &a) {
    p += (first ? "" : ", ") + a;
    first = false;
  };
  for (unsigned j = 0; j < intArgs && j < intRegs.size(); ++j)
    add(stateValueName(intRegs[j], arch));
  for (unsigned j = 0; j < fpArgs && j < fpRegs.size(); ++j)
    add(stateValueName(fpRegs[j], arch));
  if (stackArgs)
    add("stack+" + std::to_string(stackArgs));
  return p + ")";
}

void service::setVtableUnion(bool on) { tlVtableUnion = on; }

CallSummary service::summaryFromPrototype(const Prototype &p,
                                          x86::Convention conv) {
  bool win = conv == x86::Convention::Win64;
  bool a64 = conv == x86::Convention::AAPCS64;
  CallSummary s;
  s.complete = true;
  s.source = "import: " + p.source;
  if (common::isArm32(conv)) {
    // AAPCS: register words in r0-r3, 64-bit values in an even/odd pair;
    // results in r0 (r0:r1). AAPCS-VFP: floats in s0-s15 (d0-d7).
    bool vfp = conv == x86::Convention::AAPCSVFP && !p.variadic;
    unsigned ints = 0, sUsed = 0;
    bool hidden = p.hiddenReturn ||
                  (p.ret.cls == CType::Record && p.ret.size > 4);
    if (hidden)
      ints = 1; // the result address in r0
    for (auto &[n, t] : p.params) {
      if (vfp && t.cls == CType::FP && !t.pointer &&
          (t.size == 4 || t.size == 8)) {
        unsigned need = t.size / 4;
        bool placed = false;
        for (unsigned i = 0; i + need <= 16 && !placed; i += need)
          if (!(sUsed & (((1u << need) - 1) << i))) {
            sUsed |= ((1u << need) - 1) << i;
            s.fpArgs = std::max(s.fpArgs, i / 2 + 1);
            placed = true;
          }
        if (!placed)
          s.stackArgs += need;
        continue;
      }
      unsigned words = wideOn32(t) ? 2 : t.cls == CType::Record
                                            ? std::max(1u, (t.size + 3) / 4)
                                            : 1;
      if (words == 2 && (ints & 1))
        ++ints;
      if (ints + words <= 4)
        ints += words;
      else {
        s.stackArgs += words;
        ints = 4;
      }
    }
    s.intArgs = p.variadic ? 4 : ints;
    bool fpRet = vfp && p.ret.cls == CType::FP && !p.ret.pointer;
    s.returnsRax = p.retUnknown || (!fpRet && !hidden && p.ret.cls != CType::Void);
    s.returnsPair = s.returnsRax && wideOn32(p.ret);
    if (fpRet)
      s.returnsFP = p.ret.size * 8;
    return s;
  }
  unsigned maxInt = win ? 4 : a64 ? 8 : 6, maxFp = win ? 4 : 8;
  auto inRegs = [&](const CType &t) {
    // By-value records: Win64 passes 1/2/4/8 bytes in a register and
    // anything else by reference (still one register); SysV passes up to
    // 16 bytes in registers (counted as integer ones) and more on the stack.
    if (t.cls != CType::Record || t.size == 0)
      return 1u;
    if (win)
      return 1u;
    return t.size <= 16 ? (t.size + 7) / 8 : 0u;
  };
  // A by-value record return that does not fit rax (rax:rdx) comes back
  // through a hidden pointer in the first argument register.
  bool hidden = p.hiddenReturn ||
                (p.ret.cls == CType::Record &&
                 (win ? !(p.ret.size == 1 || p.ret.size == 2 ||
                          p.ret.size == 4 || p.ret.size == 8)
                      : p.ret.size > 16));
  std::vector<CType> params;
  // (AAPCS64 passes the hidden result address in x8, not as an argument.)
  if (hidden && !p.hiddenReturn && !a64)
    params.push_back(CType{"void *", CType::Int, 8});
  for (auto &[n, t] : p.params)
    params.push_back(t);
  unsigned ints = 0, fps = 0, pos = 0;
  for (const CType &t : params) {
    bool fp = t.cls == CType::FP && t.size <= 8; // x87 long double: memory
    if (win) {
      if (pos < 4) {
        if (fp)
          s.fpArgs = std::max(s.fpArgs, pos + 1);
        else
          s.intArgs = std::max(s.intArgs, pos + 1);
      } else {
        ++s.stackArgs;
      }
      ++pos;
      continue;
    }
    if (fp) {
      if (fps < maxFp)
        ++fps;
      else
        ++s.stackArgs;
      continue;
    }
    unsigned regs = inRegs(t);
    if (regs && ints + regs <= maxInt)
      ints += regs;
    else
      s.stackArgs += t.size ? (t.size + 7) / 8 : 1;
  }
  if (!win) {
    s.intArgs = ints;
    s.fpArgs = fps;
  }
  if (p.variadic) {
    // The caller passes an unknown number of further arguments: Win64
    // variadic callees read them from the integer registers (floats are
    // copied there), SysV ones from all vector registers when al > 0.
    s.intArgs = maxInt;
    if (!win)
      s.fpArgs = maxFp;
  }
  s.returnsRax = p.retUnknown || hidden || p.ret.cls == CType::Int ||
                 (p.ret.cls == CType::Record && p.ret.size <= 16);
  if (conv == x86::Convention::Cdecl) // long long in edx:eax
    s.returnsPair = s.returnsRax && !hidden && wideOn32(p.ret);
  if (!hidden && p.ret.cls == CType::FP && (p.ret.size == 4 || p.ret.size == 8))
    s.returnsFP = p.ret.size * 8;
  return s;
}

std::optional<CallSummary> service::importSummary(llvm::StringRef name,
                                                  x86::Convention conv,
                                                  bool windows) {
  // Prototypes from the platform headers (or the C++ mangling); Win32
  // (cdecl/stdcall) from the Windows headers.
  if (conv != x86::Convention::None)
    if (auto p = PrototypeDB::forConvention(windows ? x86::Convention::Win64
                                                    : conv)
                     .function(name))
      return summaryFromPrototype(*p, conv);
  // Windows API prototypes: integer/pointer argument count and whether a
  // value is returned. Arguments past the fourth are on the stack (win64).
  struct Proto {
    const char *name;
    unsigned args;
    bool returns;
  };
  static const Proto kProtos[] = {
      {"CheckRemoteDebuggerPresent", 2, true}, {"CloseHandle", 1, true},
      {"CreateFileA", 7, true}, {"CreateFileW", 7, true},
      {"CreateThread", 6, true}, {"DeleteCriticalSection", 1, false},
      {"EnterCriticalSection", 1, false}, {"ExitProcess", 1, false},
      {"FindClose", 1, true}, {"FindFirstFileA", 2, true},
      {"FindFirstFileExA", 6, true}, {"FindFirstFileExW", 6, true},
      {"FindFirstFileW", 2, true}, {"FindNextFileA", 2, true},
      {"FindNextFileW", 2, true}, {"FlsAlloc", 1, true}, {"FlsFree", 1, true},
      {"FlsGetValue", 1, true}, {"FlsSetValue", 2, true},
      {"FlushInstructionCache", 3, true}, {"FreeEnvironmentStringsA", 1, true},
      {"FreeEnvironmentStringsW", 1, true}, {"FreeLibrary", 1, true},
      {"GetACP", 0, true}, {"GetCommandLineA", 0, true},
      {"GetCommandLineW", 0, true}, {"GetConsoleMode", 2, true},
      {"GetCPInfo", 2, true}, {"GetCurrentProcess", 0, true},
      {"GetCurrentProcessId", 0, true}, {"GetCurrentThread", 0, true},
      {"GetCurrentThreadId", 0, true}, {"GetEnvironmentStrings", 0, true},
      {"GetEnvironmentStringsA", 0, true}, {"GetEnvironmentStringsW", 0, true},
      {"GetFileType", 1, true}, {"GetLastError", 0, true},
      {"GetModuleFileNameA", 3, true}, {"GetModuleFileNameW", 3, true},
      {"GetModuleHandleA", 1, true}, {"GetModuleHandleExA", 3, true},
      {"GetModuleHandleExW", 3, true}, {"GetModuleHandleW", 1, true},
      {"GetOEMCP", 0, true}, {"GetProcAddress", 2, true},
      {"GetProcessHeap", 0, true}, {"GetStartupInfoA", 1, false},
      {"GetStartupInfoW", 1, false}, {"GetStdHandle", 1, true},
      {"GetStringTypeW", 4, true}, {"GetSystemTimeAsFileTime", 1, false},
      {"GetTickCount", 0, true}, {"GetTickCount64", 0, true},
      {"HeapAlloc", 3, true}, {"HeapCreate", 3, true}, {"HeapDestroy", 1, true},
      {"HeapFree", 3, true}, {"HeapReAlloc", 4, true}, {"HeapSize", 3, true},
      {"InitializeCriticalSection", 1, false},
      {"InitializeCriticalSectionAndSpinCount", 2, true},
      {"InitializeCriticalSectionEx", 3, true},
      {"InitializeSListHead", 1, false}, {"IsDebuggerPresent", 0, true},
      {"IsProcessorFeaturePresent", 1, true}, {"IsValidCodePage", 1, true},
      {"LCMapStringEx", 9, true}, {"LCMapStringW", 6, true},
      {"LeaveCriticalSection", 1, false}, {"LoadLibraryA", 1, true},
      {"LoadLibraryExA", 3, true}, {"LoadLibraryExW", 3, true},
      {"LoadLibraryW", 1, true}, {"MessageBoxA", 4, true},
      {"MessageBoxW", 4, true}, {"MultiByteToWideChar", 6, true},
      {"QueryPerformanceCounter", 1, true},
      {"QueryPerformanceFrequency", 1, true}, {"ReadFile", 5, true},
      {"RtlCaptureContext", 1, false}, {"RtlLookupFunctionEntry", 3, true},
      {"RtlVirtualUnwind", 8, true}, {"SetLastError", 1, false},
      {"SetUnhandledExceptionFilter", 1, true}, {"Sleep", 1, false},
      {"TerminateProcess", 2, true}, {"TlsAlloc", 0, true},
      {"TlsFree", 1, true}, {"TlsGetValue", 1, true}, {"TlsSetValue", 2, true},
      {"UnhandledExceptionFilter", 1, true}, {"VirtualAlloc", 4, true},
      {"VirtualFree", 3, true}, {"VirtualProtect", 4, true},
      {"VirtualQuery", 3, true}, {"WaitForSingleObject", 2, true},
      {"WideCharToMultiByte", 8, true}, {"WriteConsoleA", 5, true},
      {"WriteConsoleW", 5, true}, {"WriteFile", 5, true},
  };
  if (conv != x86::Convention::Win64)
    return std::nullopt;
  size_t bang = name.find('!');
  llvm::StringRef fn = bang == llvm::StringRef::npos ? name : name.substr(bang + 1);
  for (const Proto &p : kProtos)
    if (fn == p.name) {
      CallSummary s;
      s.intArgs = std::min(p.args, 4u);
      s.stackArgs = p.args > 4 ? p.args - 4 : 0;
      s.returnsRax = p.returns;
      s.complete = true;
      s.source = "import";
      return s;
    }
  return std::nullopt;
}

std::string service::compileLLVM(const std::string &ir, unsigned optLevel,
                                 std::string &error,
                                 std::string *optimizedIR) {
  initializeLiftPipeline();
  llvm::LLVMContext ctx;
  llvm::SMDiagnostic diag;
  std::unique_ptr<llvm::Module> m = llvm::parseAssemblyString(ir, diag, ctx);
  if (!m) {
    std::string s;
    llvm::raw_string_ostream os(s);
    diag.print("input", os, /*ShowColors=*/false);
    error = s;
    return "";
  }
  auto tm = makeTargetMachine();
  if (!tm) {
    error = "no x86-64 target machine";
    return "";
  }
  prepareModule(*m, *tm);
  {
    std::string s;
    llvm::raw_string_ostream os(s);
    if (llvm::verifyModule(*m, &os)) {
      error = "invalid module: " + s;
      return "";
    }
  }
  optimizeModule(*m, *tm, optLevel, /*readable=*/false);
  if (optimizedIR) {
    std::string s;
    llvm::raw_string_ostream os(s);
    m->print(os, nullptr);
    *optimizedIR = s;
  }
  TextView v = assemble(*m, *tm, 0, error);
  return v.text;
}
