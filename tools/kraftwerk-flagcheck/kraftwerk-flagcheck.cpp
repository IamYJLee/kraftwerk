//===- kraftwerk-flagcheck.cpp - Differential test of mach flag semantics -----===//
//
// For every flag-producing operation, width and defined flag, compares:
//   1. hardware: the real x86 instruction run in Unicorn,
//   2. evalFlag (APInt evaluation, used by folders),
//   3. buildFlag (arith expansion, used for export), folded to a constant.
// Exits non-zero on any disagreement.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Dialect/Mach/FlagSemantics.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Dialect/Mach/MachOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"

#include <unicorn/unicorn.h>

#include <random>
#include <vector>

using namespace mlir;
using namespace kraftwerk::mach;
using llvm::APInt;

static llvm::cl::opt<unsigned> numSamples("samples",
                                          llvm::cl::desc("random samples"),
                                          llvm::cl::init(300));
static llvm::cl::opt<unsigned> seed("seed", llvm::cl::init(1));

namespace {

constexpr uint64_t kCodeAddr = 0x10000;
const FlagKind kAllFlags[] = {FlagKind::cf, FlagKind::pf, FlagKind::af,
                              FlagKind::zf, FlagKind::sf, FlagKind::of};

unsigned eflagsBit(FlagKind f) {
  switch (f) {
  case FlagKind::cf: return 0;
  case FlagKind::pf: return 2;
  case FlagKind::af: return 4;
  case FlagKind::zf: return 6;
  case FlagKind::sf: return 7;
  case FlagKind::of: return 11;
  }
  llvm_unreachable("flag");
}

struct Sample {
  uint64_t a, b;
  bool carry;
};

/// Encodes the instruction whose flags `kind` describes. Operand roles:
/// a = rbx (rm) or rax/al for the multiplies, b = rax (reg), rcx/cl (count)
/// or rbx (multiplier).
std::vector<uint8_t> encode(FlagOp kind, unsigned w) {
  std::vector<uint8_t> out;
  if (w == 16)
    out.push_back(0x66);
  if (w == 64)
    out.push_back(0x48);
  bool byte = w == 8;
  auto modrm = [](unsigned reg, unsigned rm) {
    return uint8_t(0xC0 | (reg << 3) | rm);
  };
  auto alu = [&](uint8_t base) {
    out.push_back(base + (byte ? 0 : 1));
    out.push_back(modrm(0, 3)); // op rbx, rax
  };
  auto grp = [&](uint8_t op8, uint8_t op, unsigned ext, unsigned rm = 3) {
    out.push_back(byte ? op8 : op);
    out.push_back(modrm(ext, rm));
  };
  switch (kind) {
  case FlagOp::add: alu(0x00); break;
  case FlagOp::adc: alu(0x10); break;
  case FlagOp::sbb: alu(0x18); break;
  case FlagOp::logic: alu(0x20); break; // and
  case FlagOp::sub: alu(0x28); break;
  case FlagOp::inc: grp(0xFE, 0xFF, 0); break;
  case FlagOp::dec: grp(0xFE, 0xFF, 1); break;
  case FlagOp::neg: grp(0xF6, 0xF7, 3); break;
  case FlagOp::rol: grp(0xD2, 0xD3, 0); break; // op rbx, cl
  case FlagOp::ror: grp(0xD2, 0xD3, 1); break;
  case FlagOp::shl: grp(0xD2, 0xD3, 4); break;
  case FlagOp::shr: grp(0xD2, 0xD3, 5); break;
  case FlagOp::sar: grp(0xD2, 0xD3, 7); break;
  case FlagOp::umul: grp(0xF6, 0xF7, 4); break; // mul rbx
  case FlagOp::smul: grp(0xF6, 0xF7, 5); break; // imul rbx
  }
  return out;
}

/// The mach.flag operands for a sample, as APInts of width w.
SmallVector<APInt, 3> flagArgs(FlagOp kind, unsigned w, const Sample &s) {
  APInt a(w, s.a), b(w, s.b);
  switch (kind) {
  case FlagOp::logic: return {a & b};
  case FlagOp::inc:
  case FlagOp::dec:
  case FlagOp::neg: return {a};
  case FlagOp::adc:
  case FlagOp::sbb: return {a, b, APInt(1, s.carry)};
  default: return {a, b};
  }
}

/// Flags that are both defined by the operation and by the hardware for this
/// sample (x86 leaves OF undefined for multi-bit shifts and rotates).
bool comparable(FlagKind f, FlagOp kind, const Sample &s) {
  if (!isFlagDefined(f, kind))
    return false;
  bool shiftLike = kind == FlagOp::shl || kind == FlagOp::shr ||
                   kind == FlagOp::sar || kind == FlagOp::rol ||
                   kind == FlagOp::ror;
  if (shiftLike && f == FlagKind::of && s.b != 1)
    return false;
  return true;
}

struct Checker {
  uc_engine *uc = nullptr;
  MLIRContext ctx;
  std::mt19937_64 rng;
  unsigned failures = 0, checks = 0;

  Checker() : rng(seed) {
    ctx.loadDialect<arith::ArithDialect, func::FuncDialect, MachDialect>();
    if (uc_open(UC_ARCH_X86, UC_MODE_64, &uc) != UC_ERR_OK ||
        uc_mem_map(uc, kCodeAddr, 0x1000, UC_PROT_ALL) != UC_ERR_OK) {
      llvm::errs() << "unicorn init failed\n";
      std::exit(2);
    }
  }
  ~Checker() { uc_close(uc); }

  uint64_t hardware(const std::vector<uint8_t> &code, FlagOp kind,
                    const Sample &s) {
    uc_mem_write(uc, kCodeAddr, code.data(), code.size());
    uint64_t rax = s.b, rbx = s.a, rcx = s.b, rdx = 0;
    if (kind == FlagOp::umul || kind == FlagOp::smul) {
      rax = s.a;
      rbx = s.b;
    }
    uint64_t eflags = 0x2 | (s.carry ? 1 : 0);
    uc_reg_write(uc, UC_X86_REG_RAX, &rax);
    uc_reg_write(uc, UC_X86_REG_RBX, &rbx);
    uc_reg_write(uc, UC_X86_REG_RCX, &rcx);
    uc_reg_write(uc, UC_X86_REG_RDX, &rdx);
    uc_reg_write(uc, UC_X86_REG_EFLAGS, &eflags);
    if (uc_emu_start(uc, kCodeAddr, kCodeAddr + code.size(), 0, 1) !=
        UC_ERR_OK) {
      llvm::errs() << "unicorn execution failed\n";
      std::exit(2);
    }
    uc_reg_read(uc, UC_X86_REG_EFLAGS, &eflags);
    return eflags;
  }

  std::vector<Sample> samples(FlagOp kind, unsigned w) {
    std::vector<Sample> out;
    uint64_t mask = w == 64 ? ~0ull : (1ull << w) - 1;
    uint64_t sign = 1ull << (w - 1);
    std::vector<uint64_t> edges = {0,        1,        2,          0xf,
                                   0x10,     0x7f,     0x80,       0xff,
                                   sign - 1, sign,     sign + 1,   mask,
                                   mask - 1, 0x5555555555555555ull};
    bool shiftLike = kind == FlagOp::shl || kind == FlagOp::shr ||
                     kind == FlagOp::sar || kind == FlagOp::rol ||
                     kind == FlagOp::ror;
    // x86 masks counts to 5 bits (6 for 64-bit), so narrow operands see
    // counts beyond their width. Rotates are tested within the width.
    bool rotate = kind == FlagOp::rol || kind == FlagOp::ror;
    unsigned maxCount = rotate ? w - 1 : (w == 64 ? 63 : 31);
    auto count = [&](uint64_t r) { return 1 + r % maxCount; };
    for (uint64_t a : edges)
      for (uint64_t b : edges)
        for (bool c : {false, true})
          out.push_back({a & mask, shiftLike ? count(b) : b & mask, c});
    for (unsigned i = 0; i < numSamples; ++i) {
      uint64_t a = rng() & mask, b = rng() & mask;
      out.push_back({a, shiftLike ? count(b) : b, bool(rng() & 1)});
    }
    if (shiftLike) // make sure count == 1 (OF defined) is well covered
      for (uint64_t a : edges)
        out.push_back({a & mask, 1, false});
    return out;
  }

  /// Folds buildFlag for every (sample, flag) at once; returns the results in
  /// the same order as `wanted`.
  std::vector<bool>
  expanded(FlagOp kind, unsigned w,
           const std::vector<std::pair<SmallVector<APInt, 3>, FlagKind>>
               &wanted) {
    OpBuilder b(&ctx);
    Location loc = b.getUnknownLoc();
    auto module = ModuleOp::create(loc);
    b.setInsertionPointToEnd(module.getBody());
    SmallVector<Type> resTys(wanted.size(), b.getI1Type());
    auto fn = func::FuncOp::create(b, loc, "f",
                                   b.getFunctionType({}, resTys));
    b.setInsertionPointToStart(fn.addEntryBlock());
    SmallVector<Value> results;
    for (auto &[args, flag] : wanted) {
      SmallVector<Value> vals;
      for (const APInt &v : args) {
        Type t = b.getIntegerType(v.getBitWidth());
        vals.push_back(
            arith::ConstantOp::create(b, loc, t, b.getIntegerAttr(t, v)));
      }
      results.push_back(buildFlag(b, loc, flag, kind, vals));
    }
    func::ReturnOp::create(b, loc, results);
    (void)applyPatternsGreedily(module, RewritePatternSet(&ctx));

    std::vector<bool> out;
    auto ret = cast<func::ReturnOp>(fn.getBody().front().getTerminator());
    for (Value v : ret.getOperands()) {
      auto c = v.getDefiningOp<arith::ConstantOp>();
      if (!c) {
        llvm::errs() << "expansion did not fold to a constant\n";
        module->dump();
        std::exit(2);
      }
      out.push_back(cast<IntegerAttr>(c.getValue()).getValue().getBoolValue());
    }
    module->erase();
    return out;
  }

  void run(FlagOp kind, unsigned w) {
    auto code = encode(kind, w);
    auto ss = samples(kind, w);
    std::vector<std::pair<SmallVector<APInt, 3>, FlagKind>> wanted;
    std::vector<std::pair<bool, bool>> hwAndEval; // per wanted entry
    std::vector<Sample> origin;
    for (const Sample &s : ss) {
      uint64_t eflags = hardware(code, kind, s);
      auto args = flagArgs(kind, w, s);
      for (FlagKind f : kAllFlags) {
        if (!comparable(f, kind, s))
          continue;
        bool hw = (eflags >> eflagsBit(f)) & 1;
        bool ev = evalFlag(f, kind, args);
        wanted.push_back({args, f});
        hwAndEval.push_back({hw, ev});
        origin.push_back(s);
      }
    }
    auto ex = expanded(kind, w, wanted);
    unsigned localFail = 0;
    for (size_t i = 0; i < wanted.size(); ++i) {
      ++checks;
      auto [hw, ev] = hwAndEval[i];
      if (hw == ev && ev == ex[i])
        continue;
      ++failures;
      if (++localFail > 5)
        continue;
      llvm::outs() << "MISMATCH " << stringifyFlagOp(kind) << " i" << w << " "
                   << stringifyFlagKind(wanted[i].second) << " a=0x"
                   << llvm::utohexstr(origin[i].a) << " b=0x"
                   << llvm::utohexstr(origin[i].b)
                   << " c=" << origin[i].carry << ": hw=" << hw
                   << " eval=" << ev << " expand=" << ex[i] << "\n";
    }
    llvm::outs() << (localFail ? "FAIL " : "ok   ") << stringifyFlagOp(kind)
                 << " i" << w << " (" << wanted.size() << " checks)\n";
  }
};

} // namespace

int main(int argc, char **argv) {
  kraftwerk::installCopyrightVersion();
  llvm::cl::ParseCommandLineOptions(
      argc, argv, kraftwerk::withCopyright("mach flag differential test").c_str());
  Checker checker;
  for (uint32_t k = 0; k <= getMaxEnumValForFlagOp(); ++k)
    for (unsigned w : {8u, 16u, 32u, 64u})
      checker.run(*symbolizeFlagOp(k), w);
  llvm::outs() << checker.checks << " checks, " << checker.failures
               << " failures\n";
  return checker.failures ? 1 : 0;
}
