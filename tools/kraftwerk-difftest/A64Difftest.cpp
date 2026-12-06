//===- A64Difftest.cpp - Lifted AArch64 code vs. Unicorn ARM64 -------------===//
//
// The AArch64 side of kraftwerk-difftest:
//
//   kraftwerk-difftest A64-BINARY --func=NAME[:ARGKINDS] [--abi=aapcs64]
//   kraftwerk-difftest --forms --arch=aarch64 [--filter=OPCODE-REGEX]
//
// Functions: lifted (with the state wrapper), lowered to LLVM, JIT-compiled
// for this host, then run against the original bytes in Unicorn (CPU "max")
// from the same random state: x0-x30, sp, NZCV, v0-v31, tpidr_el0, the
// stack and a scratch buffer must match. ARGKINDS apply to x0-x7 (`any`,
// `small` 0..63, `edge` mostly flag-boundary values, `ptr` into the scratch
// buffer, `0xADDR` that value, e.g. a function pointer); `d`/`s` give the
// next of v0-v7 a double/float; a `nan` entry makes
// NaN results compare equal whatever their payload. Image segments, stack and
// scratch are mapped at the same addresses in this process and in Unicorn
// (uc_mem_map_ptr), so lifted loads and stores see the same memory.
//
// Forms: random 32-bit words are decoded with LLVM MC and grouped by opcode;
// every opcode with a semantic gets up to --variants encodings. Each runs as
// one instruction in a page of `ret`s (so branch targets return), with
// registers that are random, small, or pointers into the scratch buffer.
//
//===----------------------------------------------------------------------===//

#include "A64Difftest.h"

#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Target/AArch64/Decoder.h"
#include "kraftwerk/Target/AArch64/Lifter.h"
#include "kraftwerk/Target/AArch64/MachineState.h"
#include "kraftwerk/Target/AArch64/SemBuilder.h"
#include "kraftwerk/Target/Common/Convention.h"
#include "kraftwerk/Target/X86/Passes.h"
#include "kraftwerk/Target/X86/Resolve.h"
#ifdef KRAFTWERK_HAVE_SIMBA
#include "kraftwerk/MBA/MBA.h"
#endif

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/MC/MCInstrDesc.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <unicorn/unicorn.h>

#include <csetjmp>
#include <csignal>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <random>
#include <sys/mman.h>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::a64;

namespace {

constexpr uint64_t kPage = 0x1000;
constexpr uint64_t kScratchSize = 1 << 18; // covers scaled imm12 offsets
constexpr uint64_t kReturnAddr = 0xdead0000;
constexpr uint32_t kRet = 0xd65f03c0;

struct alignas(16) State {
  uint64_t x[kNumXRegs + 1]; // x0-x30, sp
  uint8_t flags[kNumFlags];  // n z c v
  uint8_t pad[12];
  uint8_t v[kNumVRegs][16];
  uint64_t tpidr;
  uint64_t pad2;
};
static_assert(offsetof(State, flags) == StateLayout::flag(0), "layout");
static_assert(offsetof(State, v) == StateLayout::v(0), "layout");
static_assert(offsetof(State, tpidr) == StateLayout::tpidr, "layout");

int ucX(unsigned i) {
  if (i < 29)
    return UC_ARM64_REG_X0 + i;
  return i == 29 ? UC_ARM64_REG_X29 : i == 30 ? UC_ARM64_REG_X30
                                              : UC_ARM64_REG_SP;
}

std::string hex16(const uint8_t *p) {
  std::string s;
  for (int i = 15; i >= 0; --i)
    s += formatv("{0:x-2}", unsigned(p[i])).str();
  return s;
}

/// Equal lane by lane at one float width (16, 32 or 64 bits), or NaN on
/// both sides: NaN payloads are not modelled (the host's rules apply where
/// Arm's differ).
bool sameUpToNaN(const uint8_t *a, const uint8_t *b) {
  // Lane by lane at each FP width: equal, or NaN on both sides.
  for (unsigned w : {2u, 4u, 8u}) {
    unsigned ew = w == 2 ? 5 : w == 4 ? 8 : 11, fw = 8 * w - ew - 1;
    auto isNaN = [&](uint64_t v) {
      uint64_t e = (v >> fw) & ((1ull << ew) - 1);
      return e == (1ull << ew) - 1 && (v & ((1ull << fw) - 1));
    };
    bool ok = true, anyNaN = false;
    for (unsigned off = 0; off < 16 && ok; off += w) {
      uint64_t x = 0, y = 0;
      std::memcpy(&x, a + off, w);
      std::memcpy(&y, b + off, w);
      if (x == y)
        continue;
      ok = isNaN(x) && isNaN(y);
      anyNaN = true;
    }
    if (ok && anyNaN)
      return true;
  }
  return false;
}

jmp_buf *unresolvedExit = nullptr;
uint64_t unresolvedTarget = 0;

extern "C" void kraftwerkA64JumpIndirect(uint64_t target) {
  if (unresolvedExit) {
    unresolvedTarget = target;
    longjmp(*unresolvedExit, 1);
  }
  errs() << "lifted code reached an unresolved jump to 0x"
         << utohexstr(target) << "\n";
  std::abort();
}

extern "C" void kraftwerkA64CallOut() {
  if (unresolvedExit) {
    unresolvedTarget = 0;
    longjmp(*unresolvedExit, 2);
  }
  errs() << "lifted code called out of the function\n";
  std::abort();
}

sigjmp_buf liftedFault;
volatile sig_atomic_t liftedFaultArmed = 0;

void onLiftedFault(int sig) {
  if (liftedFaultArmed) {
    liftedFaultArmed = 0;
    siglongjmp(liftedFault, sig);
  }
  signal(sig, SIG_DFL);
  raise(sig);
}

class Harness;
Harness *activeHarness = nullptr;
void kraftwerkA64CallState(uint64_t target, uint8_t *buf);

/// The difftest's fake kernel, the same for both runs: x0 = a mix of the
/// number and the arguments; `read` (63) also stores that value at x1 when
/// x1 points into the scratch buffer (memory effects must be ordered right).
uint64_t fakeScratchLo = 0, fakeScratchHi = 0;
uint64_t fakeSyscall(uint64_t nr, const uint64_t a[6]) {
  uint64_t r = nr * 0x9e3779b97f4a7c15ull;
  for (unsigned i = 0; i < 6; ++i)
    r = (r ^ a[i]) * 0x100000001b3ull + i;
  if (nr == 63 && a[1] >= fakeScratchLo && a[1] <= fakeScratchHi - 8)
    std::memcpy(reinterpret_cast<void *>(a[1]), &r, 8);
  return r;
}
extern "C" uint64_t kraftwerkA64Syscall(uint64_t nr, uint64_t a0, uint64_t a1,
                                       uint64_t a2, uint64_t a3, uint64_t a4,
                                       uint64_t a5) {
  uint64_t a[6] = {a0, a1, a2, a3, a4, a5};
  return fakeSyscall(nr, a);
}

// Portable ARMv8 Crypto Extension reference helpers for JIT difftesting.
uint8_t aesGfMul(uint8_t a, uint8_t b) {
  uint8_t p = 0;
  for (unsigned i = 0; i < 8; ++i) {
    if (b & 1)
      p ^= a;
    bool hi = (a & 0x80) != 0;
    a <<= 1;
    if (hi)
      a ^= 0x1b;
    b >>= 1;
  }
  return p;
}

struct AesTables {
  uint8_t sbox[256];
  uint8_t invSbox[256];
  AesTables() {
    auto rotl8 = [](uint8_t v, unsigned s) -> uint8_t {
      return uint8_t((v << s) | (v >> (8 - s)));
    };
    for (unsigned x = 0; x < 256; ++x) {
      uint8_t inv = 1;
      for (unsigned k = 0; k < 254; ++k)
        inv = aesGfMul(inv, uint8_t(x));
      uint8_t s = inv ^ rotl8(inv, 1) ^ rotl8(inv, 2) ^ rotl8(inv, 3) ^
                  rotl8(inv, 4) ^ 0x63;
      sbox[x] = s;
      invSbox[s] = uint8_t(x);
    }
  }
};

const AesTables &aesTables() {
  static const AesTables t;
  return t;
}

extern "C" unsigned __int128 kraftwerkA64Aese(unsigned __int128 state,
                                              unsigned __int128 key) {
  static constexpr uint8_t kShiftRows[16] = {0, 5, 10, 15, 4, 9, 14, 3,
                                             8, 13, 2, 7, 12, 1, 6, 11};
  unsigned __int128 x = state ^ key;
  uint8_t in[16], out[16];
  std::memcpy(in, &x, 16);
  const auto &t = aesTables();
  for (unsigned i = 0; i < 16; ++i)
    out[i] = t.sbox[in[kShiftRows[i]]];
  unsigned __int128 r;
  std::memcpy(&r, out, 16);
  return r;
}

extern "C" unsigned __int128 kraftwerkA64Aesd(unsigned __int128 state,
                                              unsigned __int128 key) {
  static constexpr uint8_t kInvShiftRows[16] = {0, 13, 10, 7, 4, 1, 14, 11,
                                                8, 5, 2, 15, 12, 9, 6, 3};
  unsigned __int128 x = state ^ key;
  uint8_t in[16], out[16];
  std::memcpy(in, &x, 16);
  const auto &t = aesTables();
  for (unsigned i = 0; i < 16; ++i)
    out[i] = t.invSbox[in[kInvShiftRows[i]]];
  unsigned __int128 r;
  std::memcpy(&r, out, 16);
  return r;
}

extern "C" unsigned __int128 kraftwerkA64Aesmc(unsigned __int128 v) {
  uint8_t in[16], out[16];
  std::memcpy(in, &v, 16);
  for (unsigned c = 0; c < 4; ++c) {
    uint8_t a0 = in[4 * c + 0], a1 = in[4 * c + 1];
    uint8_t a2 = in[4 * c + 2], a3 = in[4 * c + 3];
    out[4 * c + 0] = aesGfMul(2, a0) ^ aesGfMul(3, a1) ^ a2 ^ a3;
    out[4 * c + 1] = a0 ^ aesGfMul(2, a1) ^ aesGfMul(3, a2) ^ a3;
    out[4 * c + 2] = a0 ^ a1 ^ aesGfMul(2, a2) ^ aesGfMul(3, a3);
    out[4 * c + 3] = aesGfMul(3, a0) ^ a1 ^ a2 ^ aesGfMul(2, a3);
  }
  unsigned __int128 r;
  std::memcpy(&r, out, 16);
  return r;
}

extern "C" unsigned __int128 kraftwerkA64Aesimc(unsigned __int128 v) {
  uint8_t in[16], out[16];
  std::memcpy(in, &v, 16);
  for (unsigned c = 0; c < 4; ++c) {
    uint8_t a0 = in[4 * c + 0], a1 = in[4 * c + 1];
    uint8_t a2 = in[4 * c + 2], a3 = in[4 * c + 3];
    out[4 * c + 0] = aesGfMul(0x0e, a0) ^ aesGfMul(0x0b, a1) ^
                     aesGfMul(0x0d, a2) ^ aesGfMul(0x09, a3);
    out[4 * c + 1] = aesGfMul(0x09, a0) ^ aesGfMul(0x0e, a1) ^
                     aesGfMul(0x0b, a2) ^ aesGfMul(0x0d, a3);
    out[4 * c + 2] = aesGfMul(0x0d, a0) ^ aesGfMul(0x09, a1) ^
                     aesGfMul(0x0e, a2) ^ aesGfMul(0x0b, a3);
    out[4 * c + 3] = aesGfMul(0x0b, a0) ^ aesGfMul(0x0d, a1) ^
                     aesGfMul(0x09, a2) ^ aesGfMul(0x0e, a3);
  }
  unsigned __int128 r;
  std::memcpy(&r, out, 16);
  return r;
}

extern "C" unsigned __int128 kraftwerkA64Pmull(uint64_t a, uint64_t b) {
  unsigned __int128 res = 0, a128 = a;
  for (unsigned i = 0; i < 64; ++i)
    if ((b >> i) & 1)
      res ^= a128 << i;
  return res;
}

struct Jitted {
  std::unique_ptr<mlir::ExecutionEngine> engine;
  void (*fn)(void *) = nullptr;
};

Expected<Jitted> liftAndJit(mlir::MLIRContext &ctx, const BinaryImage &image,
                            uint64_t addr, StringRef name,
                            const A64Options &o) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));
  LiftOptions opts;
  opts.emitStateWrapper = true;
  std::string diag;
  mlir::ScopedDiagnosticHandler handler(&ctx, [&](mlir::Diagnostic &d) {
    if (diag.empty())
      diag = d.str();
    return mlir::success();
  });
  x86::ResolveOptions ro;
#ifdef KRAFTWERK_HAVE_SIMBA
  if (o.mba) {
    ro.proveCondition = kraftwerk::mba::proveConstantCondition;
    ro.proveConditionUnder = kraftwerk::mba::proveConditionUnderCode;
  }
#endif
  if (auto c = common::parseConvention(o.abi.empty() ? o.promoteStack : o.abi))
    ro.stack.convention = *c;
  if (failed(o.resolve
                 ? x86::liftFunctionResolved(*module, image, addr, name, opts, ro)
                 : a64::liftFunction(*module, image, addr, name, opts)))
    return createStringError("lift failed: " + diag);
  mlir::PassManager pm(&ctx);
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addNestedPass<mlir::func::FuncOp>(x86::createFoldImageLoadsPass(image));
  if (!o.noVectorize) {
    pm.addPass(kraftwerk::createMachVectorize());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
  }
  if (!o.abi.empty()) {
    auto conv = common::parseConvention(o.abi);
    if (!conv || *conv != common::Convention::AAPCS64)
      return createStringError("--abi needs aapcs64 for AArch64 code");
    x86::PromoteStackOptions po;
    po.convention = *conv;
    x86::addAbiPipeline(pm, po);
  } else if (!o.promoteStack.empty()) {
    auto conv = common::parseConvention(o.promoteStack);
    if (!conv || (*conv != common::Convention::None &&
                  *conv != common::Convention::AAPCS64))
      return createStringError("--promote-stack needs none or aapcs64");
    x86::PromoteStackOptions po;
    po.convention = *conv;
    x86::addPromoteStackPipeline(pm, po);
  }
  if (const char *dump = getenv("KRAFTWERK_DIFFTEST_DUMP")) {
    if (failed(pm.run(*module)))
      return createStringError("lowering failed: " + diag);
    std::error_code ec;
    llvm::raw_fd_ostream os(dump, ec);
    module->print(os);
    pm.clear();
  }
  // Calls run in Unicorn through the call bridge (kraftwerkA64CallState).
  kraftwerk::ConvertMachToLLVMOptions lowerOpts;
  lowerOpts.callBridge = true;
  pm.addPass(kraftwerk::createConvertMachToLLVM(lowerOpts));
  if (failed(pm.run(*module)))
    return createStringError("lowering failed: " + diag);
  auto engine = mlir::ExecutionEngine::create(*module);
  if (!engine)
    return engine.takeError();
  std::vector<std::string> callStubs;
  module->walk([&](mlir::LLVM::LLVMFuncOp f) {
    if (f.isExternal() && f.getName().starts_with("__kraftwerk_call") &&
        f.getName() != "__kraftwerk_call_state")
      callStubs.push_back(f.getName().str());
  });
  (*engine)->registerSymbols([&](orc::MangleAndInterner interner) {
    orc::SymbolMap map;
    map[interner("__kraftwerk_call_state")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkA64CallState),
        JITSymbolFlags::Exported};
    map[interner("__kraftwerk_syscall")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkA64Syscall),
        JITSymbolFlags::Exported};
    map[interner("__kraftwerk_jump_indirect")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkA64JumpIndirect),
        JITSymbolFlags::Exported};
    map[interner("__kraftwerk_a64_aese")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkA64Aese),
        JITSymbolFlags::Exported};
    map[interner("__kraftwerk_a64_aesd")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkA64Aesd),
        JITSymbolFlags::Exported};
    map[interner("__kraftwerk_a64_aesmc")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkA64Aesmc),
        JITSymbolFlags::Exported};
    map[interner("__kraftwerk_a64_aesimc")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkA64Aesimc),
        JITSymbolFlags::Exported};
    map[interner("__kraftwerk_a64_pmull")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkA64Pmull),
        JITSymbolFlags::Exported};
    for (const std::string &n : callStubs)
      map[interner(n)] = {orc::ExecutorAddr::fromPtr(&kraftwerkA64CallOut),
                          JITSymbolFlags::Exported};
    return map;
  });
  auto fnAddr = (*engine)->lookup((name + ".state").str());
  if (!fnAddr)
    return fnAddr.takeError();
  Jitted j;
  j.fn = reinterpret_cast<void (*)(void *)>(*fnAddr);
  j.engine = std::move(*engine);
  return j;
}

struct Region {
  uint64_t addr, size;
  std::vector<uint8_t> initial;
  bool emulatorOnly = false; // below mmap_min_addr: Unicorn's own memory
};

class Harness {
public:
  Harness(const BinaryImage &img, const A64Options &o,
          uint64_t stackSize = 1 << 20)
      : image(img), opts(o), rng(o.seed), kStackSize(stackSize) {}
  ~Harness() {
    if (uc)
      uc_close(uc);
  }

  bool setup() {
    if (uc_open(UC_ARCH_ARM64, UC_MODE_ARM, &uc) != UC_ERR_OK)
      return fail("unicorn init failed");
    // The newest CPU Unicorn has (LSE atomics, etc.).
    if (uc_ctl_set_cpu_model(uc, UC_CPU_ARM64_MAX) != UC_ERR_OK)
      return fail("cannot select the unicorn CPU model");
    for (const auto &seg : image.segments()) {
      uint64_t lo = seg.addr & ~(kPage - 1);
      uint64_t hi = (seg.addr + seg.bytes.size() + kPage - 1) & ~(kPage - 1);
      if (!regions.empty() && lo < regions.back().addr + regions.back().size)
        lo = regions.back().addr + regions.back().size;
      // Shared objects are linked at 0, so their first pages (.rodata
      // included) can lie below the lowest address this process may map
      // (vm.mmap_min_addr). Unicorn gets its own copy of those; the lifted
      // code mostly reads them through folded constants, and a load it
      // does make there faults (reported as a lifted fault).
      if (lo < hi && lo < minHostAddr()) {
        uint64_t top = std::min(hi, minHostAddr());
        if (uc_mem_map(uc, lo, top - lo, UC_PROT_ALL) != UC_ERR_OK)
          return fail("cannot map 0x" + utohexstr(lo) + " in unicorn");
        regions.push_back({lo, top - lo, std::vector<uint8_t>(top - lo), true});
        lo = top;
      }
      if (lo < hi) {
        if (!mapBoth(lo, hi - lo))
          return false;
        regions.push_back({lo, hi - lo, std::vector<uint8_t>(hi - lo)});
      }
    }
    for (const auto &seg : image.segments())
      for (auto &r : regions)
        for (uint64_t i = 0; i < seg.bytes.size(); ++i) {
          uint64_t a = seg.addr + i;
          if (a >= r.addr && a < r.addr + r.size)
            r.initial[a - r.addr] = seg.bytes[i];
        }
    stack = allocBoth(kStackSize);
    scratch = allocBoth(kScratchSize);
    fakeScratchLo = scratch;
    fakeScratchHi = scratch + kScratchSize;
    // svc #0 runs the fake kernel (the lifted code calls the same one).
    uc_hook intr;
    uc_hook_add(
        uc, &intr, UC_HOOK_INTR,
        (void *)+[](uc_engine *u, uint32_t intno, void *) {
          uint64_t a[6], nr;
          for (unsigned i = 0; i < 6; ++i)
            uc_reg_read(u, UC_ARM64_REG_X0 + i, &a[i]);
          uc_reg_read(u, UC_ARM64_REG_X8, &nr);
          uint64_t r = fakeSyscall(nr, a);
          uc_reg_write(u, UC_ARM64_REG_X0, &r);
        },
        nullptr, 1, 0);
    return stack && scratch;
  }

  enum Outcome { Ok, Mismatch, Skipped, Incomplete };

  /// Register choice for forms: random, small, or a pointer into scratch.
  void randomizeForForms(State &in) {
    for (unsigned i = 0; i <= 30; ++i) {
      // Values at the flag boundaries (carry/overflow at 32 and 64 bits).
      static const uint64_t edges[] = {
          0, 1, 2, ~0ull, ~0ull - 1, 0x7fffffffffffffffull,
          0x8000000000000000ull, 0x8000000000000001ull, 0x7fffffff,
          0x80000000, 0x80000001, 0xffffffff, 0xfffffffe, 0x100000000ull,
          0xffffffff7fffffffull, 0xffffffff80000000ull};
      unsigned k = rng() % 24;
      if (k >= 20)
        in.x[i] = edges[rng() % std::size(edges)];
      else if (k < 5)
        in.x[i] = rng();
      else if (k < 12)
        in.x[i] = rng() % 64;
      else
        in.x[i] = scratch + kScratchSize / 2 + (rng() % 512) - 256;
    }
  }

  /// One trial from a random state. `flagsLive`: compare NZCV.
  Outcome trial(uint64_t entry, void (*lifted)(void *),
                ArrayRef<std::string> argKinds, unsigned n, bool formsMode,
                bool keepLr = true) {
    bool nanTolerant = formsMode || llvm::is_contained(argKinds, "nan");
    State in{};
    for (auto &x : in.x)
      x = rng();
    for (auto &f : in.flags)
      f = rng() & 1;
    for (auto &v : in.v)
      for (auto &b : v)
        b = rng();
    in.tpidr = scratch + kScratchSize / 4;
    if (formsMode) {
      randomizeForForms(in);
      // FP edge values in a third of the vector registers: signed zeros,
      // infinities, NaNs, halves (rounding ties), integer boundaries.
      static const double dEdges[] = {
          0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 1e300, -1e300,
          INFINITY, -INFINITY, NAN, 2147483647.0, 2147483648.0,
          -2147483648.0, -2147483649.0, 4294967295.0, 4294967296.0,
          9223372036854775807.0, -9223372036854775808.0,
          18446744073709551616.0, 1e-310, 3.0e9, -0.75};
      for (auto &v : in.v) {
        unsigned k = rng() % 6;
        if (k >= 2)
          continue;
        double d = dEdges[rng() % std::size(dEdges)];
        if (k == 0) {
          std::memcpy(v, &d, 8);
        } else {
          float f = float(d);
          std::memcpy(v, &f, 4);
        }
      }
    }
    // Integer kinds fill x0-x7 in order, `d`/`s` (a double/float in
    // [-1000, 1000) or an edge value) fill v0-v7 in order.
    unsigned xi = 0, vi = 0;
    for (size_t i = 0; i < argKinds.size(); ++i) {
      StringRef k = argKinds[i];
      if (k == "nan")
        continue;
      if (k == "d" || k == "s") {
        if (vi >= 8)
          continue;
        // NaN only with `nan` (NaN results stored to memory are compared
        // exactly, and their payloads are not modelled).
        static const double fedges[] = {0.0, -0.0, 0.5, -2.5, INFINITY,
                                        2147483648.0, 1e20, -1e-40, NAN};
        size_t nEdges = std::size(fedges) - (nanTolerant ? 0 : 1);
        double d = rng() % 5 ? (double(int64_t(rng() % 2000000)) - 1e6) /
                                   1000.0
                             : fedges[rng() % nEdges];
        std::memset(in.v[vi], 0, 16);
        if (k == "d") {
          std::memcpy(in.v[vi], &d, 8);
        } else {
          float f = float(d);
          std::memcpy(in.v[vi], &f, 4);
        }
        ++vi;
        continue;
      }
      if (xi >= 8)
        continue;
      static const uint64_t edgeArgs[] = {
          0, 1, ~0ull, 0x7fffffffffffffffull, 0x8000000000000000ull,
          0x7fffffff, 0x80000000, 0xffffffff, 0x100000000ull, 2};
      uint64_t &x = in.x[xi++];
      if (k == "small")
        x = rng() % 64;
      else if (k.starts_with("0x"))
        k.drop_front(2).getAsInteger(16, x);
      else if (k == "edge")
        x = rng() % 4 ? edgeArgs[rng() % std::size(edgeArgs)] : rng();
      else if (k == "ptr")
        x = scratch + kScratchSize / 2 + 8 * (rng() % 64);
    }
    uint64_t sp = (stack + kStackSize / 2) & ~uint64_t(15);
    in.x[kSpIdx] = sp;
    // Forms: only branches and returns reach the ret through x30; other
    // forms stop after the instruction and the add (count 2), so x30 is
    // an ordinary operand there.
    if (!formsMode || keepLr)
      in.x[30] = kReturnAddr;
    std::vector<uint8_t> scratchInit(kScratchSize);
    for (auto &b : scratchInit)
      b = rng();

    // Reference run.
    resetMemory(scratchInit);
    for (unsigned i = 0; i <= kNumXRegs; ++i)
      uc_reg_write(uc, ucX(i), &in.x[i]);
    uint64_t nzcv = 0;
    for (unsigned i = 0; i < kNumFlags; ++i)
      nzcv |= uint64_t(in.flags[i] & 1) << (31 - i);
    uc_reg_write(uc, UC_ARM64_REG_NZCV, &nzcv);
    uint64_t fpcr = 0;
    uc_reg_write(uc, UC_ARM64_REG_FPCR, &fpcr);
    for (unsigned i = 0; i < kNumVRegs; ++i)
      uc_reg_write(uc, UC_ARM64_REG_Q0 + i, in.v[i]);
    uc_reg_write(uc, UC_ARM64_REG_TPIDR_EL0, &in.tpidr);
    uc_err e = formsMode ? uc_emu_start(uc, entry, kReturnAddr, 0, 2)
                         : uc_emu_start(uc, entry, kReturnAddr, 0, 50'000'000);
    uint64_t pc = 0;
    uc_reg_read(uc, UC_ARM64_REG_PC, &pc);
    if (e == UC_ERR_EXCEPTION || pc == entry)
      return Skipped; // the instruction itself faulted (brk, udf, svc)
    if (e != UC_ERR_OK) {
      if (formsMode && (e == UC_ERR_READ_UNMAPPED ||
                        e == UC_ERR_WRITE_UNMAPPED ||
                        e == UC_ERR_FETCH_UNMAPPED ||
                        e == UC_ERR_READ_UNALIGNED ||
                        e == UC_ERR_WRITE_UNALIGNED ||
                        e == UC_ERR_FETCH_UNALIGNED))
        return Skipped; // random addresses
      return mismatch(formatv("trial {0}: unicorn: {1} at {2:x}", n,
                              uc_strerror(e), pc)
                          .str());
    }
    if (!formsMode && pc != kReturnAddr)
      return mismatch(formatv("trial {0}: unicorn stopped at {1:x}", n, pc)
                          .str());
    State hw{};
    for (unsigned i = 0; i <= kNumXRegs; ++i)
      uc_reg_read(uc, ucX(i), &hw.x[i]);
    uc_reg_read(uc, UC_ARM64_REG_NZCV, &nzcv);
    for (unsigned i = 0; i < kNumFlags; ++i)
      hw.flags[i] = (nzcv >> (31 - i)) & 1;
    for (unsigned i = 0; i < kNumVRegs; ++i)
      uc_reg_read(uc, UC_ARM64_REG_Q0 + i, hw.v[i]);
    uc_reg_read(uc, UC_ARM64_REG_TPIDR_EL0, &hw.tpidr);
    std::vector<uint8_t> hwStack(kStackSize), hwScratch(kScratchSize);
    uc_mem_read(uc, stack, hwStack.data(), kStackSize);
    uc_mem_read(uc, scratch, hwScratch.data(), kScratchSize);

    // Lifted run from the same memory.
    resetMemory(scratchInit);
    State out = in;
    jmp_buf exit;
    if (int why = setjmp(exit)) {
      unresolvedExit = nullptr;
      err = why == 2 ? formatv("trial {0}: the lift called out", n).str()
                     : formatv("trial {0}: reached an unresolved jump to {1:x}",
                               n, unresolvedTarget)
                           .str();
      return Incomplete;
    }
    unresolvedExit = &exit;
    bridgeError.clear();
    activeHarness = this;
    if (int sig = sigsetjmp(liftedFault, 1)) {
      unresolvedExit = nullptr;
      return mismatch(
          formatv("trial {0}: the lifted code faulted (signal {1}); the "
                  "reference did not",
                  n, sig)
              .str());
    }
    struct sigaction sa {}, oldSegv{}, oldBus{};
    sa.sa_handler = onLiftedFault;
    sigaction(SIGSEGV, &sa, &oldSegv);
    sigaction(SIGBUS, &sa, &oldBus);
    liftedFaultArmed = 1;
    lifted(&out);
    liftedFaultArmed = 0;
    sigaction(SIGSEGV, &oldSegv, nullptr);
    sigaction(SIGBUS, &oldBus, nullptr);
    unresolvedExit = nullptr;
    if (!bridgeError.empty())
      return mismatch(formatv("trial {0}: {1} (the reference run passed)", n,
                              bridgeError)
                          .str());

    // With --abi, only what AAPCS64 defines at a return. Written out here,
    // independently of the lifter's ConventionInfo.
    BitVector live(kNumStateValues, true);
    bool abi = !opts.abi.empty();
    if (abi) {
      live.reset();
      for (unsigned r : {0u, 1u, 19u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u,
                         28u, 29u, kSpIdx})
        live.set(r);
      for (unsigned i = 0; i < 4; ++i)
        live.set(kVIdx0 + i);
      live.set(kTpidrIdx);
    }
    for (unsigned i = 0; i <= kNumXRegs; ++i)
      if (live[i] && out.x[i] != hw.x[i])
        return mismatch(formatv("trial {0}: {1} lifted={2:x} hw={3:x} "
                                "(input {4:x})",
                                n, i == kSpIdx ? std::string("sp")
                                               : "x" + std::to_string(i),
                                out.x[i], hw.x[i], in.x[i])
                            .str());
    static const char *const flagNames[] = {"N", "Z", "C", "V"};
    if (!abi)
      for (unsigned i = 0; i < kNumFlags; ++i)
        if ((out.flags[i] & 1) != hw.flags[i])
          return mismatch(formatv("trial {0}: {1} lifted={2} hw={3}", n,
                                  flagNames[i], out.flags[i] & 1, hw.flags[i])
                              .str());
    for (unsigned i = 0; i < kNumVRegs; ++i)
      if (live[kVIdx0 + i] && std::memcmp(out.v[i], hw.v[i], 16) &&
          !(nanTolerant && sameUpToNaN(out.v[i], hw.v[i])))
        return mismatch(formatv("trial {0}: v{1} lifted={2} hw={3}", n, i,
                                hex16(out.v[i]), hex16(hw.v[i]))
                            .str());
    if (out.tpidr != hw.tpidr)
      return mismatch(formatv("trial {0}: tpidr_el0 lifted={1:x} hw={2:x}", n,
                              out.tpidr, hw.tpidr)
                          .str());
    // With stack promotion, memory below the final sp is dead.
    size_t liveFrom = 0;
    uint64_t hsp = hw.x[kSpIdx];
    if ((abi || !opts.promoteStack.empty()) && hsp > stack &&
        hsp <= stack + kStackSize)
      liveFrom = hsp - stack;
    if (auto d = firstDiff(stack, hwStack, liveFrom))
      return mismatch(formatv("trial {0}: stack differs at {1:x}", n, *d).str());
    if (auto d = firstDiff(scratch, hwScratch))
      return mismatch(
          formatv("trial {0}: memory differs at {1:x}", n, *d).str());
    return Ok;
  }

  const std::string &error() const { return err; }

  /// The call bridge: runs `target` in Unicorn from the state in `buf`
  /// (16-byte slots in state order) until it returns to x30, and writes
  /// the state back.
  void bridge(uint64_t target, uint8_t *buf) {
    auto slot = [&](unsigned i) { return buf + 16 * i; };
    for (unsigned i = 0; i <= kNumXRegs; ++i)
      uc_reg_write(uc, ucX(i), slot(i));
    uint64_t nzcv = 0;
    for (unsigned i = 0; i < kNumFlags; ++i)
      nzcv |= uint64_t(*slot(kFlagIdx0 + i) & 1) << (31 - i);
    uc_reg_write(uc, UC_ARM64_REG_NZCV, &nzcv);
    for (unsigned i = 0; i < kNumVRegs; ++i)
      uc_reg_write(uc, UC_ARM64_REG_Q0 + i, slot(kVIdx0 + i));
    uc_reg_write(uc, UC_ARM64_REG_TPIDR_EL0, slot(kTpidrIdx));
    uint64_t lr;
    std::memcpy(&lr, slot(30), 8);
    uc_err e = uc_emu_start(uc, target, lr, 0, 50'000'000);
    uint64_t pc = 0;
    uc_reg_read(uc, UC_ARM64_REG_PC, &pc);
    if (bridgeError.empty() && (e != UC_ERR_OK || pc != lr))
      bridgeError = formatv("call to {0:x}: {1}", target,
                            e != UC_ERR_OK ? std::string(uc_strerror(e))
                                           : "did not return")
                        .str();
    for (unsigned i = 0; i <= kNumXRegs; ++i)
      uc_reg_read(uc, ucX(i), slot(i));
    uc_reg_read(uc, UC_ARM64_REG_NZCV, &nzcv);
    for (unsigned i = 0; i < kNumFlags; ++i)
      *slot(kFlagIdx0 + i) = (nzcv >> (31 - i)) & 1;
    for (unsigned i = 0; i < kNumVRegs; ++i)
      uc_reg_read(uc, UC_ARM64_REG_Q0 + i, slot(kVIdx0 + i));
    uc_reg_read(uc, UC_ARM64_REG_TPIDR_EL0, slot(kTpidrIdx));
  }
  std::string bridgeError;

  /// Forms mode: replaces the first region by a page of `ret`s with `insn`
  /// at `at`, and `add x16, x16, #1` after it (so a fall-through differs
  /// from a branch to the ret two instructions on).
  void setCode(uint64_t at, uint32_t insn) {
    Region &r = regions[0];
    for (size_t i = 0; i + 4 <= r.size; i += 4)
      std::memcpy(&r.initial[i], &kRet, 4);
    uint32_t addX16 = 0x91000610; // add x16, x16, #1
    std::memcpy(&r.initial[at - r.addr], &insn, 4);
    std::memcpy(&r.initial[at - r.addr + 4], &addX16, 4);
  }

private:
  bool fail(const std::string &m) {
    err = m;
    return false;
  }
  Outcome mismatch(const std::string &m) {
    err = m;
    return Mismatch;
  }

  static uint64_t minHostAddr() {
    static uint64_t v = [] {
      uint64_t m = 0x10000;
      if (FILE *f = fopen("/proc/sys/vm/mmap_min_addr", "r")) {
        unsigned long long x;
        if (fscanf(f, "%llu", &x) == 1)
          m = (x + kPage - 1) & ~(kPage - 1);
        fclose(f);
      }
      return m;
    }();
    return v;
  }

  bool mapBoth(uint64_t addr, uint64_t size) {
    void *p = mmap(reinterpret_cast<void *>(addr), size,
                   PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED || p != reinterpret_cast<void *>(addr))
      return fail("cannot map 0x" + utohexstr(addr) + " in this process");
    if (uc_mem_map_ptr(uc, addr, size, UC_PROT_ALL, p) != UC_ERR_OK)
      return fail("cannot map 0x" + utohexstr(addr) + " in unicorn");
    return true;
  }

  uint64_t allocBoth(uint64_t size) {
    void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      fail("mmap failed");
      return 0;
    }
    uint64_t a = reinterpret_cast<uint64_t>(p);
    if (uc_mem_map_ptr(uc, a, size, UC_PROT_ALL, p) != UC_ERR_OK) {
      fail("cannot map scratch in unicorn");
      return 0;
    }
    return a;
  }

  void resetMemory(const std::vector<uint8_t> &scratchInit) {
    for (const Region &r : regions) {
      if (r.emulatorOnly)
        uc_mem_write(uc, r.addr, r.initial.data(), r.size);
      else
        std::memcpy(reinterpret_cast<void *>(r.addr), r.initial.data(), r.size);
      uc_ctl_remove_cache(uc, r.addr, r.addr + r.size);
    }
    std::memset(reinterpret_cast<void *>(stack), 0, kStackSize);
    std::memcpy(reinterpret_cast<void *>(scratch), scratchInit.data(),
                kScratchSize);
  }

  std::optional<uint64_t> firstDiff(uint64_t host,
                                    const std::vector<uint8_t> &hw,
                                    size_t from = 0) {
    const uint8_t *p = reinterpret_cast<const uint8_t *>(host);
    for (size_t i = from; i < hw.size(); ++i)
      if (p[i] != hw[i])
        return host + i;
    return std::nullopt;
  }

  const BinaryImage &image;
  const A64Options &opts;
  std::mt19937_64 rng;
  const uint64_t kStackSize;
  uc_engine *uc = nullptr;
  std::vector<Region> regions;
  uint64_t stack = 0, scratch = 0;
  std::string err;
};

void kraftwerkA64CallState(uint64_t target, uint8_t *buf) {
  activeHarness->bridge(target, buf);
}

} // namespace

int kraftwerk::runA64Functions(mlir::MLIRContext &ctx, const BinaryImage &image,
                               ArrayRef<std::string> funcs,
                               const A64Options &o) {
  Harness harness(image, o);
  if (!harness.setup()) {
    errs() << harness.error() << "\n";
    return 2;
  }
  unsigned failures = 0;
  for (const std::string &spec : funcs) {
    auto [name, kindStr] = StringRef(spec).split(':');
    SmallVector<StringRef> kindRefs;
    if (!kindStr.empty())
      kindStr.split(kindRefs, ',');
    std::vector<std::string> kinds;
    for (StringRef k : kindRefs)
      kinds.push_back(k.str());
    std::optional<uint64_t> addr = image.symbolAddress(name);
    uint64_t hexAddr = 0;
    if (!addr && name.starts_with("0x") &&
        !name.drop_front(2).getAsInteger(16, hexAddr))
      addr = hexAddr;
    if (!addr) {
      outs() << "FAIL " << name << ": unknown symbol\n";
      ++failures;
      continue;
    }
    auto j = liftAndJit(ctx, image, *addr, name, o);
    if (!j) {
      outs() << "FAIL " << name << ": " << toString(j.takeError()) << "\n";
      ++failures;
      continue;
    }
    bool ok = true;
    unsigned compared = 0, incomplete = 0;
    std::string incompleteWhy;
    for (unsigned t = 0; t < o.trials && ok; ++t) {
      auto r = harness.trial(*addr, j->fn, kinds, t, /*formsMode=*/false);
      ok = r != Harness::Mismatch;
      compared += r == Harness::Ok;
      if (r == Harness::Incomplete && !incomplete++)
        incompleteWhy = harness.error();
    }
    if (ok) {
      outs() << "PASS " << name << " (" << o.trials << " trials";
      if (compared != o.trials)
        outs() << ", " << compared << " compared";
      if (incomplete)
        outs() << ", " << incomplete << " incomplete: " << incompleteWhy;
      outs() << ")\n";
    } else {
      outs() << "FAIL " << name << ": " << harness.error() << "\n";
      ++failures;
    }
  }
  return failures ? 1 : 0;
}

int kraftwerk::runA64Forms(mlir::MLIRContext &ctx, const A64Options &o) {
  Decoder &dec = Decoder::get();
  // Opcodes with a semantic.
  std::set<unsigned> supported;
  for (const char *const *n = kSupportedOpcodes; *n; ++n)
    if (auto opc = dec.opcodeNamed(*n))
      supported.insert(*opc);
  std::optional<Regex> re;
  if (!o.filter.empty())
    re.emplace("^(" + o.filter + ")$");

  // Sample encodings: random words, kept per opcode (up to `variants`).
  constexpr uint64_t kCode = 0x40000000, kCodeSize = 1 << 21;
  constexpr uint64_t kAt = kCode + kCodeSize / 2;
  std::mt19937_64 rng(o.seed);
  std::map<std::string, std::vector<uint32_t>> samples;
  // Phase 1 decodes random words; phase 2 mutates decodable words found so
  // far (flips 1-3 bits in bits 10-31, fresh register fields), which finds
  // encodings with many fixed bits (hints, one-source data processing,
  // acquire/release) that random words almost never hit.
  std::vector<uint32_t> pool;
  auto consider = [&](uint32_t w) {
    uint8_t bytes[4];
    std::memcpy(bytes, &w, 4);
    MCInst inst;
    if (!dec.decode(bytes, kAt, inst) || !supported.count(inst.getOpcode()))
      return;
    if (pool.size() < 1'000'000)
      pool.push_back(w);
    std::string name = dec.opcodeName(inst.getOpcode()).str();
    if (re && !re->match(name))
      return;
    // Calls leave the function; their targets cannot be lifted alone.
    const MCInstrDesc &d = dec.desc(inst.getOpcode());
    if (d.isCall() || (d.isIndirectBranch() && !d.isReturn()))
      return;
    // A return through another register than x30 continues at a random
    // address in the reference run.
    if (d.isReturn() && inst.getNumOperands() && inst.getOperand(0).isReg() &&
        dec.reg(inst.getOperand(0).getReg()).idx != 30)
      return;
    // A store-exclusive without a preceding load-exclusive fails on
    // hardware (no exclusive monitor); the semantics model the compiled
    // ldxr/stxr loop, where it succeeds. Tested in function mode instead.
    if (StringRef(name).starts_with("STXR") ||
        StringRef(name).starts_with("STLXR") ||
        StringRef(name).starts_with("STXP") ||
        StringRef(name).starts_with("STLXP"))
      return;
    // Unicorn (QEMU 5) computes narrow (w/h/b) LDSMAX/LDSMIN wrongly;
    // qemu-aarch64 agrees with the semantics (test/Lift/aarch64-qemu.test).
    if ((StringRef(name).starts_with("LDSMAX") ||
         StringRef(name).starts_with("LDSMIN")) &&
        !StringRef(name).ends_with("X"))
      return;
    // Branch targets must lie in the page of rets.
    if (auto t = dec.branchTarget(inst, kAt))
      if (*t < kCode || *t >= kCode + kCodeSize)
        return;
    auto &v = samples[name];
    if (v.size() < o.variants && !llvm::is_contained(v, w))
      v.push_back(w);
  };
  // Fixed encodings random words do not reach: hints, barriers, returns.
  for (uint32_t w : {0xd503201fu, 0xd503233fu, 0xd50323bfu, 0xd503237fu,
                     0xd50323ffu, 0xd503231fu, 0xd503235fu, 0xd503239fu,
                     0xd50323dfu, 0xd50320ffu, 0xd503305fu, 0xd5033bbfu,
                     0xd5033f9fu, 0xd5033fdfu, 0xd65f03c0u, 0xd65f0bffu,
                     0xd65f0fffu, 0xd503245fu,
                     // clz/cls/rbit/rev x/w, ldar/ldaxr/ldxr/ldapr, stlr
                     0xdac01020u, 0x5ac01020u, 0xdac01420u, 0x5ac01420u,
                     0xdac00020u, 0x5ac00020u, 0xdac00c20u, 0x5ac00820u,
                     0xdac00420u, 0x5ac00420u, 0xdac00820u, 0xc8dffc20u,
                     0x88dffc20u, 0x48dffc20u, 0x08dffc20u, 0xc85ffc20u,
                     0x885ffc20u, 0x485ffc20u, 0x085ffc20u, 0xc85f7c20u,
                     0x885f7c20u, 0x485f7c20u, 0x085f7c20u, 0xf8bfc020u,
                     0xb8bfc020u, 0x38bfc020u, 0xc89ffc20u, 0x889ffc20u,
                     0x489ffc20u, 0x089ffc20u,
                     // mrs/msr tpidr_el0, nzcv; mrs fpcr, dczid_el0
                     0xd53bd040u, 0xd51bd040u, 0xd53b4200u, 0xd51b4200u,
                     0xd53b4400u, 0xd53b00e0u})
  {
    consider(w);
    for (unsigned k = 0; k < 64; ++k) // with other registers
      consider((w & ~0x3ffu) | (uint32_t(rng()) & 0x3ff));
  }
  for (unsigned i = 0; i < o.samples / 2; ++i)
    consider(uint32_t(rng()));
  for (unsigned i = 0; i < o.samples / 2 && !pool.empty(); ++i) {
    uint32_t w = pool[rng() % pool.size()];
    unsigned flips = 1 + rng() % 3;
    for (unsigned k = 0; k < flips; ++k)
      w ^= 1u << (10 + rng() % 22);
    w = (w & ~0x3ffu) | (uint32_t(rng()) & 0x3ff);
    consider(w);
  }

  // One image: a page of rets at kCode.
  BinaryImage::Segment seg;
  seg.addr = kCode;
  seg.bytes.assign(kCodeSize, 0);
  for (size_t i = 0; i < kCodeSize; i += 4)
    std::memcpy(&seg.bytes[i], &kRet, 4);
  seg.executable = true;
  BinaryImage image = BinaryImage::fromBytes(kCode, seg.bytes,
                                             BinaryImage::Arch::AArch64);
  Harness harness(image, o, /*stackSize=*/1 << 16);
  if (!harness.setup()) {
    errs() << harness.error() << "\n";
    return 2;
  }
  unsigned forms = 0, failed = 0, skippedForms = 0;
  for (auto &[name, words] : samples) {
    for (uint32_t w : words) {
      ++forms;
      uint8_t bytes[4];
      std::memcpy(bytes, &w, 4);
      std::vector<uint8_t> code(seg.bytes);
      std::memcpy(&code[kAt - kCode], &w, 4);
      uint32_t addX16 = 0x91000610;
      std::memcpy(&code[kAt - kCode + 4], &addX16, 4);
      BinaryImage formImage =
          BinaryImage::fromBytes(kCode, code, BinaryImage::Arch::AArch64);
      MCInst inst;
      dec.decode(bytes, kAt, inst);
      std::string text = dec.print(inst, kAt);
      auto j = liftAndJit(ctx, formImage, kAt, "form", o);
      if (!j) {
        std::string why = toString(j.takeError());
        if (StringRef(why).contains("not modelled")) {
          ++skippedForms; // e.g. system registers
          continue;
        }
        outs() << "FAIL " << name << " [" << text << "] "
               << formatv("{0:x-8}", w) << ": " << why << "\n";
        ++failed;
        continue;
      }
      harness.setCode(kAt, w);
      unsigned compared = 0;
      bool ok = true;
      const MCInstrDesc &d = dec.desc(inst.getOpcode());
      bool keepLr = d.isBranch() || d.isReturn();
      for (unsigned t = 0; t < o.trials && ok; ++t) {
        auto r = harness.trial(kAt, j->fn, {}, t, /*formsMode=*/true, keepLr);
        if (r == Harness::Mismatch || r == Harness::Incomplete) {
          ok = false;
          outs() << "FAIL " << name << " [" << text << "] "
                 << formatv("{0:x-8}", w) << ": " << harness.error() << "\n";
        }
        compared += r == Harness::Ok;
      }
      if (!ok) {
        ++failed;
        continue;
      }
      if (!compared)
        ++skippedForms;
      if (o.verbose)
        outs() << "ok   " << name << " [" << text << "] (" << compared
               << " compared)\n";
    }
  }
  unsigned noSample = 0;
  for (const char *const *n = kSupportedOpcodes; *n; ++n)
    if ((!re || re->match(*n)) && !samples.count(*n))
      ++noSample;
  outs() << forms << " encodings of " << samples.size() << " opcodes, "
         << failed << " failed, " << skippedForms
         << " never compared (every trial faulted); " << noSample
         << " opcodes with a semantic got no sample\n";
  return failed ? 1 : 0;
}
