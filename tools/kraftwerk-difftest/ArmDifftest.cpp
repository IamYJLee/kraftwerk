//===- ArmDifftest.cpp - Lifted ARMv7 code vs. Unicorn ARM ----------------===//
//
// The ARMv7 side of kraftwerk-difftest (built with an LLVM that has the
// ARM target):
//
//   kraftwerk-difftest ARM-BINARY --func=NAME[:ARGKINDS] [--abi=aapcs]
//
// The function is lifted (with the state wrapper), JIT-compiled for this
// host and run against the original bytes in Unicorn (Cortex-A15, A32 or
// T32 as the image says) from the same random state: r0-r14, N Z C V Q,
// d0-d31, tpidruro, the stack and a scratch buffer must match. ARGKINDS
// apply to r0-r3 (`any`, `small` 0..63, `ptr` into the scratch buffer,
// `0xADDR`). Stack, scratch and the image are mapped at the same addresses
// (below 4 GiB) in this process and in Unicorn.
//
//===----------------------------------------------------------------------===//

#include "A64Difftest.h"

#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Target/ARM/Decoder.h"
#include "kraftwerk/Target/ARM/Lifter.h"
#include "kraftwerk/Target/Common/Convention.h"
#include "kraftwerk/Target/X86/Passes.h"
#include "kraftwerk/Target/X86/Resolve.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCInstrDesc.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <unicorn/unicorn.h>

#include <csetjmp>
#include <cmath>
#include <csignal>
#include <cstring>
#include <map>
#include <random>
#include <sys/mman.h>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::arm;

namespace {

constexpr uint64_t kPage = 0x1000;
constexpr uint64_t kScratchSize = 1 << 16;
constexpr uint64_t kStackSize = 1 << 20;
constexpr uint64_t kReturnAddr = 0xdead0000;

struct State {
  uint64_t r[kNumGPRs];
  uint8_t flags[kNumFlags];
  uint8_t pad[16 - kNumFlags];
  uint64_t d[kNumD];
  uint64_t tpidr;
};
static_assert(offsetof(State, flags) == StateLayout::flag(0), "layout");
static_assert(offsetof(State, d) == StateLayout::d(0), "layout");
static_assert(offsetof(State, tpidr) == StateLayout::tpidr, "layout");

int ucR(unsigned i) {
  return i < 13 ? UC_ARM_REG_R0 + i : i == 13 ? UC_ARM_REG_SP : UC_ARM_REG_LR;
}

/// Equal at one float width (16, 32 or 64-bit lanes), or NaN on both
/// sides lane by lane: NaN payloads are not modelled.
bool sameUpToNaN(uint64_t a, uint64_t b) {
  for (unsigned w : {16u, 32u, 64u}) {
    unsigned ew = w == 16 ? 5 : w == 32 ? 8 : 11, fw = w - ew - 1;
    bool ok = true, any = false;
    for (unsigned off = 0; off < 64 && ok; off += w) {
      uint64_t m = w == 64 ? ~0ull : (1ull << w) - 1;
      uint64_t x = (a >> off) & m, y = (b >> off) & m;
      if (x == y)
        continue;
      auto nan = [&](uint64_t v) {
        return ((v >> fw) & ((1ull << ew) - 1)) == (1ull << ew) - 1 &&
               (v & ((1ull << fw) - 1));
      };
      ok = nan(x) && nan(y);
      any = true;
    }
    if (ok && any)
      return true;
  }
  return false;
}

jmp_buf *unresolvedExit = nullptr;
uint64_t unresolvedTarget = 0;
extern "C" void kraftwerkArmJumpIndirect(uint64_t target) {
  if (unresolvedExit) {
    unresolvedTarget = target;
    longjmp(*unresolvedExit, 1);
  }
  errs() << "lifted code reached an unresolved jump to 0x"
         << utohexstr(target) << "\n";
  std::abort();
}
extern "C" void kraftwerkArmCallOut() {
  if (unresolvedExit)
    longjmp(*unresolvedExit, 2);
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
void kraftwerkArmCallState(uint64_t target, uint8_t *buf);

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
  if (auto c = common::parseConvention(o.abi))
    ro.stack.convention = *c;
  if (failed(o.resolve
                 ? x86::liftFunctionResolved(*module, image, addr, name, opts, ro)
                 : arm::liftFunction(*module, image, addr, name, opts)))
    return createStringError("lift failed: " + diag);
  mlir::PassManager pm(&ctx);
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  pm.addNestedPass<mlir::func::FuncOp>(x86::createFoldImageLoadsPass(image));
  if (!o.abi.empty()) {
    auto conv = common::parseConvention(o.abi);
    if (!conv || !common::isArm32(*conv))
      return createStringError("--abi needs aapcs or aapcs-vfp for ARM code");
    x86::PromoteStackOptions po{*conv};
    po.entryAlign = 8; // AAPCS: 8-byte aligned at public interfaces
    x86::addAbiPipeline(pm, po);
  }
  if (const char *dump = getenv("KRAFTWERK_DIFFTEST_DUMP")) {
    if (failed(pm.run(*module)))
      return createStringError("lowering failed: " + diag);
    std::error_code ec;
    llvm::raw_fd_ostream os(dump, ec);
    module->print(os);
    pm.clear();
  }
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
        orc::ExecutorAddr::fromPtr(&kraftwerkArmCallState),
        JITSymbolFlags::Exported};
    map[interner("__kraftwerk_jump_indirect")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkArmJumpIndirect),
        JITSymbolFlags::Exported};
    for (const std::string &n : callStubs)
      map[interner(n)] = {orc::ExecutorAddr::fromPtr(&kraftwerkArmCallOut),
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
  bool emulatorOnly = false;
};

class Harness {
public:
  Harness(const BinaryImage &img, const A64Options &o)
      : image(img), opts(o), rng(o.seed) {}
  /// Forms mode: the code region holds `fill` everywhere and `code` at `at`.
  void setCode(uint64_t at, ArrayRef<uint8_t> fill, ArrayRef<uint8_t> code) {
    Region &r = regions[0];
    for (size_t i = 0; i + fill.size() <= r.size; i += fill.size())
      std::memcpy(&r.initial[i], fill.data(), fill.size());
    std::memcpy(&r.initial[at - r.addr], code.data(), code.size());
  }
  ~Harness() {
    if (uc)
      uc_close(uc);
  }

  bool setup() {
    if (uc_open(UC_ARCH_ARM, UC_MODE_ARM, &uc) != UC_ERR_OK)
      return fail("unicorn init failed");
    uc_ctl_set_cpu_model(uc, UC_CPU_ARM_CORTEX_A15);
    for (const auto &seg : image.segments()) {
      uint64_t lo = seg.addr & ~(kPage - 1);
      uint64_t hi = (seg.addr + seg.bytes.size() + kPage - 1) & ~(kPage - 1);
      if (!regions.empty() && lo < regions.back().addr + regions.back().size)
        lo = regions.back().addr + regions.back().size;
      if (lo < hi && lo < minHostAddr()) {
        uint64_t top = std::min(hi, minHostAddr());
        if (uc_mem_map(uc, lo, top - lo, UC_PROT_ALL) != UC_ERR_OK)
          return fail("cannot map 0x" + utohexstr(lo) + " in unicorn");
        regions.push_back({lo, top - lo, std::vector<uint8_t>(top - lo), true});
        lo = top;
      }
      if (lo < hi) {
        void *p = mmap(reinterpret_cast<void *>(lo), hi - lo,
                       PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (p != reinterpret_cast<void *>(lo) ||
            uc_mem_map_ptr(uc, lo, hi - lo, UC_PROT_ALL, p) != UC_ERR_OK)
          return fail("cannot map 0x" + utohexstr(lo));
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
    stack = alloc32(kStackSize);
    scratch = alloc32(kScratchSize);
    // VFP/NEON on: CPACR cp10/cp11 full access, FPEXC.EN.
    uint32_t cpacr = 0;
    uc_reg_read(uc, UC_ARM_REG_C1_C0_2, &cpacr);
    cpacr |= 0xf << 20;
    uc_reg_write(uc, UC_ARM_REG_C1_C0_2, &cpacr);
    uint32_t fpexc = 0x40000000;
    uc_reg_write(uc, UC_ARM_REG_FPEXC, &fpexc);
    return stack && scratch;
  }

  enum Outcome { Ok, Mismatch, Skipped, Incomplete };

  Outcome trial(uint64_t entry, bool thumb, void (*lifted)(void *),
                ArrayRef<std::string> argKinds, unsigned n,
                bool formsMode = false, bool keepLr = true) {
    State in{};
    for (auto &r : in.r)
      r = uint32_t(rng());
    if (formsMode) {
      // FP edge values in a third of the d registers (as a double, or as
      // two floats): signed zeros, infinities, NaNs, halves, integer
      // boundaries, denormals.
      static const double dEdges[] = {
          0.0, -0.0, 1.0, -1.0, 0.5, 1.5, 2.5, -2.5, 1e300, -1e300,
          INFINITY, -INFINITY, NAN, 2147483647.0, 2147483648.0,
          -2147483648.0, -2147483649.0, 4294967295.0, 4294967296.0,
          65535.5, -32768.0, 32767.75, 1e-310, 3.0e9, -0.75, 1e-40};
      for (auto &d : in.d) {
        unsigned k = rng() % 6;
        if (k >= 2)
          continue;
        double x = dEdges[rng() % std::size(dEdges)];
        if (k == 0) {
          std::memcpy(&d, &x, 8);
        } else {
          float f0 = float(x), f1 = float(dEdges[rng() % std::size(dEdges)]);
          uint32_t u0, u1;
          std::memcpy(&u0, &f0, 4);
          std::memcpy(&u1, &f1, 4);
          d = uint64_t(u0) | (uint64_t(u1) << 32);
        }
      }
    }
    if (formsMode)
      for (auto &r : in.r) {
        static const uint32_t edges[] = {0, 1, 2, 0xffffffff, 0xfffffffe,
                                         0x7fffffff, 0x80000000, 0x80000001,
                                         31, 32, 33, 0xffff, 0x8000, 0x7f};
        unsigned k = rng() % 24;
        if (k >= 19)
          r = edges[rng() % std::size(edges)];
        else if (k < 5)
          r = uint32_t(rng());
        else if (k < 11)
          r = rng() % 64;
        else
          r = uint32_t(scratch + kScratchSize / 2 + (rng() % 512) - 256);
      }
    for (auto &f : in.flags)
      f = rng() & 1;
    for (auto &d : in.d)
      d = rng();
    in.tpidr = uint32_t(scratch + kScratchSize / 4);
    for (size_t i = 0; i < argKinds.size() && i < 4; ++i) {
      StringRef k = argKinds[i];
      uint64_t &r = in.r[i];
      if (k == "small")
        r = rng() % 64;
      else if (k == "ptr")
        r = uint32_t(scratch + kScratchSize / 2 + 8 * (rng() % 64));
      else if (k.starts_with("0x"))
        k.drop_front(2).getAsInteger(16, r);
    }
    uint32_t sp = uint32_t((stack + kStackSize / 2) & ~uint64_t(15));
    in.r[kSp] = sp;
    if (!formsMode || keepLr)
      in.r[kLr] = kReturnAddr;
    std::vector<uint8_t> scratchInit(kScratchSize);
    for (auto &b : scratchInit)
      b = rng();

    // Reference run.
    resetMemory(scratchInit);
    for (unsigned i = 0; i < kNumGPRs; ++i) {
      uint32_t v = uint32_t(in.r[i]);
      uc_reg_write(uc, ucR(i), &v);
    }
    writeFlags(in.flags);
    for (unsigned i = 0; i < kNumD; ++i)
      uc_reg_write(uc, UC_ARM_REG_D0 + i, &in.d[i]);
    uint32_t tp = uint32_t(in.tpidr);
    uc_reg_write(uc, UC_ARM_REG_C13_C0_3, &tp);
    uc_err e = uc_emu_start(uc, entry | (thumb ? 1 : 0), kReturnAddr, 0,
                            formsMode ? 2 : 50'000'000);
    uint32_t pc = 0;
    uc_reg_read(uc, UC_ARM_REG_PC, &pc);
    if (formsMode && (e == UC_ERR_EXCEPTION || pc == entry))
      return Skipped; // the instruction itself trapped
    if (e != UC_ERR_OK) {
      if (formsMode &&
          (e == UC_ERR_READ_UNMAPPED || e == UC_ERR_WRITE_UNMAPPED ||
           e == UC_ERR_FETCH_UNMAPPED || e == UC_ERR_READ_UNALIGNED ||
           e == UC_ERR_WRITE_UNALIGNED || e == UC_ERR_FETCH_UNALIGNED ||
           e == UC_ERR_INSN_INVALID))
        return Skipped;
      return mismatch(formatv("trial {0}: unicorn: {1} at {2:x}", n,
                              uc_strerror(e), pc)
                          .str());
    }
    if (!formsMode && (pc & ~1u) != kReturnAddr)
      return mismatch(formatv("trial {0}: unicorn stopped at {1:x}", n, pc).str());
    State hw{};
    for (unsigned i = 0; i < kNumGPRs; ++i) {
      uint32_t v = 0;
      uc_reg_read(uc, ucR(i), &v);
      hw.r[i] = v;
    }
    readFlags(hw.flags);
    for (unsigned i = 0; i < kNumD; ++i)
      uc_reg_read(uc, UC_ARM_REG_D0 + i, &hw.d[i]);
    uc_reg_read(uc, UC_ARM_REG_C13_C0_3, &tp);
    hw.tpidr = tp;
    std::vector<uint8_t> hwStack(kStackSize), hwScratch(kScratchSize);
    std::memcpy(hwStack.data(), reinterpret_cast<void *>(stack), kStackSize);
    std::memcpy(hwScratch.data(), reinterpret_cast<void *>(scratch), kScratchSize);

    // Lifted run.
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
      return mismatch(formatv("trial {0}: the lifted code faulted (signal "
                              "{1}); the reference did not",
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
      return mismatch(formatv("trial {0}: {1}", n, bridgeError).str());

    // With --abi: what AAPCS defines at a return (written out here).
    bool abi = !opts.abi.empty();
    BitVector liveR(kNumGPRs, !abi), liveD(kNumD, !abi);
    if (abi) {
      for (unsigned r : {0u, 1u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, kSp})
        liveR.set(r);
      for (unsigned d = 8; d < 16; ++d)
        liveD.set(d);
      if (opts.abi == "aapcs-vfp") // results in s0/d0 (aggregates d0-d3)
        for (unsigned d = 0; d < 4; ++d)
          liveD.set(d);
    }
    for (unsigned i = 0; i < kNumGPRs; ++i)
      if (liveR[i] && uint32_t(out.r[i]) != uint32_t(hw.r[i]))
        return mismatch(formatv("trial {0}: {1} lifted={2:x} hw={3:x} (input "
                                "{4:x})",
                                n,
                                i == kSp ? std::string("sp")
                                : i == kLr ? std::string("lr")
                                           : "r" + std::to_string(i),
                                out.r[i], hw.r[i], in.r[i])
                            .str());
    static const char *const flagNames[] = {
        "N", "Z", "C", "V", "Q", "GE0", "GE1", "GE2", "GE3",
        "FPSCR.N", "FPSCR.Z", "FPSCR.C", "FPSCR.V", "FPSCR.QC"};
    if (!abi)
      for (unsigned i = 0; i < kNumFlags; ++i)
        if ((out.flags[i] & 1) != hw.flags[i])
          return mismatch(formatv("trial {0}: {1} lifted={2} hw={3}", n,
                                  flagNames[i], out.flags[i] & 1, hw.flags[i])
                              .str());
    for (unsigned i = 0; i < kNumD; ++i)
      if (liveD[i] && out.d[i] != hw.d[i] &&
          !((formsMode || llvm::is_contained(argKinds, "nan")) &&
            sameUpToNaN(out.d[i], hw.d[i])))
        return mismatch(formatv("trial {0}: d{1} lifted={2:x} hw={3:x}", n, i,
                                out.d[i], hw.d[i])
                            .str());
    size_t liveFrom = 0;
    uint64_t hsp = uint32_t(hw.r[kSp]);
    if (abi && hsp > stack && hsp <= stack + kStackSize)
      liveFrom = hsp - stack;
    if (auto d = firstDiff(stack, hwStack, liveFrom))
      return mismatch(formatv("trial {0}: stack differs at {1:x}", n, *d).str());
    if (auto d = firstDiff(scratch, hwScratch))
      return mismatch(formatv("trial {0}: memory differs at {1:x}", n, *d).str());
    return Ok;
  }

  /// The call bridge: the callee runs in Unicorn from the state in `buf`
  /// (16-byte slots in state order) until it returns to lr.
  void bridge(uint64_t target, uint8_t *buf) {
    auto slot = [&](unsigned i) { return buf + 16 * i; };
    for (unsigned i = 0; i < kNumGPRs; ++i) {
      uint32_t v;
      std::memcpy(&v, slot(i), 4);
      uc_reg_write(uc, ucR(i), &v);
    }
    uint8_t f[kNumFlags];
    for (unsigned i = 0; i < kNumFlags; ++i)
      f[i] = *slot(kNumGPRs + i) & 1;
    writeFlags(f);
    for (unsigned i = 0; i < kNumD; ++i)
      uc_reg_write(uc, UC_ARM_REG_D0 + i, slot(kNumGPRs + kNumFlags + i));
    uint32_t lr;
    std::memcpy(&lr, slot(kLr), 4);
    bool thumb = image.isThumb(target);
    uc_err e = uc_emu_start(uc, target | (thumb ? 1 : 0), lr & ~1u, 0,
                            50'000'000);
    uint32_t pc = 0;
    uc_reg_read(uc, UC_ARM_REG_PC, &pc);
    if (bridgeError.empty() && (e != UC_ERR_OK || (pc & ~1u) != (lr & ~1u)))
      bridgeError = formatv("call to {0:x}: {1}", target,
                            e != UC_ERR_OK ? std::string(uc_strerror(e))
                                           : "did not return")
                        .str();
    for (unsigned i = 0; i < kNumGPRs; ++i) {
      uint64_t v = 0;
      uc_reg_read(uc, ucR(i), &v);
      v &= 0xffffffff;
      std::memcpy(slot(i), &v, 8);
    }
    readFlags(f);
    for (unsigned i = 0; i < kNumFlags; ++i)
      *slot(kNumGPRs + i) = f[i];
    for (unsigned i = 0; i < kNumD; ++i)
      uc_reg_read(uc, UC_ARM_REG_D0 + i, slot(kNumGPRs + kNumFlags + i));
  }
  std::string bridgeError;
  const std::string &error() const { return err; }

private:
  // N Z C V Q are CPSR bits 31..27, GE[3:0] bits 19..16; the rest
  // (mode, T) is kept.
  // FPSCR: N Z C V QC in bits 31..27 (the rest 0: round to nearest, no
  // flush to zero, default NaN off).
  static constexpr unsigned kCpsrFlags = 9;
  static unsigned cpsrBit(unsigned i) { return i < 5 ? 31 - i : 16 + (i - 5); }
  void writeFlags(const uint8_t *f) {
    uint32_t cpsr = 0;
    uc_reg_read(uc, UC_ARM_REG_CPSR, &cpsr);
    cpsr &= ~0xf80f0000u;
    for (unsigned i = 0; i < kCpsrFlags; ++i)
      cpsr |= uint32_t(f[i] & 1) << cpsrBit(i);
    uc_reg_write(uc, UC_ARM_REG_CPSR, &cpsr);
    uint32_t fpscr = 0;
    for (unsigned i = kCpsrFlags; i < kNumFlags; ++i)
      fpscr |= uint32_t(f[i] & 1) << (31 - (i - kCpsrFlags));
    uc_reg_write(uc, UC_ARM_REG_FPSCR, &fpscr);
  }
  void readFlags(uint8_t *f) {
    uint32_t cpsr = 0, fpscr = 0;
    uc_reg_read(uc, UC_ARM_REG_CPSR, &cpsr);
    uc_reg_read(uc, UC_ARM_REG_FPSCR, &fpscr);
    for (unsigned i = 0; i < kCpsrFlags; ++i)
      f[i] = (cpsr >> cpsrBit(i)) & 1;
    for (unsigned i = kCpsrFlags; i < kNumFlags; ++i)
      f[i] = (fpscr >> (31 - (i - kCpsrFlags))) & 1;
  }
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
  uint64_t alloc32(uint64_t size) {
    void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT, -1, 0);
    if (p == MAP_FAILED) {
      fail("mmap failed");
      return 0;
    }
    uint64_t a = reinterpret_cast<uint64_t>(p);
    if (uc_mem_map_ptr(uc, a, size, UC_PROT_ALL, p) != UC_ERR_OK) {
      fail("cannot map memory in unicorn");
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
  uc_engine *uc = nullptr;
  std::vector<Region> regions;
  uint64_t stack = 0, scratch = 0;
  std::string err;
};

void kraftwerkArmCallState(uint64_t target, uint8_t *buf) {
  activeHarness->bridge(target, buf);
}

/// Forms mode for one instruction set.
unsigned runForms(mlir::MLIRContext &ctx, const A64Options &o, bool thumb,
                  std::map<std::string, unsigned> &unsupported,
                  unsigned &formsOut, unsigned &opcodesOut,
                  unsigned &neverCompared) {
  Decoder &dec = Decoder::get();
  std::optional<Regex> re;
  if (!o.filter.empty())
    re.emplace("^(" + o.filter + ")$");
  constexpr uint64_t kCode = 0x40000000, kCodeSize = 1 << 20;
  constexpr uint64_t kAt = kCode + kCodeSize / 2;
  std::mt19937_64 rng(o.seed + thumb);
  // bx lr, and add r12, r12, #1 after the instruction (no flags).
  std::vector<uint8_t> fill = thumb ? std::vector<uint8_t>{0x70, 0x47}
                                    : std::vector<uint8_t>{0x1e, 0xff, 0x2f,
                                                           0xe1};
  std::vector<uint8_t> addR12 =
      thumb ? std::vector<uint8_t>{0x0c, 0xf1, 0x01, 0x0c}
            : std::vector<uint8_t>{0x01, 0xc0, 0x8c, 0xe2};

  struct Sample {
    std::vector<uint8_t> bytes;
  };
  std::map<std::string, std::vector<Sample>> samples;
  std::vector<uint32_t> pool;
  auto consider = [&](uint32_t w) {
    uint8_t bytes[4];
    std::memcpy(bytes, &w, 4);
    MCInst inst;
    unsigned size = 0;
    if (!dec.decode(ArrayRef<uint8_t>(bytes, 4), kAt + 0x1000, thumb, inst,
                    size))
      return;
    if (pool.size() < 1'000'000)
      pool.push_back(w);
    std::string name = dec.opcodeName(inst.getOpcode()).str();
    if (re && !re->match(name))
      return;
    StringRef n(name);
    const MCInstrDesc &d = dec.desc(inst.getOpcode());
    // IT starts a block the next instructions belong to; exclusive stores
    // fail without a monitor (the semantics model the compiled loop).
    if (n == "t2IT" || n.starts_with("STREX") || n.starts_with("t2STREX"))
      return;
    // UNPREDICTABLE encodings the decoder accepts (hardware differs).
    if (thumb && size == 4 &&
        (n == "t2CLZ" || n == "t2REV" || n == "t2REV16" || n == "t2REVSH" ||
         n == "t2RBIT") &&
        ((w & 0xf) != ((w >> 16) & 0xf)))
      return;
    if ((n.contains("MULL") || n.contains("MLAL")) &&
        inst.getOperand(0).getReg() == inst.getOperand(1).getReg())
      return;
    // Dual loads with writeback into a destination register.
    if ((n == "t2LDRD_PRE" || n == "t2LDRD_POST" || n == "LDRD_PRE" ||
         n == "LDRD_POST") &&
        (inst.getOperand(2).getReg() == inst.getOperand(0).getReg() ||
         inst.getOperand(2).getReg() == inst.getOperand(1).getReg()))
      return;
    // mrs reads the mode bits: Unicorn runs privileged, the semantics model
    // user mode. Tested in function mode.
    if (n == "MRS" || n == "t2MRS_AR")
      return;
    // Most significant word multiply-accumulate with Ra = pc: UNPREDICTABLE.
    if (n.starts_with("SMML") || n.starts_with("t2SMML"))
      for (unsigned i = 0; i < inst.getNumOperands(); ++i)
        if (inst.getOperand(i).isReg() &&
            dec.reg(inst.getOperand(i).getReg()).kind == RegRef::PC)
          return;
    // Load multiple with writeback into a listed base: UNKNOWN.
    if (n.contains("LDM") && n.ends_with("_UPD")) {
      unsigned base = inst.getOperand(1).getReg();
      for (unsigned i = 2; i < inst.getNumOperands(); ++i)
        if (inst.getOperand(i).isReg() && inst.getOperand(i).getReg() == base)
          return;
    }
    // vzip/vuzp/vtrn of a register with itself: UNPREDICTABLE.
    if ((n.starts_with("VZIP") || n.starts_with("VUZP") ||
         n.starts_with("VTRN")) &&
        inst.getOperand(0).getReg() == inst.getOperand(1).getReg())
      return;
    // wfi / wfe stop the emulator.
    if (n.contains("HINT") && inst.getNumOperands() && inst.getOperand(0).isImm() &&
        (inst.getOperand(0).getImm() == 2 || inst.getOperand(0).getImm() == 3))
      return;
    bool lrReturn = (n == "BX" || n == "tBX") && inst.getOperand(0).isReg() &&
                    dec.reg(inst.getOperand(0).getReg()).idx == kLr;
    if (d.isCall() || (d.isIndirectBranch() && !d.isReturn() && !lrReturn))
      return;
    // Other writes to pc continue at a random address.
    for (unsigned i = 0; i < inst.getNumOperands(); ++i) {
      const MCOperand &op = inst.getOperand(i);
      if (op.isReg() && dec.reg(op.getReg()).kind == RegRef::PC &&
          (i < d.getNumDefs() || d.mayLoad() || i >= d.getNumOperands()))
        return;
    }
    if (auto t = dec.branchTarget(inst, kAt, thumb, size))
      if (*t < kCode || *t >= kCode + kCodeSize)
        return;
    auto &v = samples[name];
    std::vector<uint8_t> b(bytes, bytes + size);
    if (v.size() < o.variants &&
        llvm::none_of(v, [&](const Sample &s) { return s.bytes == b; }))
      v.push_back({b});
  };
  auto randomWord = [&]() -> uint32_t {
    uint32_t w = uint32_t(rng());
    if (thumb) {
      // Swap halfwords: the first (low) one decides the size.
      uint16_t h1 = uint16_t(w), h2 = uint16_t(w >> 16);
      if (rng() % 2) // a 32-bit encoding half of the time
        h1 = uint16_t(0xe800 | (rng() % 0x1800));
      return uint32_t(h1) | (uint32_t(h2) << 16);
    }
    return w;
  };
  for (unsigned i = 0; i < o.samples / 2; ++i)
    consider(randomWord());
  for (unsigned i = 0; i < o.samples / 2 && !pool.empty(); ++i) {
    uint32_t w = pool[rng() % pool.size()];
    unsigned flips = 1 + rng() % 3;
    for (unsigned k = 0; k < flips; ++k)
      w ^= 1u << (rng() % (thumb ? 32 : 28));
    consider(w);
  }

  std::vector<uint8_t> page(kCodeSize);
  BinaryImage image =
      BinaryImage::fromBytes(kCode, page, BinaryImage::Arch::ARM);
  Harness harness(image, o);
  if (!harness.setup()) {
    errs() << harness.error() << "\n";
    return 1;
  }
  unsigned failed = 0;
  for (auto &[name, list] : samples) {
    bool any = false;
    for (const Sample &smp : list) {
      std::vector<uint8_t> code(kCodeSize);
      for (size_t i = 0; i + fill.size() <= kCodeSize; i += fill.size())
        std::memcpy(&code[i], fill.data(), fill.size());
      std::vector<uint8_t> at(smp.bytes);
      at.insert(at.end(), addR12.begin(), addR12.end());
      std::memcpy(&code[kAt - kCode], at.data(), at.size());
      BinaryImage formImage =
          BinaryImage::fromBytes(kCode, code, BinaryImage::Arch::ARM);
      if (thumb)
        formImage.markThumb(kAt);
      MCInst inst;
      unsigned size;
      dec.decode(smp.bytes, kAt + 0x2000, thumb, inst, size);
      dec.decode(smp.bytes, kAt, thumb, inst, size);
      std::string text = dec.print(inst, kAt, thumb);
      std::string hex;
      for (uint8_t b : smp.bytes)
        hex += formatv("{0:x-2}", unsigned(b)).str();
      auto j = liftAndJit(ctx, formImage, kAt, "form", o);
      if (!j) {
        std::string why = toString(j.takeError());
        if (StringRef(why).contains("UNPREDICTABLE"))
          continue; // this encoding only
        if (StringRef(why).contains("cannot lift") ||
            StringRef(why).contains("no semantics") ||
            StringRef(why).contains("not modelled")) {
          ++unsupported[name];
          if (getenv("KRAFTWERK_FORMS_WHY"))
            errs() << name << " [" << text << "]: " << why << "\n";
          break;
        }
        outs() << "FAIL " << name << " [" << text << "] " << hex << ": "
               << why << "\n";
        ++failed;
        continue;
      }
      if (!any) {
        any = true;
        ++opcodesOut;
      }
      ++formsOut;
      harness.setCode(kAt, fill, at);
      const MCInstrDesc &d = dec.desc(inst.getOpcode());
      bool keepLr = d.isBranch() || d.isReturn() || StringRef(name).contains("BX");
      unsigned compared = 0;
      bool ok = true;
      for (unsigned t = 0; t < o.trials && ok; ++t) {
        auto r = harness.trial(kAt, thumb, j->fn, {}, t, true, keepLr);
        if (r == Harness::Mismatch || r == Harness::Incomplete) {
          ok = false;
          outs() << "FAIL " << name << " [" << text << "] " << hex << ": "
                 << harness.error() << "\n";
        }
        compared += r == Harness::Ok;
      }
      if (!ok) {
        ++failed;
        continue;
      }
      if (!compared)
        ++neverCompared;
      if (o.verbose)
        outs() << "ok   " << name << " [" << text << "] (" << compared
               << " compared)\n";
    }
  }
  return failed;
}

} // namespace

int kraftwerk::runArmForms(mlir::MLIRContext &ctx, const A64Options &o,
                           bool thumbOnly, bool armOnly) {
  unsigned failed = 0, forms = 0, opcodes = 0, never = 0;
  std::map<std::string, unsigned> unsupported;
  if (!thumbOnly)
    failed += runForms(ctx, o, false, unsupported, forms, opcodes, never);
  if (!armOnly)
    failed += runForms(ctx, o, true, unsupported, forms, opcodes, never);
  outs() << forms << " encodings of " << opcodes << " opcodes, " << failed
         << " failed, " << never << " never compared; " << unsupported.size()
         << " opcodes without a semantic";
  if (o.verbose) {
    outs() << ":";
    for (auto &[n, c] : unsupported)
      outs() << " " << n;
  }
  outs() << "\n";
  return failed ? 1 : 0;
}

int kraftwerk::runArmFunctions(mlir::MLIRContext &ctx, const BinaryImage &image,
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
    bool thumb = image.isThumb(*addr);
    bool ok = true;
    unsigned compared = 0, incomplete = 0;
    std::string incompleteWhy;
    for (unsigned t = 0; t < o.trials && ok; ++t) {
      auto r = harness.trial(*addr, thumb, j->fn, kinds, t);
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
