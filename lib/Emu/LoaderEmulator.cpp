//===- LoaderEmulator.cpp - Run a PE's loader stub in Unicorn -------------===//
//
// The image's sections are mapped at their addresses (read/write/execute),
// with a stack and the WinEnvironment (TEB/PEB, API thunks). Every import
// slot points at a thunk. Emulation starts at the entry point, which
// returns to WinEnvironment::kExitThunk, and stops at the hand-over (see
// EmulateOptions), an API the environment does not know, an unmapped access
// or the instruction limit.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Emu/LoaderEmulator.h"
#include "kraftwerk/Emu/WinEnvironment.h"
#include "kraftwerk/Support/BinaryImage.h"

#include "llvm/Support/FormatVariadic.h"

#include <unicorn/unicorn.h>

#include <algorithm>
#include <cstring>
#include <set>

using namespace llvm;
using namespace kraftwerk;

namespace {

constexpr uint64_t kPage = 0x1000;
constexpr uint64_t kStackBase = 0x0000700000000000ull;
constexpr uint64_t kStackSize = 0x100000;

uint64_t imageBaseOf(const BinaryImage &image) {
  if (uint64_t b = image.imageBase())
    return b;
  return image.segments().empty()
             ? 0
             : image.segments().front().addr & ~(0xFFFFull);
}

struct Emulator {
  const BinaryImage &image;
  const EmulateOptions &opts;
  uc_engine *uc = nullptr;
  std::unique_ptr<WinEnvironment> env;
  LoaderRun run;
  std::set<unsigned> executedSegments;

  Emulator(const BinaryImage &img, const EmulateOptions &o)
      : image(img), opts(o) {}
  ~Emulator() {
    env.reset();
    if (uc)
      uc_close(uc);
  }

  uint64_t reg(int r) {
    uint64_t v = 0;
    uc_reg_read(uc, r, &v);
    return v;
  }

  void stop(const std::string &why, bool handedOver = false) {
    if (run.stopReason.empty()) {
      run.stopReason = why;
      run.handedOver = handedOver;
      run.stoppedAt = reg(UC_X86_REG_RIP);
    }
    uc_emu_stop(uc);
  }

  Error setup() {
    if (uc_open(UC_ARCH_X86, UC_MODE_64, &uc) != UC_ERR_OK)
      return createStringError("unicorn init failed");
    // Image sections, merged into page-aligned regions.
    std::vector<std::pair<uint64_t, uint64_t>> regions;
    for (const auto &seg : image.segments()) {
      uint64_t lo = seg.addr & ~(kPage - 1);
      uint64_t hi = (seg.addr + seg.bytes.size() + kPage - 1) & ~(kPage - 1);
      if (!regions.empty() && lo <= regions.back().second)
        regions.back().second = std::max(regions.back().second, hi);
      else
        regions.push_back({lo, hi});
    }
    for (auto [lo, hi] : regions)
      if (uc_mem_map(uc, lo, hi - lo, UC_PROT_ALL) != UC_ERR_OK)
        return createStringError(
            formatv("cannot map the image at {0:x}", lo).str());
    // The header page at the image base is not a section; map it and populate
    // with the PE header bytes so packed stubs reading their headers work.
    uint64_t base = imageBaseOf(image);
    if (base && (regions.empty() || base < regions.front().first)) {
      ArrayRef<uint8_t> hdrs = image.headerBytes();
      uint64_t hdrMap =
          std::max<uint64_t>(kPage, (hdrs.size() + kPage - 1) & ~(kPage - 1));
      if (!regions.empty() && base + hdrMap > regions.front().first)
        hdrMap = regions.front().first - base;
      uc_mem_map(uc, base, hdrMap, UC_PROT_READ | UC_PROT_WRITE);
      if (!hdrs.empty())
        uc_mem_write(uc, base, hdrs.data(),
                     std::min<size_t>(hdrs.size(), hdrMap));
    }
    for (const auto &seg : image.segments())
      uc_mem_write(uc, seg.addr, seg.bytes.data(), seg.bytes.size());
    uc_mem_map(uc, kStackBase, kStackSize, UC_PROT_READ | UC_PROT_WRITE);

    env = std::make_unique<WinEnvironment>(
        uc, base, [this](uint64_t a, uint64_t s) {
          return uc_mem_map(uc, a, s, UC_PROT_ALL) == UC_ERR_OK;
        });
    env->onStop = [this](const std::string &why) { stop(why); };
    env->commandLine = opts.commandLine;
    if (Error e = env->setup())
      return e;
    uint64_t teb = WinEnvironment::kTeb;
    uc_reg_write(uc, UC_X86_REG_GS_BASE, &teb);
    for (const auto &[slot, name] : image.importSlots()) {
      uint64_t t = env->thunkFor(name);
      uc_mem_write(uc, slot, &t, 8);
    }

    uc_hook h;
    uc_hook_add(uc, &h, UC_HOOK_BLOCK, (void *)&Emulator::onBlock, this, 1,
                0);
    uc_hook_add(uc, &h,
                UC_HOOK_MEM_READ_UNMAPPED | UC_HOOK_MEM_WRITE_UNMAPPED |
                    UC_HOOK_MEM_FETCH_UNMAPPED,
                (void *)&Emulator::onUnmapped, this, 1, 0);

    // Entry as after `call`: rsp = 8 mod 16, returning to the exit thunk.
    uint64_t sp = kStackBase + kStackSize - 0x1000 - 8;
    uint64_t ret = WinEnvironment::kExitThunk;
    uc_mem_write(uc, sp, &ret, 8);
    uc_reg_write(uc, UC_X86_REG_RSP, &sp);
    uint32_t mxcsr = 0x1f80; // the default a new thread starts with
    uc_reg_write(uc, UC_X86_REG_MXCSR, &mxcsr);
    return Error::success();
  }

  static bool onUnmapped(uc_engine *, uc_mem_type type, uint64_t addr, int,
                         int64_t, void *self) {
    auto *e = static_cast<Emulator *>(self);
    const char *kind = type == UC_MEM_FETCH_UNMAPPED  ? "fetch"
                       : type == UC_MEM_WRITE_UNMAPPED ? "write"
                                                       : "read";
    e->stop(formatv("unmapped {0} at {1:x}", kind, addr).str());
    return false;
  }

  int segmentIndex(uint64_t addr) {
    const auto &segs = image.segments();
    for (unsigned i = 0; i < segs.size(); ++i)
      if (addr >= segs[i].addr && addr < segs[i].addr + segs[i].bytes.size())
        return int(i);
    return -1;
  }

  static void onBlock(uc_engine *, uint64_t addr, uint32_t, void *self) {
    auto *e = static_cast<Emulator *>(self);
    int seg = e->segmentIndex(addr);
    if (seg < 0)
      return;
    if (e->opts.stopOnNewSection && !e->opts.stopAt && e->env->apiCalls > 0 &&
        !e->executedSegments.count(unsigned(seg))) {
      e->stop(formatv("entered a new section at {0:x}", addr).str(), true);
      return;
    }
    e->executedSegments.insert(unsigned(seg));
  }

  void collect() {
    static const int gprs[16] = {
        UC_X86_REG_RAX, UC_X86_REG_RCX, UC_X86_REG_RDX, UC_X86_REG_RBX,
        UC_X86_REG_RSP, UC_X86_REG_RBP, UC_X86_REG_RSI, UC_X86_REG_RDI,
        UC_X86_REG_R8,  UC_X86_REG_R9,  UC_X86_REG_R10, UC_X86_REG_R11,
        UC_X86_REG_R12, UC_X86_REG_R13, UC_X86_REG_R14, UC_X86_REG_R15};
    for (int i = 0; i < 16; ++i)
      uc_reg_read(uc, gprs[i], &run.registers.gpr[i]);
    uc_reg_read(uc, UC_X86_REG_EFLAGS, &run.registers.rflags);
    for (int i = 0; i < 16; ++i)
      uc_reg_read(uc, UC_X86_REG_XMM0 + i, run.registers.xmm[i]);
    uc_reg_read(uc, UC_X86_REG_FS_BASE, &run.registers.fsBase);
    uc_reg_read(uc, UC_X86_REG_GS_BASE, &run.registers.gsBase);
    // Mapped memory outside the image (stack, TEB/PEB, heap).
    uc_mem_region *regs = nullptr;
    uint32_t count = 0;
    if (uc_mem_regions(uc, &regs, &count) == UC_ERR_OK) {
      for (uint32_t i = 0; i < count; ++i) {
        uint64_t lo = regs[i].begin, hi = regs[i].end + 1;
        bool inImage = false;
        for (const auto &seg : image.segments())
          if (lo < seg.addr + seg.bytes.size() && seg.addr < hi)
            inImage = true;
        uint64_t base = imageBaseOf(image);
        if (inImage || lo == base ||
            (lo >= WinEnvironment::kThunkBase &&
             lo < WinEnvironment::kThunkBase + WinEnvironment::kThunkSize) ||
            (lo >= WinEnvironment::kModuleBase &&
             lo < WinEnvironment::kModuleBase + 0x10000000ull))
          continue;
        std::vector<uint8_t> bytes(hi - lo);
        uc_mem_read(uc, lo, bytes.data(), bytes.size());
        run.otherMemory.push_back({lo, std::move(bytes)});
      }
      uc_free(regs);
    }
    run.apiLog = env->apiLog;
    run.thunks = env->thunks();
    std::set<uint64_t> iat;
    for (const auto &[slot, name] : image.importSlots())
      iat.insert(slot);
    for (const auto &seg : image.segments()) {
      std::vector<uint8_t> bytes(seg.bytes.size());
      uc_mem_read(uc, seg.addr, bytes.data(), bytes.size());
      for (uint64_t off = (8 - seg.addr % 8) % 8; off + 8 <= bytes.size();
           off += 8) {
        uint64_t v = 0;
        std::memcpy(&v, bytes.data() + off, 8);
        auto t = run.thunks.find(v);
        if (t != run.thunks.end() && !iat.count(seg.addr + off))
          run.resolvedSlots[seg.addr + off] = t->second;
      }
      run.memory.push_back({seg.addr, std::move(bytes)});
    }
    // Pages left writable by VirtualProtect, merged into ranges.
    for (auto [page, prot] : env->pageProtection) {
      if (!(prot & (0x04 | 0x08 | 0x40 | 0x80)))
        continue;
      if (!run.writable.empty() &&
          run.writable.back().first + run.writable.back().second == page)
        run.writable.back().second += kPage;
      else
        run.writable.push_back({page, kPage});
    }
    // Probe the emulated CPU's standard CPUID leaves so static devirtualization
    // evaluates `cpuid` consistently with the loader's memory snapshot (e.g.
    // VMProtect hashes CPUID(1) into its runtime table during unpacking).
    constexpr uint64_t kProbeAddr =
        WinEnvironment::kThunkBase + WinEnvironment::kThunkSize;
    if (uc_mem_map(uc, kProbeAddr, kPage, UC_PROT_ALL) == UC_ERR_OK) {
      static const uint8_t cpuidInsn[2] = {0x0f, 0xa2};
      uc_mem_write(uc, kProbeAddr, cpuidInsn, sizeof(cpuidInsn));
      static const uint32_t leaves[] = {0, 1, 7, 0x40000000, 0x80000000,
                                        0x80000001};
      for (uint32_t leaf : leaves) {
        uint64_t eax = leaf, ecx = 0;
        uc_reg_write(uc, UC_X86_REG_RAX, &eax);
        uc_reg_write(uc, UC_X86_REG_RCX, &ecx);
        if (uc_emu_start(uc, kProbeAddr, kProbeAddr + 2, 0, 1) == UC_ERR_OK) {
          run.cpuid[leaf] = {uint32_t(reg(UC_X86_REG_RAX)),
                             uint32_t(reg(UC_X86_REG_RBX)),
                             uint32_t(reg(UC_X86_REG_RCX)),
                             uint32_t(reg(UC_X86_REG_RDX))};
        }
      }
    }
  }
};

} // namespace

Expected<LoaderRun> kraftwerk::emulateLoader(const BinaryImage &image,
                                             const EmulateOptions &opts) {
  if (!image.entryPoint())
    return createStringError("the image has no entry point");
  Emulator e(image, opts);
  if (Error err = e.setup())
    return std::move(err);
  uc_err err = uc_emu_start(e.uc, image.entryPoint(), opts.stopAt, 0,
                            opts.maxInstructions);
  if (e.run.stopReason.empty()) {
    if (opts.stopAt && e.reg(UC_X86_REG_RIP) == opts.stopAt) {
      e.run.stopReason = formatv("reached {0:x}", opts.stopAt).str();
      e.run.handedOver = true;
    } else if (err != UC_ERR_OK) {
      e.run.stopReason = std::string("unicorn: ") + uc_strerror(err);
    } else {
      e.run.stopReason = "instruction limit";
    }
    e.run.stoppedAt = e.reg(UC_X86_REG_RIP);
  }
  e.collect();
  return std::move(e.run);
}
