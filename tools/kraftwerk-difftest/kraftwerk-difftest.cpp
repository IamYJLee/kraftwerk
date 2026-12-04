//===- kraftwerk-difftest.cpp - Lifted code vs. Unicorn or the host CPU ---===//
//
//   kraftwerk-difftest BINARY --func=NAME[:ARGKINDS] ... [--trials=N]
//   kraftwerk-difftest --forms [--filter=MNEMONIC] [--trials=N]
//
// --forms encodes every instruction form in the built-in table (random
// registers, immediates and memory operands) followed by `ret`, and tests
// each one the same way, including the flags the instruction defines. VEX
// forms are derived from the legacy SSE forms.
//
// Lifts each function (with its state wrapper), lowers it to LLVM and JITs
// it, then runs it and the original bytes under Unicorn from the same random
// machine state and memory. Registers, XMM registers, the stack and a
// scratch buffer must match afterwards.
//
// ARGKINDS is a comma list for the SysV argument registers (rdi, rsi, rdx,
// rcx, r8, r9): `any` (random), `small` (0..63), `ptr` (pointer into a
// random-filled scratch buffer). Unlisted registers are random. A `nan32`
// or `nan64` entry makes XMM lanes that are NaN on both sides compare equal.
//
// Lifted code accesses memory at its real addresses, so the image segments,
// stack and scratch buffer are mapped at the same addresses in this process
// and in Unicorn.
//
// The reference is Unicorn, except with --reference=host and for VEX forms
// (Unicorn's QEMU does not execute AVX): then the original bytes run on this
// CPU through a trampoline that loads and saves the whole register state.
//
//===----------------------------------------------------------------------===//

#include "A64Difftest.h"
#include "kraftwerk/VM/Devirtualize.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Conversion/Passes.h"
#include "kraftwerk/Dialect/Mach/MachDialect.h"
#include "kraftwerk/Support/BinaryImage.h"
#include "kraftwerk/Target/X86/Lifter.h"
#include "kraftwerk/Emu/LoaderEmulator.h"
#include "kraftwerk/Emu/WinEnvironment.h"
#include "kraftwerk/Target/X86/Passes.h"
#include "kraftwerk/Target/X86/Resolve.h"
#ifdef KRAFTWERK_HAVE_SIMBA
#include "kraftwerk/MBA/MBA.h"
#endif
#include "kraftwerk/Target/X86/MachineState.h"

#include <Zydis/Zydis.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlow.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"

#include <unicorn/unicorn.h>

#include <cmath>
#include <cstring>
#include <csetjmp>
#include <random>
#include <signal.h>
#include <sys/mman.h>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::x86;

static cl::opt<std::string> inputFile(cl::Positional, cl::Optional,
                                      cl::desc("<binary>"));
static cl::list<std::string> funcs("func", cl::desc("NAME[:argkinds]"));
static cl::opt<bool> forms("forms", cl::desc("test the instruction forms"));
static cl::opt<std::string> archOpt(
    "arch", cl::desc("architecture of --forms: x86-64 (default) or aarch64"),
    cl::init("x86-64"));
static cl::opt<unsigned> samplesOpt(
    "samples", cl::init(4'000'000),
    cl::desc("--forms --arch=aarch64: random words decoded to find forms"));
static cl::opt<std::string> slice("slice", cl::desc("universal (fat) Mach-O files: the slice to load (arm64, arm64e, x86_64, ...); default arm64, then arm64e, then x86_64"));
static cl::opt<std::string> filter("filter",
                                   cl::desc("only forms of this mnemonic"));
static cl::opt<unsigned> variants("variants", cl::init(3),
                                  cl::desc("encodings per form"));
static cl::opt<bool> verbose("v", cl::desc("print every form"));
static cl::opt<unsigned> trials("trials", cl::init(100));
static cl::opt<unsigned> seed("seed", cl::init(1));
static cl::opt<bool> mbaSimplify(
    "mba", cl::desc("run mba-simplify (SiMBA) before export"));
static cl::opt<bool> emulateLoaderOpt(
    "emulate-loader",
    cl::desc("PE: run the loader stub first (see kraftwerk-lift), then test "
             "functions in the emulated Windows environment (TEB/PEB, API "
             "thunks); implies --bridge-calls"));
static cl::opt<std::string> emulateArgs(
    "emulate-args", cl::init(""),
    cl::desc("with --emulate-loader: command-line arguments of the program"));
static cl::opt<unsigned long long> emulateStopAt(
    "emulate-stop-at", cl::init(0),
    cl::desc("with --emulate-loader: run the program up to this address and "
             "test from that state (instead of the loader hand-over)"));
static cl::opt<unsigned> showSkips(
    "show-skips", cl::init(0),
    cl::desc("print why the first N skipped trials were skipped"));
static cl::opt<std::string> reference(
    "reference", cl::init("unicorn"),
    cl::desc("what the lifted code is compared with: unicorn, or host (run "
             "the original bytes on this CPU; no Windows environment, call "
             "bridge or loader emulation). VEX forms always use host"));
static cl::opt<bool> bridgeCalls(
    "bridge-calls",
    cl::desc("run callees of the tested function in Unicorn (on the same "
             "memory) instead of aborting at calls"));
static cl::opt<bool> resolve(
    "resolve", cl::desc("resolve indirect jumps and constant branches"));
static cl::opt<bool> devirtualizeOpt(
    "devirtualize",
    cl::desc("devirtualize the function (evaluate it through the "
             "interpreter it runs over constant bytecode, lib/VM) and test "
             "that; an error if it cannot be devirtualized"));
static cl::opt<bool> noVectorize(
    "no-vectorize", cl::desc("do not run mach-vectorize before export"));
static cl::opt<std::string> abi(
    "abi",
    cl::desc("apply a calling convention (sysv or win64) with stack "
             "promotion and state pruning; then only the registers the "
             "convention defines at return are compared, and not the stack "
             "below the final rsp"),
    cl::value_desc("convention"));
static cl::opt<std::string> promoteStack(
    "promote-stack",
    cl::desc("run x86-promote-stack with this convention (none, sysv, "
             "win64); the stack below the final rsp is then not compared"),
    cl::value_desc("convention"));

namespace {

sigjmp_buf x86LiftedFault;
volatile sig_atomic_t x86LiftedFaultArmed = 0;
void onX86LiftedFault(int sig) {
  if (x86LiftedFaultArmed) {
    x86LiftedFaultArmed = 0;
    siglongjmp(x86LiftedFault, sig);
  }
  signal(sig, SIG_DFL);
  raise(sig);
}

constexpr uint64_t kPage = 0x1000;
constexpr uint64_t kStackSize = 1 << 20;
constexpr uint64_t kScratchSize = 1 << 16;
constexpr uint64_t kReturnAddr = 0xdead0000;

const int kUcGpr[kNumGPRs] = {
    UC_X86_REG_RAX, UC_X86_REG_RCX, UC_X86_REG_RDX, UC_X86_REG_RBX,
    UC_X86_REG_RSP, UC_X86_REG_RBP, UC_X86_REG_RSI, UC_X86_REG_RDI,
    UC_X86_REG_R8,  UC_X86_REG_R9,  UC_X86_REG_R10, UC_X86_REG_R11,
    UC_X86_REG_R12, UC_X86_REG_R13, UC_X86_REG_R14, UC_X86_REG_R15};
const int kUcGpr32[8] = {UC_X86_REG_EAX, UC_X86_REG_ECX, UC_X86_REG_EDX,
                         UC_X86_REG_EBX, UC_X86_REG_ESP, UC_X86_REG_EBP,
                         UC_X86_REG_ESI, UC_X86_REG_EDI};
const unsigned kEflagsBit[kNumFlags] = {0, 2, 4, 6, 7, 11};
const Reg kArgRegs[] = {Reg::RDI, Reg::RSI, Reg::RDX,
                        Reg::RCX, Reg::R8,  Reg::R9};

struct alignas(16) State {
  uint64_t gpr[kNumGPRs];
  uint8_t flags[kNumFlags];
  uint8_t pad[16 - kNumFlags];
  uint8_t xmm[kNumXMMs][16];
  uint64_t seg[kNumSegs];
  uint8_t ymmh[kNumYMMHs][16]; // ymm bits 128..255
};
static_assert(sizeof(State) == StateLayout::size, "layout mismatch");
static_assert(offsetof(State, ymmh) == StateLayout::ymmh(0), "layout");
static_assert(offsetof(State, xmm) == StateLayout::xmm(0), "layout");
static_assert(offsetof(State, seg) == StateLayout::seg(0), "layout");
const int kUcSeg[kNumSegs] = {UC_X86_REG_FS_BASE, UC_X86_REG_GS_BASE};

std::string hex16(const uint8_t *p) {
  std::string s;
  for (int i = 15; i >= 0; --i)
    s += utohexstr(p[i] >> 4) + utohexstr(p[i] & 15);
  return s;
}

/// True if every `lw`-bit float lane in which `a` and `b` differ is a NaN
/// in both (NaN payloads are not modelled).
bool bothNaN(const uint8_t *a, const uint8_t *b, unsigned lw) {
  auto isNaN = [&](const uint8_t *p) {
    if (lw == 32) {
      uint32_t v;
      std::memcpy(&v, p, 4);
      return (v & 0x7f800000u) == 0x7f800000u && (v & 0x007fffffu);
    }
    uint64_t v;
    std::memcpy(&v, p, 8);
    return (v & 0x7ff0000000000000ull) == 0x7ff0000000000000ull &&
           (v & 0x000fffffffffffffull);
  };
  for (unsigned off = 0; off < 16; off += lw / 8)
    if (std::memcmp(a + off, b + off, lw / 8) &&
        !(isNaN(a + off) && isNaN(b + off)))
      return false;
  return true;
}

struct Region {
  uint64_t addr, size;
  std::vector<uint8_t> initial;
  bool emulatorOnly = false; // below mmap_min_addr: Unicorn's own memory
};

// Reaching an unresolved jump means the lift is incomplete on this path,
// not wrong: during a trial, leave the lifted code and report it.
static jmp_buf *unresolvedExit = nullptr;
static uint64_t unresolvedTarget = 0;

extern "C" void kraftwerkJumpIndirect(uint64_t target) {
  if (unresolvedExit) {
    unresolvedTarget = target;
    longjmp(*unresolvedExit, 1);
  }
  errs() << "lifted code reached an unresolved jump to 0x"
         << utohexstr(target) << "\n";
  std::abort();
}

extern "C" void kraftwerkCallState(uint64_t target, uint8_t *state);

extern "C" void kraftwerkCallOut() {
  errs() << "lifted code called out of the function\n";
  std::abort();
}

//===--- Host reference ----------------------------------------------------===//
//
// kraftwerk_host_enter(HostState *, entry) loads the state into the CPU and
// jumps to `entry` with the state's rsp. The return address slot holds
// kReturnAddr as in the other runs; a page mapped there jumps to
// kraftwerk_host_exit, which saves the state and returns to the caller.

struct HostState {
  uint64_t gpr[kNumGPRs]; // 0
  uint64_t rflags;        // 128
  uint32_t mxcsr;         // 136
  uint32_t pad;
  uint8_t ymm[16][32];    // 144
};
static_assert(offsetof(HostState, rflags) == 128 &&
                  offsetof(HostState, mxcsr) == 136 &&
                  offsetof(HostState, ymm) == 144,
              "the trampoline hard-codes these offsets");

extern "C" void kraftwerk_host_enter(HostState *, uint64_t entry);
extern "C" void kraftwerk_host_exit();

#define KW_YMM_LOAD(i) "vmovdqu ymm" #i ", [rdi + 144 + 32*" #i "]\n"
#define KW_YMM_SAVE(i) "vmovdqu [rdi + 144 + 32*" #i "], ymm" #i "\n"
asm(R"(
.intel_syntax noprefix
.text
.p2align 4
.globl kraftwerk_host_enter
kraftwerk_host_enter:
  push rbx
  push rbp
  push r12
  push r13
  push r14
  push r15
  mov [rip + kw_host_rsp], rsp
  mov [rip + kw_host_state], rdi
  mov [rip + kw_host_entry], rsi
)" KW_YMM_LOAD(0) KW_YMM_LOAD(1) KW_YMM_LOAD(2) KW_YMM_LOAD(3)
    KW_YMM_LOAD(4) KW_YMM_LOAD(5) KW_YMM_LOAD(6) KW_YMM_LOAD(7)
    KW_YMM_LOAD(8) KW_YMM_LOAD(9) KW_YMM_LOAD(10) KW_YMM_LOAD(11)
    KW_YMM_LOAD(12) KW_YMM_LOAD(13) KW_YMM_LOAD(14) KW_YMM_LOAD(15) R"(
  ldmxcsr [rdi + 136]
  push qword ptr [rdi + 128]
  popfq
  mov rax, [rdi + 0]
  mov rcx, [rdi + 8]
  mov rdx, [rdi + 16]
  mov rbx, [rdi + 24]
  mov rbp, [rdi + 40]
  mov rsi, [rdi + 48]
  mov r8, [rdi + 64]
  mov r9, [rdi + 72]
  mov r10, [rdi + 80]
  mov r11, [rdi + 88]
  mov r12, [rdi + 96]
  mov r13, [rdi + 104]
  mov r14, [rdi + 112]
  mov r15, [rdi + 120]
  mov rsp, [rdi + 32]
  mov rdi, [rdi + 56]
  jmp qword ptr [rip + kw_host_entry]

.p2align 4
.globl kraftwerk_host_exit
kraftwerk_host_exit:
  mov [rip + kw_host_tmp], rdi
  mov rdi, [rip + kw_host_state]
  mov [rdi + 0], rax
  mov [rdi + 8], rcx
  mov [rdi + 16], rdx
  mov [rdi + 24], rbx
  mov [rdi + 32], rsp
  mov [rdi + 40], rbp
  mov [rdi + 48], rsi
  mov [rdi + 64], r8
  mov [rdi + 72], r9
  mov [rdi + 80], r10
  mov [rdi + 88], r11
  mov [rdi + 96], r12
  mov [rdi + 104], r13
  mov [rdi + 112], r14
  mov [rdi + 120], r15
  mov rax, [rip + kw_host_tmp]
  mov [rdi + 56], rax
)" KW_YMM_SAVE(0) KW_YMM_SAVE(1) KW_YMM_SAVE(2) KW_YMM_SAVE(3)
    KW_YMM_SAVE(4) KW_YMM_SAVE(5) KW_YMM_SAVE(6) KW_YMM_SAVE(7)
    KW_YMM_SAVE(8) KW_YMM_SAVE(9) KW_YMM_SAVE(10) KW_YMM_SAVE(11)
    KW_YMM_SAVE(12) KW_YMM_SAVE(13) KW_YMM_SAVE(14) KW_YMM_SAVE(15) R"(
  mov rsp, [rip + kw_host_rsp]
  pushfq
  pop qword ptr [rdi + 128]
  cld
  vzeroupper
  pop r15
  pop r14
  pop r13
  pop r12
  pop rbp
  pop rbx
  ret

.data
.p2align 3
kw_host_rsp: .quad 0
kw_host_state: .quad 0
kw_host_entry: .quad 0
kw_host_tmp: .quad 0
.text
.att_syntax prefix
)");
#undef KW_YMM_LOAD
#undef KW_YMM_SAVE

static sigjmp_buf hostFault;
static volatile sig_atomic_t hostFaultSig = 0;

static void onHostFault(int sig) {
  hostFaultSig = sig;
  siglongjmp(hostFault, 1);
}

/// Runs `entry` natively from `st`. Returns the signal number if the code
/// faulted (the state is then meaningless), else 0.
static int runOnHost(HostState &st, uint64_t entry) {
  static std::vector<uint8_t> altStack;
  if (altStack.empty()) {
    altStack.resize(1 << 16);
    stack_t ss{};
    ss.ss_sp = altStack.data();
    ss.ss_size = altStack.size();
    sigaltstack(&ss, nullptr);
  }
  // Only for the duration of the run: faults elsewhere (lifted code) must
  // still crash.
  static const int kSigs[] = {SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP};
  struct sigaction old[std::size(kSigs)];
  struct sigaction sa {};
  sa.sa_handler = onHostFault;
  sa.sa_flags = SA_ONSTACK | SA_NODEFER;
  sigemptyset(&sa.sa_mask);
  for (size_t i = 0; i < std::size(kSigs); ++i)
    sigaction(kSigs[i], &sa, &old[i]);
  // The exit page: jmp [rip+0] to kraftwerk_host_exit.
  static bool exitMapped = false;
  if (!exitMapped) {
    void *p = mmap(reinterpret_cast<void *>(kReturnAddr), kPage,
                   PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p != reinterpret_cast<void *>(kReturnAddr)) {
      errs() << "cannot map the host exit page\n";
      std::exit(2);
    }
    uint8_t jmp[14] = {0xFF, 0x25, 0, 0, 0, 0};
    uint64_t exitAddr = reinterpret_cast<uint64_t>(&kraftwerk_host_exit);
    std::memcpy(jmp + 6, &exitAddr, 8);
    std::memcpy(p, jmp, sizeof(jmp));
    exitMapped = true;
  }
  hostFaultSig = 0;
  int result = 0;
  if (sigsetjmp(hostFault, 1)) {
    // The tested code may have left DF set or the upper ymm halves dirty.
    asm volatile("cld\n vzeroupper" ::: "memory");
    result = hostFaultSig;
  } else {
    kraftwerk_host_enter(&st, entry);
  }
  for (size_t i = 0; i < std::size(kSigs); ++i)
    sigaction(kSigs[i], &old[i], nullptr);
  return result;
}

class Harness {
public:
  Harness(const BinaryImage &img) : image(img), rng(seed) {}

  bool setup() {
    mode32 = image.arch() == BinaryImage::Arch::X86_32;
    if (uc_open(UC_ARCH_X86, mode32 ? UC_MODE_32 : UC_MODE_64, &uc) !=
        UC_ERR_OK)
      return fail("unicorn init failed");
    // A CPU with BMI1/LZCNT/POPCNT, so tzcnt/lzcnt are not bsf/bsr.
    if (uc_ctl_set_cpu_model(uc, UC_CPU_X86_HASWELL) != UC_ERR_OK)
      return fail("cannot select the unicorn CPU model");
    for (const auto &seg : image.segments()) {
      uint64_t lo = seg.addr & ~(kPage - 1);
      uint64_t hi = (seg.addr + seg.bytes.size() + kPage - 1) & ~(kPage - 1);
      // Segments may share pages: extend existing regions.
      if (!regions.empty() && lo < regions.back().addr + regions.back().size)
        lo = regions.back().addr + regions.back().size;
      // PIEs and shared objects are linked at 0: pages below the lowest
      // address this process may map (vm.mmap_min_addr) exist in Unicorn
      // only; a native access there faults (reported as a lifted fault).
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
    // Fill segment contents into the initial images.
    for (const auto &seg : image.segments())
      for (auto &r : regions)
        for (uint64_t i = 0; i < seg.bytes.size(); ++i) {
          uint64_t a = seg.addr + i;
          if (a >= r.addr && a < r.addr + r.size)
            r.initial[a - r.addr] = seg.bytes[i];
        }
    stack = allocBoth(kStackSize);
    scratch = allocBoth(kScratchSize);
    return stack && scratch;
  }

  /// Windows mode: a WinEnvironment on this engine (TEB/PEB, API thunks
  /// with the given assignments, which the image's memory refers to).
  bool setupWindows(const std::map<uint64_t, std::string> &thunks) {
    uint64_t base = image.segments().empty()
                        ? 0
                        : image.segments().front().addr & ~(0xFFFFull);
    env = std::make_unique<WinEnvironment>(
        uc, base, [this](uint64_t a, uint64_t s) { return mapBoth(a, s); });
    env->adoptThunks(thunks);
    env->onStop = [this](const std::string &why) { envStop = why; };
    if (!emulateArgs.empty())
      env->commandLine += " " + emulateArgs;
    if (Error e = env->setup())
      return fail(toString(std::move(e)));
    // Reset the TEB/PEB with the image for every trial.
    for (uint64_t a : {WinEnvironment::kTeb}) {
      Region r{a, WinEnvironment::kTebRegion,
               std::vector<uint8_t>(WinEnvironment::kTebRegion)};
      std::memcpy(r.initial.data(), reinterpret_cast<void *>(a),
                  WinEnvironment::kTebRegion);
      regions.push_back(std::move(r));
    }
    windows = true;
    return true;
  }

  /// Snapshot mode: the program's memory outside the image (stack, heap,
  /// TEB/PEB) and its registers at the stop point become every trial's
  /// starting state.
  bool loadSnapshot(const LoaderRun &run) {
    for (const auto &[addr, bytes] : run.otherMemory) {
      Region *existing = nullptr;
      for (Region &r : regions)
        if (addr >= r.addr && addr + bytes.size() <= r.addr + r.size)
          existing = &r;
      if (!existing) {
        if (!mapBoth(addr, bytes.size()))
          return false;
        regions.push_back({addr, bytes.size(), bytes});
        if (addr >= WinEnvironment::kHeapBase &&
            addr < WinEnvironment::kModuleBase)
          env->reserveHeapUpTo(addr + bytes.size());
        continue;
      }
      std::copy(bytes.begin(), bytes.end(),
                existing->initial.begin() + (addr - existing->addr));
    }
    State st{};
    std::copy(std::begin(run.registers.gpr), std::end(run.registers.gpr),
              st.gpr);
    for (unsigned i = 0; i < kNumFlags; ++i)
      st.flags[i] = (run.registers.rflags >> kEflagsBit[i]) & 1;
    std::memcpy(st.xmm, run.registers.xmm, sizeof(st.xmm));
    st.seg[0] = run.registers.fsBase;
    st.seg[1] = run.registers.gsBase;
    snapshot = st;
    return true;
  }

  /// The call bridge: runs `target` in Unicorn from the state in `buf`
  /// (16-byte slots, see CallBridgeLowering) until it returns to the
  /// address on top of the stack, and writes the state back.
  void bridge(uint64_t target, uint8_t *buf) {
    auto slot = [&](unsigned i) { return buf + 16 * i; };
    if (mode32) {
      bridge32(target, slot);
      return;
    }
    for (unsigned i = 0; i < kNumGPRs; ++i)
      uc_reg_write(uc, kUcGpr[i], slot(i));
    uint64_t eflags = 0x202;
    for (unsigned i = 0; i < kNumFlags; ++i)
      eflags |= uint64_t(*slot(kFlagIdx0 + i) & 1) << kEflagsBit[i];
    uc_reg_write(uc, UC_X86_REG_EFLAGS, &eflags);
    for (unsigned i = 0; i < kNumXMMs; ++i)
      uc_reg_write(uc, UC_X86_REG_XMM0 + i, slot(kXmmIdx0 + i));
    for (unsigned i = 0; i < kNumSegs; ++i)
      uc_reg_write(uc, kUcSeg[i], slot(kSegIdx0 + i));
    uint64_t rsp;
    std::memcpy(&rsp, slot(unsigned(Reg::RSP)), 8);
    uint64_t retAddr = *reinterpret_cast<uint64_t *>(rsp);
    envStop.clear();
    uc_err e = uc_emu_start(uc, target, retAddr, 0, 50'000'000);
    uint64_t pc = 0;
    uc_reg_read(uc, UC_X86_REG_RIP, &pc);
    if (bridgeError.empty() &&
        (e != UC_ERR_OK || !envStop.empty() || pc != retAddr))
      bridgeError = formatv("call to {0:x}: {1}", target,
                            !envStop.empty() ? envStop
                            : e != UC_ERR_OK ? std::string(uc_strerror(e))
                                             : "did not return")
                        .str();
    for (unsigned i = 0; i < kNumGPRs; ++i)
      uc_reg_read(uc, kUcGpr[i], slot(i));
    uc_reg_read(uc, UC_X86_REG_EFLAGS, &eflags);
    for (unsigned i = 0; i < kNumFlags; ++i)
      *slot(kFlagIdx0 + i) = (eflags >> kEflagsBit[i]) & 1;
    for (unsigned i = 0; i < kNumXMMs; ++i)
      uc_reg_read(uc, UC_X86_REG_XMM0 + i, slot(kXmmIdx0 + i));
    for (unsigned i = 0; i < kNumSegs; ++i)
      uc_reg_read(uc, kUcSeg[i], slot(kSegIdx0 + i));
    // Unicorn does not execute VEX code: callees keep the upper ymm halves
    // (their slots are left as they are).
  }

  /// The i386 call bridge: eax..edi, xmm0-7, the x87 stack (logical st(i)
  /// in xmm8-15 slots, physical registers through TOP), the control word
  /// (r8) and C0-C3 (r9-r12).
  template <typename Slot> void bridge32(uint64_t target, Slot slot) {
    for (unsigned i = 0; i < 8; ++i) {
      uint64_t v = 0;
      std::memcpy(&v, slot(i), 8);
      v &= 0xffffffff;
      uc_reg_write(uc, kUcGpr32[i], &v);
    }
    uint64_t eflags = 0x202;
    for (unsigned i = 0; i < kNumFlags; ++i)
      eflags |= uint64_t(*slot(kFlagIdx0 + i) & 1) << kEflagsBit[i];
    uc_reg_write(uc, UC_X86_REG_EFLAGS, &eflags);
    for (unsigned i = 0; i < 8; ++i)
      uc_reg_write(uc, UC_X86_REG_XMM0 + i, slot(kXmmIdx0 + i));
    uint64_t cw = 0;
    std::memcpy(&cw, slot(8), 8);
    uint64_t sw = 0, tag = 0xffff;
    cw &= 0xffff;
    uc_reg_write(uc, UC_X86_REG_FPCW, &cw);
    uc_reg_write(uc, UC_X86_REG_FPSW, &sw);
    uc_reg_write(uc, UC_X86_REG_FPTAG, &tag);
    for (unsigned i = 0; i < 8; ++i) {
      uint8_t r[16] = {};
      std::memcpy(r, slot(kXmmIdx0 + 8 + i), 10);
      uc_reg_write(uc, UC_X86_REG_FP0 + i, r);
    }
    uint64_t esp = 0;
    std::memcpy(&esp, slot(unsigned(Reg::RSP)), 8);
    uint32_t retAddr = *reinterpret_cast<uint32_t *>(esp);
    envStop.clear();
    uc_err e = uc_emu_start(uc, target, retAddr, 0, 50'000'000);
    uint64_t pc = 0;
    uc_reg_read(uc, UC_X86_REG_EIP, &pc);
    if (bridgeError.empty() &&
        (e != UC_ERR_OK || !envStop.empty() || pc != retAddr))
      bridgeError = formatv("call to {0:x}: {1}", target,
                            !envStop.empty() ? envStop
                            : e != UC_ERR_OK ? std::string(uc_strerror(e))
                                             : "did not return")
                        .str();
    for (unsigned i = 0; i < 8; ++i) {
      uint64_t v = 0;
      uc_reg_read(uc, kUcGpr32[i], &v);
      v &= 0xffffffff;
      std::memcpy(slot(i), &v, 8);
    }
    uc_reg_read(uc, UC_X86_REG_EFLAGS, &eflags);
    for (unsigned i = 0; i < kNumFlags; ++i)
      *slot(kFlagIdx0 + i) = (eflags >> kEflagsBit[i]) & 1;
    for (unsigned i = 0; i < 8; ++i)
      uc_reg_read(uc, UC_X86_REG_XMM0 + i, slot(kXmmIdx0 + i));
    uc_reg_read(uc, UC_X86_REG_FPCW, &cw);
    uc_reg_read(uc, UC_X86_REG_FPSW, &sw);
    unsigned top = (sw >> 11) & 7;
    for (unsigned i = 0; i < 8; ++i) {
      uint8_t r[16] = {};
      uc_reg_read(uc, UC_X86_REG_FP0 + ((top + i) & 7), r);
      std::memset(slot(kXmmIdx0 + 8 + i), 0, 16);
      std::memcpy(slot(kXmmIdx0 + 8 + i), r, 10);
    }
    uint64_t v = cw & 0xffff;
    std::memcpy(slot(8), &v, 8);
    unsigned bits[4] = {8, 9, 10, 14};
    for (unsigned k = 0; k < 4; ++k) {
      v = (sw >> bits[k]) & 1;
      std::memcpy(slot(9 + k), &v, 8);
    }
  }

  /// Runs one trial; returns false and prints the first difference.
  /// Adjusts a trial's input: the state, given a pointer into the scratch
  /// buffer and the buffer's initial contents (at address `scratchBase()`).
  using Customize =
      function_ref<void(State &, uint64_t ptr, MutableArrayRef<uint8_t>)>;
  uint64_t scratchBase() const { return scratch; }

  /// Replaces the bytes at the start of the first region (forms mode).
  void setCode(ArrayRef<uint8_t> code) {
    std::fill(regions[0].initial.begin(), regions[0].initial.end(), 0);
    std::copy(code.begin(), code.end(), regions[0].initial.begin());
  }

  /// Result of one trial: Ok, Mismatch (see error()), or Skipped when the
  /// hardware run faulted (e.g. #DE).
  enum Outcome { Ok, Mismatch, Skipped, Incomplete };

  Outcome trial(uint64_t entry, void (*lifted)(void *),
                ArrayRef<std::string> argKinds, unsigned n,
                Customize customize = nullptr, uint32_t flagMask = 0,
                unsigned fpLane = 0, uint64_t gprMask = ~0ull) {
    State in{};
    for (auto &g : in.gpr)
      g = rng();
    for (auto &f : in.flags)
      f = rng() & 1;
    for (auto &x : in.xmm)
      for (auto &byte : x)
        byte = rng();
    for (auto &x : in.ymmh)
      for (auto &byte : x)
        byte = rng();
    if (mode32) {
      // 32-bit registers zero-extended in the containers; r8-r15 and
      // xmm8-15 do not exist.
      for (unsigned i = 0; i < kNumGPRs; ++i)
        in.gpr[i] = i < 8 ? in.gpr[i] & 0xffffffff : 0;
      // xmm8-15 hold the x87 stack, r8 the control word, r9-r12 C0-C3
      // (lib/Target/X86/X87.cpp): an empty stack of zeros, the default
      // control word.
      for (unsigned i = 8; i < kNumXMMs; ++i)
        std::memset(in.xmm[i], 0, 16);
      in.gpr[8] = 0x37f;
    }
    for (size_t i = 0; !mode32 && i < argKinds.size() && i < 6; ++i) {
      static const Reg kWinArgRegs[] = {Reg::RCX, Reg::RDX, Reg::R8, Reg::R9};
      if (abi == "win64" && i >= 4)
        break;
      uint64_t &r = in.gpr[unsigned(abi == "win64" ? kWinArgRegs[i]
                                                   : kArgRegs[i])];
      if (argKinds[i] == "small")
        r = rng() % 64;
      else if (argKinds[i] == "ptr")
        r = scratch + kScratchSize / 2 + 8 * (rng() % 64);
      else if (StringRef(argKinds[i]).starts_with("0x"))
        StringRef(argKinds[i]).drop_front(2).getAsInteger(16, r); // a fixed value
    }
    // Segment bases point into the scratch buffer (fs:[disp8] etc.).
    for (unsigned i = 0; i < kNumSegs; ++i)
      in.seg[i] = scratch + kScratchSize / 4 + 0x1000 * i;
    if (windows) {
      in.seg[0] = 0;                    // fs is unused on x64 Windows
      in.seg[1] = WinEnvironment::kTeb; // gs: the TEB
    }
    uint64_t sp = (stack + kStackSize / 2) & ~uint64_t(15);
    sp -= mode32 ? 4 : 8; // as after the call instruction
    in.gpr[unsigned(Reg::RSP)] = sp;
    // cdecl: arguments in the slots above the return address (written
    // into the scratch image of the stack below, before both runs).
    std::vector<std::pair<uint64_t, uint32_t>> stackArgs;
    if (mode32)
      for (size_t i = 0; i < argKinds.size() && i < 16; ++i) {
        uint32_t v = uint32_t(rng());
        if (argKinds[i] == "small")
          v = rng() % 64;
        else if (argKinds[i] == "ptr")
          v = uint32_t(scratch + kScratchSize / 2 + 8 * (rng() % 64));
        else if (StringRef(argKinds[i]).starts_with("0x"))
          StringRef(argKinds[i]).drop_front(2).getAsInteger(16, v);
        stackArgs.push_back({sp + 4 + 4 * i, v});
      }
    if (snapshot) {
      in = *snapshot;
      sp = in.gpr[unsigned(Reg::RSP)];
    }
    std::vector<uint8_t> scratchInit(kScratchSize);
    for (auto &byte : scratchInit)
      byte = rng();
    if (customize)
      customize(in, scratch + kScratchSize / 2, scratchInit);

    // Hardware run.
    resetMemory(scratchInit);
    uint64_t ret = kReturnAddr;
    // The return address (and i386 stack arguments) at the entry rsp.
    auto placeFrame = [&] {
      std::memcpy(reinterpret_cast<void *>(sp), &ret, mode32 ? 4 : 8);
      for (auto [at, v] : stackArgs)
        std::memcpy(reinterpret_cast<void *>(at), &v, 4);
    };
    State hw{};
    std::vector<uint8_t> hwStack(kStackSize), hwScratch(kScratchSize);
    if (useHost) {
      HostState hs{};
      std::copy(std::begin(in.gpr), std::end(in.gpr), hs.gpr);
      hs.rflags = 0x202;
      hs.mxcsr = 0x1F80; // the process default the lifter assumes
      for (unsigned i = 0; i < kNumFlags; ++i)
        hs.rflags |= uint64_t(in.flags[i] & 1) << kEflagsBit[i];
      for (unsigned i = 0; i < 16; ++i) {
        std::memcpy(hs.ymm[i], in.xmm[i], 16);
        std::memcpy(hs.ymm[i] + 16, in.ymmh[i], 16);
      }
      placeFrame();
      if (runOnHost(hs, entry))
        return Skipped;
      std::copy(std::begin(hs.gpr), std::end(hs.gpr), hw.gpr);
      for (unsigned i = 0; i < kNumFlags; ++i)
        hw.flags[i] = (hs.rflags >> kEflagsBit[i]) & 1;
      for (unsigned i = 0; i < 16; ++i) {
        std::memcpy(hw.xmm[i], hs.ymm[i], 16);
        std::memcpy(hw.ymmh[i], hs.ymm[i] + 16, 16);
      }
      std::copy(std::begin(in.seg), std::end(in.seg), hw.seg);
      std::memcpy(hwStack.data(), reinterpret_cast<void *>(stack), kStackSize);
      std::memcpy(hwScratch.data(), reinterpret_cast<void *>(scratch),
                  kScratchSize);
    } else {
      placeFrame();
      for (unsigned i = 0; i < (mode32 ? 8u : kNumGPRs); ++i)
        uc_reg_write(uc, mode32 ? kUcGpr32[i] : kUcGpr[i], &in.gpr[i]);
      uint64_t eflags = 0x202;
      for (unsigned i = 0; i < kNumFlags; ++i)
        eflags |= uint64_t(in.flags[i]) << kEflagsBit[i];
      uc_reg_write(uc, UC_X86_REG_EFLAGS, &eflags);
      // The lifter assumes the process default MXCSR.
      uint32_t mxcsr = 0x1F80;
      uc_reg_write(uc, UC_X86_REG_MXCSR, &mxcsr);
      for (unsigned i = 0; i < (mode32 ? 8u : kNumXMMs); ++i)
        uc_reg_write(uc, UC_X86_REG_XMM0 + i, in.xmm[i]);
      for (unsigned i = 0; !mode32 && i < kNumSegs; ++i)
        uc_reg_write(uc, kUcSeg[i], &in.seg[i]);
      if (mode32) {
        uint64_t cw = in.gpr[8], sw = 0, tag = 0xffff;
        uc_reg_write(uc, UC_X86_REG_FPCW, &cw);
        uc_reg_write(uc, UC_X86_REG_FPSW, &sw);
        uc_reg_write(uc, UC_X86_REG_FPTAG, &tag);
        for (unsigned i = 0; i < 8; ++i) {
          uint8_t r[16] = {};
          std::memcpy(r, in.xmm[8 + i], 10);
          uc_reg_write(uc, UC_X86_REG_FP0 + i, r);
        }
      }
      envStop.clear();
      // KRAFTWERK_DIFFTEST_TRACE=FILE: every instruction address of the
      // reference run, one per line (to compare a lift's decisions with
      // the path the original takes).
      uc_hook traceHook = 0;
      std::unique_ptr<llvm::raw_fd_ostream> traceOut;
      if (const char *tf = getenv("KRAFTWERK_DIFFTEST_TRACE")) {
        std::error_code ec;
        traceOut = std::make_unique<llvm::raw_fd_ostream>(tf, ec);
        if (ec)
          traceOut.reset();
        else
          uc_hook_add(
              uc, &traceHook, UC_HOOK_CODE,
              (void *)+[](uc_engine *, uint64_t addr, uint32_t, void *os) {
                *static_cast<llvm::raw_fd_ostream *>(os)
                    << llvm::format_hex(addr, 0) << "\n";
              },
              traceOut.get(), 1, 0);
      }
      uc_err e = uc_emu_start(uc, entry, kReturnAddr, 0, 50'000'000);
      if (traceHook)
        uc_hook_del(uc, traceHook);
      traceOut.reset();
      if (e == UC_ERR_EXCEPTION)
        return Skipped;
      // Random inputs crash real programs easily (bad pointers, APIs the
      // environment does not provide): such trials say nothing.
      if (windows && (e != UC_ERR_OK || !envStop.empty())) {
        if (skipsShown < showSkips) {
          ++skipsShown;
          uint64_t pc = 0;
          uc_reg_read(uc, UC_X86_REG_RIP, &pc);
          errs() << formatv("  skipped trial {0} at {1:x}: {2}\n", n, pc,
                            !envStop.empty() ? envStop
                                             : std::string(uc_strerror(e)));
        }
        return Skipped;
      }
      if (e != UC_ERR_OK)
        return mismatch("unicorn: " + std::string(uc_strerror(e)));
      uint64_t pcAfter = 0;
      uc_reg_read(uc, mode32 ? UC_X86_REG_EIP : UC_X86_REG_RIP, &pcAfter);
      // A fault on the instruction itself (#DE from div) leaves rip there.
      if (pcAfter == entry)
        return Skipped;
      if (pcAfter != kReturnAddr)
        return mismatch("unicorn stopped at 0x" + utohexstr(pcAfter) +
                        " (instruction budget?)");
      for (unsigned i = 0; i < kNumGPRs; ++i) {
        hw.gpr[i] = in.gpr[i];
        if (!mode32 || i < 8) {
          hw.gpr[i] = 0;
          uc_reg_read(uc, mode32 ? kUcGpr32[i] : kUcGpr[i], &hw.gpr[i]);
        }
      }
      uc_reg_read(uc, UC_X86_REG_EFLAGS, &eflags);
      for (unsigned i = 0; i < kNumFlags; ++i)
        hw.flags[i] = (eflags >> kEflagsBit[i]) & 1;
      std::memcpy(hw.xmm, in.xmm, sizeof(hw.xmm));
      for (unsigned i = 0; i < (mode32 ? 8u : kNumXMMs); ++i)
        uc_reg_read(uc, UC_X86_REG_XMM0 + i, hw.xmm[i]);
      std::copy(std::begin(in.seg), std::end(in.seg), hw.seg);
      for (unsigned i = 0; !mode32 && i < kNumSegs; ++i)
        uc_reg_read(uc, kUcSeg[i], &hw.seg[i]);
      if (mode32) {
        // Logical st(i) is physical register (TOP + i) & 7.
        uint64_t cw = 0, sw = 0;
        uc_reg_read(uc, UC_X86_REG_FPCW, &cw);
        uc_reg_read(uc, UC_X86_REG_FPSW, &sw);
        unsigned top = (sw >> 11) & 7;
        for (unsigned i = 0; i < 8; ++i) {
          uint8_t r[16] = {};
          uc_reg_read(uc, UC_X86_REG_FP0 + ((top + i) & 7), r);
          std::memset(hw.xmm[8 + i], 0, 16);
          std::memcpy(hw.xmm[8 + i], r, 10);
        }
        hw.gpr[8] = cw & 0xffff;
        hw.gpr[9] = (sw >> 8) & 1;
        hw.gpr[10] = in.gpr[10]; // C1 (rounding direction) is not modelled
        hw.gpr[11] = (sw >> 10) & 1;
        hw.gpr[12] = (sw >> 14) & 1;
      }
      // Unicorn does not execute VEX code; legacy code keeps the upper
      // ymm halves.
      std::memcpy(hw.ymmh, in.ymmh, sizeof(hw.ymmh));
      uc_mem_read(uc, stack, hwStack.data(), kStackSize);
      uc_mem_read(uc, scratch, hwScratch.data(), kScratchSize);
    }

    std::vector<std::vector<uint8_t>> hwRegions;
    if (windows)
      for (const Region &r : regions) {
        hwRegions.emplace_back(r.size);
        if (r.emulatorOnly)
          uc_mem_read(uc, r.addr, hwRegions.back().data(), r.size);
        else
          std::memcpy(hwRegions.back().data(),
                      reinterpret_cast<const void *>(r.addr), r.size);
      }

    // Lifted run, from the same memory (Unicorn shares it, so reset it).
    resetMemory(scratchInit);
    placeFrame();
    State out = in;
    bridgeError.clear();
    jmp_buf exit;
    if (setjmp(exit)) {
      unresolvedExit = nullptr;
      err = formatv("trial {0}: reached an unresolved jump to {1:x}", n,
                    unresolvedTarget)
                .str();
      return Incomplete;
    }
    unresolvedExit = &exit;
    // A native fault in the lifted code (an access the reference made in
    // Unicorn-only memory, or a lifting error) is a mismatch, not a crash.
    if (int sig = sigsetjmp(x86LiftedFault, 1)) {
      unresolvedExit = nullptr;
      return mismatch(formatv("trial {0}: the lifted code faulted (signal "
                              "{1}); the reference did not",
                              n, sig)
                          .str());
    }
    struct sigaction sa {}, oldSegv{}, oldBus{};
    sa.sa_handler = onX86LiftedFault;
    sigaction(SIGSEGV, &sa, &oldSegv);
    sigaction(SIGBUS, &sa, &oldBus);
    x86LiftedFaultArmed = 1;
    lifted(&out);
    x86LiftedFaultArmed = 0;
    sigaction(SIGSEGV, &oldSegv, nullptr);
    sigaction(SIGBUS, &oldBus, nullptr);
    unresolvedExit = nullptr;
    if (!bridgeError.empty())
      return mismatch(formatv("trial {0}: {1} (the hardware run passed)", n,
                              bridgeError)
                          .str());

    // With --abi, only the registers the convention defines at return.
    // The table is written out here, independently of the lifter's
    // ConventionInfo, so a mistake there shows up as a mismatch.
    llvm::BitVector live(kNumStateValues, true);
    if (abi == "cdecl") {
      // eax (and edx for 64-bit results is not known here), callee-saved
      // ebx/esi/edi/ebp, and esp.
      live.reset();
      for (Reg r : {Reg::RAX, Reg::RBX, Reg::RBP, Reg::RSP, Reg::RSI, Reg::RDI})
        live.set(unsigned(r));
      live.set(8);             // the x87 control word
      live.set(kXmmIdx0 + 8);  // st0 (float results)
    } else if (!abi.empty()) {
      live.reset();
      bool win = abi == "win64";
      std::vector<Reg> regs = {Reg::RAX, Reg::RBX, Reg::RBP, Reg::RSP,
                               Reg::R12, Reg::R13, Reg::R14, Reg::R15};
      if (win) {
        regs.push_back(Reg::RSI);
        regs.push_back(Reg::RDI);
      } else {
        regs.push_back(Reg::RDX);
      }
      for (Reg r : regs)
        live.set(unsigned(r));
      unsigned x0 = kXmmIdx0;
      live.set(x0); // xmm0
      if (win) {
        for (unsigned i = 6; i < 16; ++i)
          live.set(x0 + i);
      } else {
        live.set(x0 + 1);
        live.set(kYmmhIdx0); // ymm0 bits 128..255 (__m256 results)
      }
    }
    for (unsigned i = 0; i < kNumGPRs; ++i)
      if (live[i] && ((out.gpr[i] ^ hw.gpr[i]) & gprMask))
        return mismatch(formatv("trial {0}: {1} lifted={2:x} hw={3:x} "
                                "(input {4:x})",
                                n, regName(Reg(i)), out.gpr[i], hw.gpr[i],
                                in.gpr[i])
                            .str());
    for (unsigned i = 0; i < kNumFlags; ++i)
      if (live[kFlagIdx0 + i] && ((flagMask >> kEflagsBit[i]) & 1))
        if ((out.flags[i] & 1) != hw.flags[i])
          return mismatch(formatv("trial {0}: {1} lifted={2} hw={3}", n,
                                  flagName(i), out.flags[i] & 1, hw.flags[i])
                              .str());
    for (unsigned i = 0; i < kNumXMMs; ++i)
      if (live[kXmmIdx0 + i] &&
          std::memcmp(out.xmm[i], hw.xmm[i], 16) &&
          !(fpLane && bothNaN(out.xmm[i], hw.xmm[i], fpLane)))
        return mismatch(formatv("trial {0}: xmm{1} lifted={2} hw={3}", n, i,
                                hex16(out.xmm[i]), hex16(hw.xmm[i]))
                            .str());
    for (unsigned i = 0; i < kNumSegs; ++i)
      if (out.seg[i] != hw.seg[i])
        return mismatch(formatv("trial {0}: {1} lifted={2:x} hw={3:x}", n,
                                segName(i), out.seg[i], hw.seg[i])
                            .str());
    for (unsigned i = 0; i < kNumYMMHs; ++i)
      if (live[kYmmhIdx0 + i] && std::memcmp(out.ymmh[i], hw.ymmh[i], 16) &&
          !(fpLane && bothNaN(out.ymmh[i], hw.ymmh[i], fpLane)))
        return mismatch(formatv("trial {0}: ymm{1} bits 128..255 lifted={2} "
                                "hw={3}",
                                n, i, hex16(out.ymmh[i]), hex16(hw.ymmh[i]))
                            .str());
    // With stack promotion, memory below the final rsp is dead.
    size_t liveFrom = 0;
    if ((!promoteStack.empty() || !abi.empty()) && hw.gpr[4] > stack &&
        hw.gpr[4] <= stack + kStackSize)
      liveFrom = hw.gpr[4] - stack;
    // Win64: after a return, the callee's home space (the 32 bytes above
    // the return address) is dead too; the caller does not read it back.
    uint64_t homeLo = 0, homeHi = 0;
    if ((promoteStack == "win64" || abi == "win64") &&
        hw.gpr[4] == sp + 8) {
      homeLo = sp + 8;
      homeHi = sp + 40;
    }
    for (size_t from = liveFrom;;) {
      auto d = firstDiff(stack, hwStack, from);
      if (!d)
        break;
      if (*d >= homeLo && *d < homeHi) {
        from = homeHi - stack;
        continue;
      }
      return mismatch(
          formatv("trial {0}: stack differs at {1:x}", n, *d).str());
    }
    if (auto d = firstDiff(scratch, hwScratch))
      return mismatch(
          formatv("trial {0}: memory differs at {1:x}", n, *d).str());
    for (size_t i = 0; i < hwRegions.size(); ++i) {
      // The stack below the final rsp is dead with promotion/a convention.
      size_t from = 0;
      uint64_t hrsp = hw.gpr[unsigned(Reg::RSP)];
      if ((!promoteStack.empty() || !abi.empty()) && hrsp > regions[i].addr &&
          hrsp <= regions[i].addr + regions[i].size)
        from = hrsp - regions[i].addr;
      if (auto d = firstDiff(regions[i].addr, hwRegions[i], from))
        return mismatch(
            formatv("trial {0}: memory differs at {1:x}", n, *d).str());
    }
    return Ok;
  }

  const std::string &error() const { return err; }
  /// Run the reference on this CPU instead of in Unicorn.
  bool useHost = false;
  /// i386 (Unicorn's 32-bit mode): eax..edi in the low halves of the
  /// state's rax..rdi, 4-byte return addresses, cdecl stack arguments.
  bool mode32 = false;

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
    // Executable for the host reference.
    void *p = mmap(reinterpret_cast<void *>(addr), size,
                   PROT_READ | PROT_WRITE | PROT_EXEC,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (p == MAP_FAILED || p != reinterpret_cast<void *>(addr))
      return fail("cannot map 0x" + utohexstr(addr) + " in this process");
    // Unicorn works on this process's memory directly, so callees run by
    // the call bridge see what the lifted code wrote.
    if (uc_mem_map_ptr(uc, addr, size, UC_PROT_ALL, p) != UC_ERR_OK)
      return fail("cannot map 0x" + utohexstr(addr) + " in unicorn");
    return true;
  }

  uint64_t allocBoth(uint64_t size) {
    // i386 code addresses only the low 4 GiB.
    void *p = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | (mode32 ? MAP_32BIT : 0), -1,
                   0);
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
      if (!r.emulatorOnly)
        std::memcpy(reinterpret_cast<void *>(r.addr), r.initial.data(), r.size);
      uc_mem_write(uc, r.addr, r.initial.data(), r.size);
      // Unicorn caches translated code; drop it when code bytes change.
      uc_ctl_remove_cache(uc, r.addr, r.addr + r.size);
    }
    std::vector<uint8_t> zeros(kStackSize, 0);
    std::memcpy(reinterpret_cast<void *>(stack), zeros.data(), kStackSize);
    uc_mem_write(uc, stack, zeros.data(), kStackSize);
    std::memcpy(reinterpret_cast<void *>(scratch), scratchInit.data(),
                kScratchSize);
    uc_mem_write(uc, scratch, scratchInit.data(), kScratchSize);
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
  std::mt19937_64 rng;
  uc_engine *uc = nullptr;
  std::vector<Region> regions;
  uint64_t stack = 0, scratch = 0;
  std::string err;
  std::unique_ptr<WinEnvironment> env;
  bool windows = false;
  std::string envStop, bridgeError;
  unsigned skipsShown = 0;
  std::optional<State> snapshot;

public:
  /// Runs one instruction sequence (`code`, ending in ret) in Unicorn with
  /// the given registers set, for environment queries (cpuid, xgetbv):
  /// both runs then see the same CPU.
  void query(ArrayRef<uint8_t> code, ArrayRef<std::pair<int, uint64_t>> in,
             ArrayRef<int> outRegs, uint64_t *out) {
    if (!queryPage) {
      queryPage = 0x0000740000000000ull;
      mapBoth(queryPage, kPage);
    }
    std::memcpy(reinterpret_cast<void *>(queryPage), code.data(), code.size());
    uc_ctl_remove_cache(uc, queryPage, queryPage + kPage);
    for (auto [r, v] : in)
      uc_reg_write(uc, r, &v);
    // Return to a `hlt`-free stop: run until the ret's address.
    uc_emu_start(uc, queryPage, queryPage + code.size() - 1, 0, 100);
    for (size_t i = 0; i < outRegs.size(); ++i) {
      out[i] = 0;
      uc_reg_read(uc, outRegs[i], &out[i]);
    }
  }

private:
  uint64_t queryPage = 0;
};

Harness *activeHarness = nullptr;

extern "C" void kraftwerkCallState(uint64_t target, uint8_t *state) {
  activeHarness->bridge(target, state);
}

extern "C" unsigned __int128 kraftwerkCpuid(uint32_t leaf, uint32_t sub) {
  uint64_t r[4];
  activeHarness->query({0x0F, 0xA2, 0xC3},
                       {{UC_X86_REG_RAX, leaf}, {UC_X86_REG_RCX, sub}},
                       {UC_X86_REG_EAX, UC_X86_REG_EBX, UC_X86_REG_ECX,
                        UC_X86_REG_EDX},
                       r);
  unsigned __int128 v = 0;
  for (int i = 3; i >= 0; --i)
    v = (v << 32) | uint32_t(r[i]);
  return v;
}

extern "C" uint64_t kraftwerkXgetbv(uint32_t xcr) {
  uint64_t r[2];
  activeHarness->query({0x0F, 0x01, 0xD0, 0xC3}, {{UC_X86_REG_RCX, xcr}},
                       {UC_X86_REG_EAX, UC_X86_REG_EDX}, r);
  return (r[1] << 32) | uint32_t(r[0]);
}

} // namespace

/// A lifted, JIT-compiled function.
struct Jitted {
  std::unique_ptr<mlir::ExecutionEngine> engine;
  void (*fn)(void *) = nullptr;
};

Expected<Jitted> liftAndJit(mlir::MLIRContext &ctx, const BinaryImage &image,
                            uint64_t addr, StringRef name) {
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&ctx));
  LiftOptions opts;
  opts.emitStateWrapper = true;
  ResolveOptions ro;
#ifdef KRAFTWERK_HAVE_SIMBA
  if (mbaSimplify) {
    ro.proveCondition = kraftwerk::mba::proveConstantCondition;
    ro.proveConditionUnder = kraftwerk::mba::proveConditionUnderCode;
  }
#endif
  if (auto c = parseConvention(!abi.empty() ? abi.getValue()
                                            : promoteStack.getValue()))
    ro.stack.convention = *c;
  bool sysv32 = image.arch() == BinaryImage::Arch::X86_32 && !image.isPE();
  if (sysv32) {
    ro.stack.entryAlign = 16; // System V i386: entry esp = 12 mod 16
    ro.stack.entryBias = 12;
  }
  if (failed(resolve ? liftFunctionResolved(*module, image, addr, name, opts,
                                            ro)
                     : liftFunction(*module, image, addr, name, opts)))
    return createStringError("lift failed");
  if (devirtualizeOpt) {
    kraftwerk::vm::DevirtualizeOptions dvo;
    dvo.resolve = ro;
    kraftwerk::vm::DevirtualizeStats dvs;
    auto fn = module->lookupSymbol<mlir::func::FuncOp>(name);
    if (!fn || failed(kraftwerk::vm::devirtualize(fn, image, dvo, dvs)))
      return createStringError("not devirtualized: " + dvs.failure);
    errs() << name << ": devirtualized, " << dvs.insns
           << " virtual instructions\n";
    for (const std::string &r : kraftwerk::vm::assumedRanges(dvs))
      errs() << name << ": assuming " << r << " at entry\n";
    for (const std::string &e : dvs.envAssumptions)
      errs() << name << ": assuming " << e << "\n";
  }
  mlir::PassManager pm(&ctx);
  pm.addPass(mlir::createCanonicalizerPass());
  pm.addPass(mlir::createCSEPass());
  // Always checked: loads from read-only segments become constants, and
  // lane-wise SSE code becomes vector ops.
  pm.addNestedPass<mlir::func::FuncOp>(
      kraftwerk::x86::createFoldImageLoadsPass(image));
  if (mbaSimplify) {
#ifdef KRAFTWERK_HAVE_SIMBA
    pm.addNestedPass<mlir::func::FuncOp>(kraftwerk::mba::createSimplifyMBAPass());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
#else
    return createStringError("--mba needs a build with -DKRAFTWERK_SIMBA_DIR");
#endif
  }
  if (!noVectorize) {
    pm.addPass(kraftwerk::createMachVectorize());
    pm.addPass(mlir::createCanonicalizerPass());
    pm.addPass(mlir::createCSEPass());
  }
  if (!abi.empty()) {
    auto conv = kraftwerk::x86::parseConvention(abi);
    if (!conv || *conv == kraftwerk::x86::Convention::None)
      return createStringError("--abi needs sysv or win64");
    kraftwerk::x86::PromoteStackOptions po;
    po.convention = *conv;
    if (sysv32) {
      po.entryAlign = 16;
      po.entryBias = 12;
    }
    kraftwerk::x86::addAbiPipeline(pm, po);
  } else if (!promoteStack.empty()) {
    auto conv = kraftwerk::x86::parseConvention(promoteStack);
    if (!conv)
      return createStringError("unknown convention " + promoteStack);
    kraftwerk::x86::PromoteStackOptions po;
    po.convention = *conv;
    kraftwerk::x86::addPromoteStackPipeline(pm, po);
  }
  kraftwerk::ConvertMachToLLVMOptions lowerOpts;
  lowerOpts.callBridge = bridgeCalls || emulateLoaderOpt;
  pm.addPass(kraftwerk::vm::createStripVMPass());
  pm.addPass(kraftwerk::createConvertMachToLLVM(lowerOpts));
  if (failed(pm.run(*module)))
    return createStringError("lowering failed");
  auto engine = mlir::ExecutionEngine::create(*module);
  if (!engine)
    return engine.takeError();
  // Calls out of the lifted function (e.g. to a noreturn error handler on
  // a path the trial does not take) resolve to a stub that aborts.
  std::vector<std::string> callStubs;
  module->walk([&](mlir::LLVM::LLVMFuncOp f) {
    if (f.isExternal() && f.getName().starts_with("__kraftwerk_call") &&
        f.getName() != "__kraftwerk_call_state")
      callStubs.push_back(f.getName().str());
  });
  (*engine)->registerSymbols([&](orc::MangleAndInterner interner) {
    orc::SymbolMap map;
    map[interner("__kraftwerk_cpuid")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkCpuid), JITSymbolFlags::Exported};
    map[interner("__kraftwerk_xgetbv")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkXgetbv), JITSymbolFlags::Exported};
    map[interner("__kraftwerk_call_state")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkCallState),
        JITSymbolFlags::Exported};
    map[interner("__kraftwerk_jump_indirect")] = {
        orc::ExecutorAddr::fromPtr(&kraftwerkJumpIndirect),
        JITSymbolFlags::Exported};
    for (const std::string &name : callStubs)
      map[interner(name)] = {orc::ExecutorAddr::fromPtr(&kraftwerkCallOut),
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

//===----------------------------------------------------------------------===//
// Instruction forms
//===----------------------------------------------------------------------===//

/// Operand letters: r GPR, x XMM, y YMM, m memory [base+disp8],
/// i immediate, c CL, 1 the immediate 1.
struct Form {
  ZydisMnemonic mnemonic;
  const char *operands;
  unsigned width;     // operand width; 0 = no sized operands
  unsigned srcWidth;  // width of the second operand when it differs
  enum Init {
    None,
    SmallDividend, // rDX = 0 so most divisions do not fault
    FramePointer,  // rbp = rsp - 8 (leave)
    SparseSrc,     // source often 0 or a single bit (bit scans)
    EqualAcc,      // rAX often equals the destination (cmpxchg)
    SmallCount,    // xmm/memory shift count often below 80
    Float32,       // xmm and memory operands hold float lanes
    Float64,       // ... double lanes
    String,        // rsi/rdi point into scratch, small rcx, equal runs
    VarCount32,    // per-lane shift counts below 70 (vpsllvd)
    VarCount64,
    BitOffset,     // bit offset register in -512..511 (bt m, r)
    SmallCtl,      // low two bytes of the control register below 70
                   // (bextr start/length, bzhi index)
  } init = None;
  /// Bytes appended before the `ret` (to undo stack effects).
  std::vector<uint8_t> suffix = {};
  /// Compare only the low 32 bits of GPRs: Unicorn (an older QEMU)
  /// zero-extends 32-bit registers that hardware leaves untouched.
  bool low32 = false;
  /// Instruction bytes to use instead of encoding (string instructions).
  std::vector<uint8_t> raw = {};
  /// The operand `srcWidth` applies to.
  unsigned srcIdx = 1;
  /// Width of memory operands, if not the one from width/srcWidth.
  unsigned memWidth = 0;
  /// Index of the operand holding a shift count (SmallCount).
  int countIdx = 1;
  /// Compare with this CPU even without --reference=host: Unicorn gets
  /// the instruction wrong (phadd/phsub with aliased operands).
  bool hostOnly = false;
};

using I = Form::Init;

std::vector<Form> buildForms() {
  std::vector<Form> f;
  const unsigned W[] = {8, 16, 32, 64};
  const unsigned W3[] = {16, 32, 64};
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_ADD, ZYDIS_MNEMONIC_SUB, ZYDIS_MNEMONIC_ADC,
        ZYDIS_MNEMONIC_SBB, ZYDIS_MNEMONIC_AND, ZYDIS_MNEMONIC_OR,
        ZYDIS_MNEMONIC_XOR, ZYDIS_MNEMONIC_CMP})
    for (unsigned w : W)
      for (const char *ops : {"r,r", "r,i", "r,m", "m,r", "m,i"})
        f.push_back({m, ops, w, 0});
  for (unsigned w : W)
    for (const char *ops : {"r,r", "r,i", "m,r", "m,i"})
      f.push_back({ZYDIS_MNEMONIC_TEST, ops, w, 0});
  for (unsigned w : W)
    for (const char *ops : {"r,r", "r,i", "r,m", "m,r", "m,i"})
      f.push_back({ZYDIS_MNEMONIC_MOV, ops, w, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_INC, ZYDIS_MNEMONIC_DEC,
                          ZYDIS_MNEMONIC_NEG, ZYDIS_MNEMONIC_NOT})
    for (unsigned w : W)
      for (const char *ops : {"r", "m"})
        f.push_back({m, ops, w, 0});
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_SHL, ZYDIS_MNEMONIC_SHR, ZYDIS_MNEMONIC_SAR,
        ZYDIS_MNEMONIC_ROL, ZYDIS_MNEMONIC_ROR, ZYDIS_MNEMONIC_RCL,
        ZYDIS_MNEMONIC_RCR})
    for (unsigned w : W)
      for (const char *ops : {"r,i", "r,c", "r,1", "m,c"})
        f.push_back({m, ops, w, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_MUL, ZYDIS_MNEMONIC_IMUL})
    for (unsigned w : W)
      for (const char *ops : {"r", "m"})
        f.push_back({m, ops, w, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_DIV, ZYDIS_MNEMONIC_IDIV})
    for (unsigned w : W)
      f.push_back({m, "r", w, 0, Form::SmallDividend});
  for (unsigned w : W3) {
    f.push_back({ZYDIS_MNEMONIC_IMUL, "r,r", w, 0});
    f.push_back({ZYDIS_MNEMONIC_IMUL, "r,m", w, 0});
    f.push_back({ZYDIS_MNEMONIC_IMUL, "r,r,i", w, 0});
    f.push_back({ZYDIS_MNEMONIC_LEA, "r,m", w, 0});
    f.push_back({ZYDIS_MNEMONIC_BSWAP, "r", w == 16 ? 32 : w, 0});
    for (ZydisMnemonic m : {ZYDIS_MNEMONIC_BT, ZYDIS_MNEMONIC_BTS,
                            ZYDIS_MNEMONIC_BTR, ZYDIS_MNEMONIC_BTC}) {
      f.push_back({m, "r,r", w, 0});
      f.push_back({m, "r,i", w, 0});
      f.push_back({m, "m,i", w, 0});
      f.push_back({m, "m,r", w, 0, I::BitOffset});
    }
    for (unsigned cc = ZYDIS_MNEMONIC_CMOVB; cc <= ZYDIS_MNEMONIC_CMOVZ; ++cc)
      if (StringRef(ZydisMnemonicGetString(ZydisMnemonic(cc)))
              .starts_with("cmov"))
        for (const char *ops : {"r,r", "r,m"})
          f.push_back({ZydisMnemonic(cc), ops, w, 0});
  }
  for (unsigned w : {16u, 32u, 64u})
    for (unsigned sw : {8u, 16u})
      if (sw < w) {
        f.push_back({ZYDIS_MNEMONIC_MOVZX, "r,r", w, sw});
        f.push_back({ZYDIS_MNEMONIC_MOVSX, "r,r", w, sw});
        f.push_back({ZYDIS_MNEMONIC_MOVZX, "r,m", w, sw});
        f.push_back({ZYDIS_MNEMONIC_MOVSX, "r,m", w, sw});
      }
  f.push_back({ZYDIS_MNEMONIC_MOVSXD, "r,r", 64, 32});
  f.push_back({ZYDIS_MNEMONIC_MOVSXD, "r,m", 64, 32});
  for (unsigned cc = ZYDIS_MNEMONIC_SETB; cc <= ZYDIS_MNEMONIC_SETZ; ++cc)
    if (StringRef(ZydisMnemonicGetString(ZydisMnemonic(cc)))
            .starts_with("set") &&
        cc != ZYDIS_MNEMONIC_SETSSBSY)
      for (const char *ops : {"r", "m"})
        f.push_back({ZydisMnemonic(cc), ops, 8, 0});
  for (unsigned w : W)
    f.push_back({ZYDIS_MNEMONIC_XCHG, "r,r", w, 0});
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_PADDB, ZYDIS_MNEMONIC_PADDW, ZYDIS_MNEMONIC_PADDD,
        ZYDIS_MNEMONIC_PADDQ, ZYDIS_MNEMONIC_PSUBB, ZYDIS_MNEMONIC_PSUBW,
        ZYDIS_MNEMONIC_PSUBD, ZYDIS_MNEMONIC_PSUBQ, ZYDIS_MNEMONIC_PCMPEQB,
        ZYDIS_MNEMONIC_PCMPEQW, ZYDIS_MNEMONIC_PCMPEQD,
        ZYDIS_MNEMONIC_PCMPEQQ, ZYDIS_MNEMONIC_PXOR, ZYDIS_MNEMONIC_POR,
        ZYDIS_MNEMONIC_PAND, ZYDIS_MNEMONIC_PANDN, ZYDIS_MNEMONIC_XORPS})
    for (const char *ops : {"x,x", "x,m"})
      f.push_back({m, ops, 128, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_MOVDQA, ZYDIS_MNEMONIC_MOVDQU,
                          ZYDIS_MNEMONIC_MOVUPS})
    for (const char *ops : {"x,x", "x,m", "m,x"})
      f.push_back({m, ops, 128, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_MOVNTPS, ZYDIS_MNEMONIC_MOVNTPD,
                          ZYDIS_MNEMONIC_MOVNTDQ})
    f.push_back({m, "m,x", 128, 0});
  for (unsigned w : {32u, 64u})
    f.push_back({ZYDIS_MNEMONIC_MOVNTI, "m,r", w, 0});
  f.push_back({ZYDIS_MNEMONIC_STMXCSR, "m", 32, 0});
  for (const char *ops : {"x,x,i", "x,m,i"})
    f.push_back({ZYDIS_MNEMONIC_PSHUFD, ops, 128, 0});
  f.push_back({ZYDIS_MNEMONIC_MOVD, "x,r", 32, 32});
  f.push_back({ZYDIS_MNEMONIC_MOVD, "r,x", 32, 32});
  f.push_back({ZYDIS_MNEMONIC_MOVQ, "x,r", 64, 64});
  f.push_back({ZYDIS_MNEMONIC_MOVQ, "r,x", 64, 64});
  f.push_back({ZYDIS_MNEMONIC_MOVQ, "x,x", 64, 64});
  // lea rsp, [rsp +/- 8] restores the return address slot without flags.
  const std::vector<uint8_t> rspUp = {0x48, 0x8D, 0x64, 0x24, 0x08};
  const std::vector<uint8_t> rspDown = {0x48, 0x8D, 0x64, 0x24, 0xF8};
  for (const char *ops : {"r", "m", "i"})
    f.push_back({ZYDIS_MNEMONIC_PUSH, ops, 64, 0, Form::None, rspUp});
  for (const char *ops : {"r", "m"})
    f.push_back({ZYDIS_MNEMONIC_POP, ops, 64, 0, Form::None, rspDown});
  // pushfq; and push imm32; popfq with chosen flag images (a random popped
  // value could set TF or DF).
  f.push_back({ZYDIS_MNEMONIC_PUSHFQ, "", 64, 0, Form::None, {}, false,
               {0x9C, 0x48, 0x8D, 0x64, 0x24, 0x08}});
  for (uint32_t img : {0x0u, 0x8D5u, 0x841u, 0x094u, 0x202u})
    f.push_back({ZYDIS_MNEMONIC_POPFQ, "", 64, 0, Form::None, {}, false,
                 {0x68, uint8_t(img), uint8_t(img >> 8), uint8_t(img >> 16),
                  uint8_t(img >> 24), 0x9D}});
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_CBW, ZYDIS_MNEMONIC_CWDE, ZYDIS_MNEMONIC_CDQE,
        ZYDIS_MNEMONIC_CWD, ZYDIS_MNEMONIC_CDQ, ZYDIS_MNEMONIC_CQO,
        ZYDIS_MNEMONIC_CLC, ZYDIS_MNEMONIC_STC, ZYDIS_MNEMONIC_CMC})
    f.push_back({m, "", 0, 0});
  f.push_back({ZYDIS_MNEMONIC_LEAVE, "", 0, 0, Form::FramePointer});

  // Bit scans and counts.
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_BSF, ZYDIS_MNEMONIC_BSR,
                          ZYDIS_MNEMONIC_TZCNT, ZYDIS_MNEMONIC_LZCNT,
                          ZYDIS_MNEMONIC_POPCNT})
    for (unsigned w : W3)
      for (const char *ops : {"r,r", "r,m"})
        f.push_back({m, ops, w, 0, I::SparseSrc, {},
                     w == 32 && (m == ZYDIS_MNEMONIC_BSF ||
                                 m == ZYDIS_MNEMONIC_BSR)});
  // Double shifts (16-bit counts above 16 are undefined: imm only).
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_SHLD, ZYDIS_MNEMONIC_SHRD})
    for (unsigned w : W3)
      for (const char *ops : {"r,r,i", "m,r,i", "r,r,c", "m,r,c"})
        if (w != 16 || StringRef(ops).back() == 'i')
          f.push_back({m, ops, w, 0});
  // Atomics.
  for (unsigned w : W)
    for (const char *ops : {"r,r", "m,r"}) {
      f.push_back({ZYDIS_MNEMONIC_XADD, ops, w, 0});
      f.push_back({ZYDIS_MNEMONIC_CMPXCHG, ops, w, 0, I::EqualAcc, {},
                   w == 32});
    }

  // SSE4.2 crc32: 32-bit accumulator with 8/16/32-bit data, 64-bit with
  // 8/64-bit data.
  for (auto [w, sw] : {std::pair{32u, 8u}, std::pair{32u, 16u},
                       std::pair{32u, 32u}, std::pair{64u, 8u},
                       std::pair{64u, 64u}}) {
    f.push_back({ZYDIS_MNEMONIC_CRC32, "r,r", w, sw});
    f.push_back({ZYDIS_MNEMONIC_CRC32, "r,m", w, sw});
  }
  // SSE integer, xmm/m128 sources.
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_PCMPGTB, ZYDIS_MNEMONIC_PCMPGTW, ZYDIS_MNEMONIC_PCMPGTD,
        ZYDIS_MNEMONIC_PCMPGTQ, ZYDIS_MNEMONIC_PADDUSB, ZYDIS_MNEMONIC_PADDUSW,
        ZYDIS_MNEMONIC_PSUBUSB, ZYDIS_MNEMONIC_PSUBUSW, ZYDIS_MNEMONIC_PADDSB,
        ZYDIS_MNEMONIC_PADDSW, ZYDIS_MNEMONIC_PSUBSB, ZYDIS_MNEMONIC_PSUBSW,
        ZYDIS_MNEMONIC_PAVGB, ZYDIS_MNEMONIC_PAVGW, ZYDIS_MNEMONIC_PMAXUB,
        ZYDIS_MNEMONIC_PMINUB, ZYDIS_MNEMONIC_PMAXSW, ZYDIS_MNEMONIC_PMINSW,
        ZYDIS_MNEMONIC_PMAXUW, ZYDIS_MNEMONIC_PMINUW, ZYDIS_MNEMONIC_PMAXUD,
        ZYDIS_MNEMONIC_PMINUD, ZYDIS_MNEMONIC_PMAXSB, ZYDIS_MNEMONIC_PMINSB,
        ZYDIS_MNEMONIC_PMAXSD, ZYDIS_MNEMONIC_PMINSD, ZYDIS_MNEMONIC_PMULLW,
        ZYDIS_MNEMONIC_PMULLD, ZYDIS_MNEMONIC_PMULHW, ZYDIS_MNEMONIC_PMULHUW,
        ZYDIS_MNEMONIC_PMULUDQ, ZYDIS_MNEMONIC_PMADDWD, ZYDIS_MNEMONIC_PSADBW,
        ZYDIS_MNEMONIC_PUNPCKLBW, ZYDIS_MNEMONIC_PUNPCKLWD,
        ZYDIS_MNEMONIC_PUNPCKLDQ, ZYDIS_MNEMONIC_PUNPCKLQDQ,
        ZYDIS_MNEMONIC_PUNPCKHBW, ZYDIS_MNEMONIC_PUNPCKHWD,
        ZYDIS_MNEMONIC_PUNPCKHDQ, ZYDIS_MNEMONIC_PUNPCKHQDQ,
        ZYDIS_MNEMONIC_UNPCKLPS, ZYDIS_MNEMONIC_UNPCKHPS,
        ZYDIS_MNEMONIC_UNPCKLPD, ZYDIS_MNEMONIC_UNPCKHPD,
        ZYDIS_MNEMONIC_PACKSSWB, ZYDIS_MNEMONIC_PACKSSDW,
        ZYDIS_MNEMONIC_PACKUSWB, ZYDIS_MNEMONIC_PACKUSDW})
    for (const char *ops : {"x,x", "x,m"})
      f.push_back({m, ops, 128, 0});
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_PSLLW, ZYDIS_MNEMONIC_PSLLD, ZYDIS_MNEMONIC_PSLLQ,
        ZYDIS_MNEMONIC_PSRLW, ZYDIS_MNEMONIC_PSRLD, ZYDIS_MNEMONIC_PSRLQ,
        ZYDIS_MNEMONIC_PSRAW, ZYDIS_MNEMONIC_PSRAD})
    for (const char *ops : {"x,x", "x,m", "x,i"})
      f.push_back({m, ops, 128, 0, I::SmallCount});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_PSLLDQ, ZYDIS_MNEMONIC_PSRLDQ})
    f.push_back({m, "x,i", 128, 0});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_PSHUFLW, ZYDIS_MNEMONIC_PSHUFHW,
                          ZYDIS_MNEMONIC_SHUFPS, ZYDIS_MNEMONIC_SHUFPD})
    for (const char *ops : {"x,x,i", "x,m,i"})
      f.push_back({m, ops, 128, 0});
  f.push_back({ZYDIS_MNEMONIC_PEXTRW, "r,x,i", 32, 0});
  f.push_back({ZYDIS_MNEMONIC_PINSRW, "x,r,i", 128, 32});
  f.push_back({ZYDIS_MNEMONIC_PINSRW, "x,m,i", 128, 16});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_PMOVMSKB, ZYDIS_MNEMONIC_MOVMSKPS,
                          ZYDIS_MNEMONIC_MOVMSKPD})
    f.push_back({m, "r,x", 32, 0});
  // Partial-register moves.
  for (auto [m, w] : {std::pair{ZYDIS_MNEMONIC_MOVSS, 32u},
                      std::pair{ZYDIS_MNEMONIC_MOVSD, 64u}}) {
    f.push_back({m, "x,x", 128, 0});
    f.push_back({m, "x,m", 128, w});
    f.push_back({m, "m,x", w, 128});
  }
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_MOVLPS, ZYDIS_MNEMONIC_MOVHPS,
                          ZYDIS_MNEMONIC_MOVLPD, ZYDIS_MNEMONIC_MOVHPD}) {
    f.push_back({m, "x,m", 128, 64});
    f.push_back({m, "m,x", 64, 128});
  }
  f.push_back({ZYDIS_MNEMONIC_MOVLHPS, "x,x", 128, 0});
  f.push_back({ZYDIS_MNEMONIC_MOVHLPS, "x,x", 128, 0});

  // Floating point.
  for (auto [sfx, fw] : {std::pair{"s", 32u}, std::pair{"d", 64u}}) {
    I init = fw == 32 ? I::Float32 : I::Float64;
    auto mnem = [](const std::string &name) {
      for (unsigned m = 0; m <= ZYDIS_MNEMONIC_MAX_VALUE; ++m)
        if (name == ZydisMnemonicGetString(ZydisMnemonic(m)))
          return ZydisMnemonic(m);
      llvm_unreachable("unknown mnemonic");
    };
    for (const char *op : {"add", "sub", "mul", "div", "min", "max", "sqrt"}) {
      ZydisMnemonic sc = mnem(std::string(op) + "s" + sfx);
      ZydisMnemonic pk = mnem(std::string(op) + "p" + sfx);
      f.push_back({sc, "x,x", 128, 0, init});
      f.push_back({sc, "x,m", 128, fw, init});
      f.push_back({pk, "x,x", 128, 0, init});
      f.push_back({pk, "x,m", 128, 128, init});
    }
    for (ZydisMnemonic m : {mnem(std::string("ucomis") + sfx),
                            mnem(std::string("comis") + sfx)}) {
      f.push_back({m, "x,x", 128, 0, init});
      f.push_back({m, "x,m", 128, fw, init});
    }
    for (unsigned w : {32u, 64u}) {
      ZydisMnemonic toF = mnem(std::string("cvtsi2s") + sfx);
      f.push_back({toF, "x,r", 128, w});
      f.push_back({toF, "x,m", 128, w});
      for (const char *cv : {"cvtts", "cvts"}) {
        ZydisMnemonic toI = mnem(std::string(cv) + sfx + "2si");
        f.push_back({toI, "r,x", w, 0, init});
        f.push_back({toI, "r,m", w, fw, init});
      }
    }
  }
  for (auto [m, fw] : {std::pair{ZYDIS_MNEMONIC_CMPSS, 32u},
                       std::pair{ZYDIS_MNEMONIC_CMPSD, 64u},
                       std::pair{ZYDIS_MNEMONIC_CMPPS, 32u},
                       std::pair{ZYDIS_MNEMONIC_CMPPD, 64u}}) {
    bool packed = m == ZYDIS_MNEMONIC_CMPPS || m == ZYDIS_MNEMONIC_CMPPD;
    I init = fw == 32 ? I::Float32 : I::Float64;
    f.push_back({m, "x,x,i", 128, 0, init});
    f.push_back({m, "x,m,i", 128, packed ? 128 : fw, init});
  }
  // AES-NI and SSE4.2 string compares (lifted to LLVM intrinsics).
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_AESENC, ZYDIS_MNEMONIC_AESENCLAST, ZYDIS_MNEMONIC_AESDEC,
        ZYDIS_MNEMONIC_AESDECLAST, ZYDIS_MNEMONIC_AESIMC})
    for (const char *ops : {"x,x", "x,m"})
      f.push_back({m, ops, 128, 128});
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_AESKEYGENASSIST, ZYDIS_MNEMONIC_PCMPISTRI,
        ZYDIS_MNEMONIC_PCMPISTRM, ZYDIS_MNEMONIC_PCMPESTRI,
        ZYDIS_MNEMONIC_PCMPESTRM})
    for (const char *ops : {"x,x,i", "x,m,i"})
      f.push_back({m, ops, 128, 128});
  // SSSE3 / SSE4.1.
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_PSHUFB, ZYDIS_MNEMONIC_PABSB, ZYDIS_MNEMONIC_PABSW,
        ZYDIS_MNEMONIC_PABSD, ZYDIS_MNEMONIC_PTEST})
    for (const char *ops : {"x,x", "x,m"})
      f.push_back({m, ops, 128, 0});
  for (auto [m, init, scalar] :
       {std::tuple{ZYDIS_MNEMONIC_ROUNDSS, I::Float32, 32u},
        std::tuple{ZYDIS_MNEMONIC_ROUNDSD, I::Float64, 64u},
        std::tuple{ZYDIS_MNEMONIC_ROUNDPS, I::Float32, 128u},
        std::tuple{ZYDIS_MNEMONIC_ROUNDPD, I::Float64, 128u}}) {
    f.push_back({m, "x,x,i", 128, 0, init});
    f.push_back({m, "x,m,i", 128, scalar, init});
  }
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_PHADDW, ZYDIS_MNEMONIC_PHADDD, ZYDIS_MNEMONIC_PHADDSW,
        ZYDIS_MNEMONIC_PHSUBW, ZYDIS_MNEMONIC_PHSUBD, ZYDIS_MNEMONIC_PHSUBSW})
    for (const char *ops : {"x,x", "x,m"}) {
      Form form{m, ops, 128, 0};
      form.hostOnly = true;
      f.push_back(form);
    }
  for (auto [m, init] : {std::pair{ZYDIS_MNEMONIC_HADDPS, I::Float32},
                         std::pair{ZYDIS_MNEMONIC_HSUBPS, I::Float32},
                         std::pair{ZYDIS_MNEMONIC_HADDPD, I::Float64},
                         std::pair{ZYDIS_MNEMONIC_HSUBPD, I::Float64}})
    for (const char *ops : {"x,x", "x,m"})
      f.push_back({m, ops, 128, 0, init});
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_PALIGNR, ZYDIS_MNEMONIC_PBLENDW,
                          ZYDIS_MNEMONIC_BLENDPS, ZYDIS_MNEMONIC_BLENDPD})
    for (const char *ops : {"x,x,i", "x,m,i"})
      f.push_back({m, ops, 128, 0});
  for (auto [ins, ext, lw] : {std::tuple{ZYDIS_MNEMONIC_PINSRB,
                                         ZYDIS_MNEMONIC_PEXTRB, 8u},
                              std::tuple{ZYDIS_MNEMONIC_PINSRD,
                                         ZYDIS_MNEMONIC_PEXTRD, 32u},
                              std::tuple{ZYDIS_MNEMONIC_PINSRQ,
                                         ZYDIS_MNEMONIC_PEXTRQ, 64u}}) {
    f.push_back({ins, "x,r,i", 128, lw == 64 ? 64u : 32u});
    f.push_back({ins, "x,m,i", 128, lw});
    f.push_back({ext, "r,x,i", lw == 64 ? 64u : 32u, 0});
    f.push_back({ext, "m,x,i", lw, 0});
  }
  f.push_back({ZYDIS_MNEMONIC_PEXTRW, "m,x,i", 16, 0});
  for (auto [m, src] : {std::pair{ZYDIS_MNEMONIC_PMOVZXBW, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXBD, 32u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXBQ, 16u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXWD, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXWQ, 32u},
                        std::pair{ZYDIS_MNEMONIC_PMOVZXDQ, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXBW, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXBD, 32u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXBQ, 16u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXWD, 64u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXWQ, 32u},
                        std::pair{ZYDIS_MNEMONIC_PMOVSXDQ, 64u}}) {
    f.push_back({m, "x,x", 128, 0});
    f.push_back({m, "x,m", 128, src});
  }
  // String instructions, plain and rep/repe/repne (raw bytes).
  for (auto [m, op] : {std::pair{ZYDIS_MNEMONIC_MOVSB, 0xA4},
                       std::pair{ZYDIS_MNEMONIC_STOSB, 0xAA},
                       std::pair{ZYDIS_MNEMONIC_LODSB, 0xAC},
                       std::pair{ZYDIS_MNEMONIC_CMPSB, 0xA6},
                       std::pair{ZYDIS_MNEMONIC_SCASB, 0xAE}}) {
    bool cmp = op == 0xA6 || op == 0xAE;
    for (unsigned w : W) {
      std::vector<uint8_t> insn;
      if (w == 16)
        insn.push_back(0x66);
      if (w == 64)
        insn.push_back(0x48);
      insn.push_back(uint8_t(w == 8 ? op : op + 1));
      for (int rep : {0, 0xF3, 0xF2}) {
        if (rep == 0xF2 && !cmp)
          continue;
        std::vector<uint8_t> bytes;
        if (rep)
          bytes.push_back(uint8_t(rep));
        bytes.insert(bytes.end(), insn.begin(), insn.end());
        f.push_back({m, "", w, 0, I::String, {}, false, bytes});
      }
    }
  }
  f.push_back({ZYDIS_MNEMONIC_CVTSS2SD, "x,x", 128, 0, I::Float32});
  f.push_back({ZYDIS_MNEMONIC_CVTSS2SD, "x,m", 128, 32, I::Float32});
  f.push_back({ZYDIS_MNEMONIC_CVTSD2SS, "x,x", 128, 0, I::Float64});
  f.push_back({ZYDIS_MNEMONIC_CVTSD2SS, "x,m", 128, 64, I::Float64});
  for (auto [m, init] : {std::pair{ZYDIS_MNEMONIC_CVTDQ2PD, I::None},
                         std::pair{ZYDIS_MNEMONIC_CVTDQ2PS, I::None},
                         std::pair{ZYDIS_MNEMONIC_CVTTPS2DQ, I::Float32},
                         std::pair{ZYDIS_MNEMONIC_CVTPS2PD, I::Float32},
                         std::pair{ZYDIS_MNEMONIC_CVTPD2PS, I::Float64},
                         std::pair{ZYDIS_MNEMONIC_CVTTPD2DQ, I::Float64},
                         std::pair{ZYDIS_MNEMONIC_CVTPS2DQ, I::Float32},
                         std::pair{ZYDIS_MNEMONIC_CVTPD2DQ, I::Float64},
                         std::pair{ZYDIS_MNEMONIC_MOVSLDUP, I::None},
                         std::pair{ZYDIS_MNEMONIC_MOVSHDUP, I::None}})
    f.push_back({m, "x,x", 128, 0, init});
  f.push_back({ZYDIS_MNEMONIC_MOVDDUP, "x,x", 128, 0});
  f.push_back({ZYDIS_MNEMONIC_MOVDDUP, "x,m", 128, 64});
  return f;
}

ZydisRegister gprOf(unsigned idx, unsigned width) {
  switch (width) {
  case 8: return ZydisRegisterEncode(ZYDIS_REGCLASS_GPR8, idx);
  case 16: return ZydisRegisterEncode(ZYDIS_REGCLASS_GPR16, idx);
  case 32: return ZydisRegisterEncode(ZYDIS_REGCLASS_GPR32, idx);
  default: return ZydisRegisterEncode(ZYDIS_REGCLASS_GPR64, idx);
  }
}

/// One encoded variant of a form plus what the trial must set up.
struct Encoded {
  std::vector<uint8_t> bytes;
  int baseReg = -1; // GPR index that must hold the scratch pointer
  int64_t disp = 0; // memory displacement from that pointer
  int gpr[4] = {-1, -1, -1, -1}; // GPR index per operand (full register)
  int xmm[4] = {-1, -1, -1, -1}; // XMM index per operand
  uint32_t undefinedFlags = 0;
  bool vex = false; // VEX-encoded: Unicorn cannot run it
  std::string text;
};

std::optional<Encoded> encodeForm(const Form &form, std::mt19937_64 &rng) {
  if (!form.raw.empty()) {
    Encoded enc;
    enc.bytes = form.raw;
    enc.bytes.push_back(0xC3);
    ZydisDecoder dec;
    ZydisDecoderInit(&dec, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    ZydisDecodedInstruction insn;
    ZydisDecodedOperand dops[ZYDIS_MAX_OPERAND_COUNT];
    if (ZYAN_FAILED(ZydisDecoderDecodeFull(&dec, form.raw.data(),
                                           form.raw.size(), &insn, dops)))
      return std::nullopt;
    ZydisFormatter fmt;
    ZydisFormatterInit(&fmt, ZYDIS_FORMATTER_STYLE_INTEL);
    char text[128];
    ZydisFormatterFormatInstruction(&fmt, &insn, dops,
                                    insn.operand_count_visible, text,
                                    sizeof(text), 0, nullptr);
    enc.text = text;
    return enc;
  }
  for (int attempt = 0; attempt < 64; ++attempt) {
    ZydisEncoderRequest req;
    std::memset(&req, 0, sizeof(req));
    req.machine_mode = ZYDIS_MACHINE_MODE_LONG_64;
    req.mnemonic = form.mnemonic;
    // AVX-512-only instructions: EVEX (the default leaves it out).
    if (form.mnemonic == ZYDIS_MNEMONIC_VPMULLQ)
      req.allowed_encodings = ZYDIS_ENCODABLE_ENCODING_EVEX;
    Encoded enc;
    // Memory base: any GPR but rsp; data registers avoid it.
    unsigned base = rng() % 15;
    if (base >= 4)
      ++base;
    // EqualAcc rewrites rAX, so it cannot hold the pointer.
    if (form.init == Form::EqualAcc && base == 0)
      continue;
    StringRef ops(form.operands);
    SmallVector<StringRef> parts;
    if (!ops.empty())
      ops.split(parts, ',');
    req.operand_count = parts.size();
    for (unsigned i = 0; i < parts.size(); ++i) {
      ZydisEncoderOperand &o = req.operands[i];
      unsigned w =
          (i == form.srcIdx && form.srcWidth) ? form.srcWidth : form.width;
      if (parts[i].front() == 'm' && form.memWidth)
        w = form.memWidth;
      switch (parts[i].front()) {
      case 'r': {
        unsigned maxId = w == 8 ? 20 : 16;
        // GPR8 ids: al..bl, ah..bh, spl..dil, r8b..r15b.
        auto gprIndex = [&](unsigned id) {
          return w == 8 ? (id < 4 ? id : id - 4) : id;
        };
        unsigned id;
        do
          id = rng() % maxId;
        while (gprIndex(id) == base || gprIndex(id) == 4 ||
               // divisors must not alias the rDX:rAX dividend
               (form.init == Form::SmallDividend &&
                (gprIndex(id) == 0 || gprIndex(id) == 2)));
        o.type = ZYDIS_OPERAND_TYPE_REGISTER;
        o.reg.value = w == 8 ? ZydisRegisterEncode(ZYDIS_REGCLASS_GPR8, id)
                             : gprOf(id, w);
        // ah..bh are not full registers; leave them out of the setup.
        if (!(w == 8 && id >= 4 && id < 8))
          enc.gpr[i] = gprIndex(id);
        break;
      }
      case 'm':
        o.type = ZYDIS_OPERAND_TYPE_MEMORY;
        o.mem.base = gprOf(base, 64);
        // Keep vector operands aligned (movaps-style faults).
        o.mem.displacement = int8_t(rng()) & (w >= 256   ? ~31
                                              : w >= 128 ? ~15
                                                         : ~0);
        // Zydis wants LEA's memory operand sized by the address width.
        o.mem.size = form.mnemonic == ZYDIS_MNEMONIC_LEA ? 8 : w / 8;
        enc.baseReg = base;
        enc.disp = o.mem.displacement;
        break;
      case 'i': {
        o.type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        int64_t v = int64_t(rng());
        bool isShift = form.mnemonic == ZYDIS_MNEMONIC_SHL ||
                       form.mnemonic == ZYDIS_MNEMONIC_SHR ||
                       form.mnemonic == ZYDIS_MNEMONIC_SAR ||
                       form.mnemonic == ZYDIS_MNEMONIC_ROL ||
                       form.mnemonic == ZYDIS_MNEMONIC_ROR ||
                       form.mnemonic == ZYDIS_MNEMONIC_RCL ||
                       form.mnemonic == ZYDIS_MNEMONIC_RCR ||
                       form.mnemonic == ZYDIS_MNEMONIC_BT ||
                       form.mnemonic == ZYDIS_MNEMONIC_BTS ||
                       form.mnemonic == ZYDIS_MNEMONIC_BTR ||
                       form.mnemonic == ZYDIS_MNEMONIC_BTC;
        bool dshift = form.mnemonic == ZYDIS_MNEMONIC_SHLD ||
                      form.mnemonic == ZYDIS_MNEMONIC_SHRD;
        if (dshift && form.width == 16)
          v = rng() % 17;
        else if (isShift || dshift)
          v = rng() % 64;
        else if (form.init == Form::SmallCount ||
                 form.mnemonic == ZYDIS_MNEMONIC_PSLLDQ ||
                 form.mnemonic == ZYDIS_MNEMONIC_PSRLDQ)
          v = rng() % 80;
        else if (form.mnemonic == ZYDIS_MNEMONIC_CMPSS ||
                 form.mnemonic == ZYDIS_MNEMONIC_CMPSD ||
                 form.mnemonic == ZYDIS_MNEMONIC_CMPPS ||
                 form.mnemonic == ZYDIS_MNEMONIC_CMPPD)
          v = rng() % 8; // legacy SSE predicates
        else if (form.mnemonic == ZYDIS_MNEMONIC_VCMPSS ||
                 form.mnemonic == ZYDIS_MNEMONIC_VCMPSD ||
                 form.mnemonic == ZYDIS_MNEMONIC_VCMPPS ||
                 form.mnemonic == ZYDIS_MNEMONIC_VCMPPD)
          v = rng() % 32; // AVX predicates
        else if (form.mnemonic == ZYDIS_MNEMONIC_VCVTPS2PH)
          v = rng() % 2 ? 0 : 4 + rng() % 4; // round to nearest
        else if (form.width >= 128 || (form.width == 32 && i == 2))
          v = int8_t(rng()); // shuffle selectors and lane indices
        else if (w == 8 || rng() % 2)
          v = int8_t(v);
        else if (w == 16)
          v = int16_t(v);
        else if (!(form.mnemonic == ZYDIS_MNEMONIC_MOV && w == 64 &&
                   parts[0] == "r"))
          v = int32_t(v);
        o.imm.s = v;
        break;
      }
      case 'c':
        o.type = ZYDIS_OPERAND_TYPE_REGISTER;
        o.reg.value = ZYDIS_REGISTER_CL;
        break;
      case 'k': // EVEX opmask operand: k0, no masking
        o.type = ZYDIS_OPERAND_TYPE_REGISTER;
        o.reg.value = ZYDIS_REGISTER_K0;
        break;
      case 'x':
      case 'y':
        o.type = ZYDIS_OPERAND_TYPE_REGISTER;
        enc.xmm[i] = rng() % 16;
        o.reg.value = ZydisRegisterEncode(
            parts[i].front() == 'x' ? ZYDIS_REGCLASS_XMM : ZYDIS_REGCLASS_YMM,
            enc.xmm[i]);
        // vblendvps etc.: register in imm[7:4] (not EVEX forms with k0)
        o.reg.is4 = i == 3 && parts[1] != "k";
        break;
      case '1':
        o.type = ZYDIS_OPERAND_TYPE_IMMEDIATE;
        o.imm.u = 1;
        break;
      }
    }
    if (form.width && parts.empty())
      req.operand_size_hint = ZydisOperandSizeHint(form.width / 8);
    uint8_t buf[ZYDIS_MAX_INSTRUCTION_LENGTH];
    ZyanUSize len = sizeof(buf);
    if (ZYAN_FAILED(ZydisEncoderEncodeInstruction(&req, buf, &len)))
      continue;
    // A memory base that a register operand aliases would make the
    // pointer setup ambiguous; the register choice above avoids it.
    enc.bytes.assign(buf, buf + len);
    enc.bytes.insert(enc.bytes.end(), form.suffix.begin(), form.suffix.end());
    enc.bytes.push_back(0xC3); // ret

    ZydisDecoder dec;
    ZydisDecoderInit(&dec, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
    ZydisDecodedInstruction insn;
    ZydisDecodedOperand dops[ZYDIS_MAX_OPERAND_COUNT];
    if (ZYAN_FAILED(ZydisDecoderDecodeFull(&dec, buf, len, &insn, dops)))
      continue;
    if (insn.cpu_flags)
      enc.undefinedFlags = insn.cpu_flags->undefined;
    // VEX and EVEX (AVX-512) code: Unicorn cannot run it.
    enc.vex = insn.encoding == ZYDIS_INSTRUCTION_ENCODING_VEX ||
              insn.encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX;
    // Shifts/rotates: OF is architecturally undefined unless the count is 1.
    bool shiftLike = form.mnemonic == ZYDIS_MNEMONIC_SHL ||
                     form.mnemonic == ZYDIS_MNEMONIC_SHR ||
                     form.mnemonic == ZYDIS_MNEMONIC_SAR ||
                     form.mnemonic == ZYDIS_MNEMONIC_ROL ||
                     form.mnemonic == ZYDIS_MNEMONIC_ROR ||
                     form.mnemonic == ZYDIS_MNEMONIC_RCL ||
                     form.mnemonic == ZYDIS_MNEMONIC_RCR;
    // Zydis marks OF undefined for every rotate; it is defined for an
    // immediate count of 1.
    if (shiftLike) {
      bool one = dops[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
                 dops[1].imm.value.u == 1;
      if (one)
        enc.undefinedFlags &= ~(1u << 11);
      else
        enc.undefinedFlags |= 1u << 11;
    }
    ZydisFormatter fmt;
    ZydisFormatterInit(&fmt, ZYDIS_FORMATTER_STYLE_INTEL);
    char text[128];
    ZydisFormatterFormatInstruction(&fmt, &insn, dops,
                                    insn.operand_count_visible, text,
                                    sizeof(text), 0, nullptr);
    enc.text = text;
    return enc;
  }
  return std::nullopt;
}

ZydisMnemonic mnemonicNamed(StringRef name) {
  for (unsigned m = 0; m <= ZYDIS_MNEMONIC_MAX_VALUE; ++m)
    if (name == ZydisMnemonicGetString(ZydisMnemonic(m)))
      return ZydisMnemonic(m);
  return ZYDIS_MNEMONIC_INVALID;
}

bool encodable(const Form &f) {
  std::mt19937_64 r(7);
  return encodeForm(f, r).has_value();
}

/// VEX forms of the legacy SSE forms: the VEX mnemonic with an extra vvvv
/// source after the destination, or with the same operands; then the
/// 256-bit form (x -> y for all operands, all but the last or all but the
/// first; memory twice as wide or as wide). The encoder decides which
/// shapes exist.
std::vector<Form> vexForms(const std::vector<Form> &legacy) {
  std::vector<Form> out;
  auto joinOps = [](ArrayRef<std::string> ops) {
    std::string r;
    for (const std::string &o : ops)
      r += (r.empty() ? "" : ",") + o;
    return r;
  };
  // Operand strings must outlive the forms.
  static std::vector<std::unique_ptr<std::string>> strings;
  auto keep = [&](std::string str) {
    strings.push_back(std::make_unique<std::string>(std::move(str)));
    return strings.back()->c_str();
  };
  for (const Form &l : legacy) {
    if (!l.raw.empty() || !StringRef(l.operands).contains('x'))
      continue;
    ZydisMnemonic vm = mnemonicNamed(
        ("v" + StringRef(ZydisMnemonicGetString(l.mnemonic))).str());
    if (vm == ZYDIS_MNEMONIC_INVALID)
      continue;
    SmallVector<StringRef> parts;
    StringRef(l.operands).split(parts, ',');
    std::vector<std::string> ops(parts.begin(), parts.end());
    int memIdx = -1;
    for (unsigned i = 0; i < ops.size(); ++i)
      if (ops[i] == "m")
        memIdx = i;
    unsigned memw = memIdx < 0 ? 0
                    : unsigned(memIdx) == l.srcIdx && l.srcWidth
                        ? l.srcWidth
                        : l.width;
    std::optional<Form> v128;
    for (bool insert : {true, false}) {
      if (insert && ops[0] != "x")
        continue;
      std::vector<std::string> vops = ops;
      Form f = l;
      f.mnemonic = vm;
      if (insert) {
        vops.insert(vops.begin() + 1, "x");
        f.srcIdx = l.srcIdx + 1;
        f.countIdx = l.countIdx + 1;
      }
      f.operands = keep(joinOps(vops));
      f.memWidth = memw;
      if (encodable(f)) {
        v128 = f;
        break;
      }
    }
    if (!v128)
      continue;
    out.push_back(*v128);
    SmallVector<StringRef> vparts;
    StringRef(v128->operands).split(vparts, ',');
    std::vector<unsigned> xs;
    for (unsigned i = 0; i < vparts.size(); ++i)
      if (vparts[i] == "x")
        xs.push_back(i);
    bool found = false;
    for (int skip : {-1, int(xs.size()) - 1, 0}) {
      for (unsigned mw : {2 * memw, memw}) {
        std::vector<std::string> wops(vparts.begin(), vparts.end());
        for (unsigned k = 0; k < xs.size(); ++k)
          if (int(k) != skip)
            wops[xs[k]] = "y";
        Form f = *v128;
        f.operands = keep(joinOps(wops));
        f.width = l.width == 128 ? 256 : l.width;
        f.memWidth = mw;
        if (encodable(f)) {
          out.push_back(f);
          found = true;
          break;
        }
        if (!memw)
          break;
      }
      if (found || xs.size() < 2)
        break;
    }
  }
  return out;
}

/// AVX/AVX2/FMA forms without a legacy SSE counterpart.
std::vector<Form> avxForms() {
  std::vector<Form> f;
  auto add = [&](ZydisMnemonic m, const char *ops, unsigned w,
                 unsigned memw = 0, Form::Init init = Form::None,
                 int countIdx = 1) {
    Form form{m, ops, w, 0, init};
    form.memWidth = memw;
    form.countIdx = countIdx;
    f.push_back(form);
  };
  add(ZYDIS_MNEMONIC_VSTMXCSR, "m", 32);
  add(ZYDIS_MNEMONIC_VZEROUPPER, "", 0);
  add(ZYDIS_MNEMONIC_VZEROALL, "", 0);
  add(ZYDIS_MNEMONIC_VBROADCASTSS, "x,m", 128, 32);
  add(ZYDIS_MNEMONIC_VBROADCASTSS, "y,m", 256, 32);
  add(ZYDIS_MNEMONIC_VBROADCASTSS, "x,x", 128);
  add(ZYDIS_MNEMONIC_VBROADCASTSS, "y,x", 256);
  add(ZYDIS_MNEMONIC_VBROADCASTSD, "y,m", 256, 64);
  add(ZYDIS_MNEMONIC_VBROADCASTSD, "y,x", 256);
  add(ZYDIS_MNEMONIC_VBROADCASTF128, "y,m", 256, 128);
  add(ZYDIS_MNEMONIC_VBROADCASTI128, "y,m", 256, 128);
  for (auto [m, lw] : {std::pair{ZYDIS_MNEMONIC_VPBROADCASTB, 8u},
                       std::pair{ZYDIS_MNEMONIC_VPBROADCASTW, 16u},
                       std::pair{ZYDIS_MNEMONIC_VPBROADCASTD, 32u},
                       std::pair{ZYDIS_MNEMONIC_VPBROADCASTQ, 64u}}) {
    add(m, "x,x", 128);
    add(m, "x,m", 128, lw);
    add(m, "y,x", 256);
    add(m, "y,m", 256, lw);
  }
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_VINSERTF128, ZYDIS_MNEMONIC_VINSERTI128}) {
    add(m, "y,y,x,i", 256);
    add(m, "y,y,m,i", 256, 128);
  }
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_VEXTRACTF128, ZYDIS_MNEMONIC_VEXTRACTI128}) {
    add(m, "x,y,i", 256);
    add(m, "m,y,i", 256, 128);
  }
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_VPERM2F128, ZYDIS_MNEMONIC_VPERM2I128}) {
    add(m, "y,y,y,i", 256);
    add(m, "y,y,m,i", 256, 256);
  }
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_VPERMQ, ZYDIS_MNEMONIC_VPERMPD}) {
    add(m, "y,y,i", 256);
    add(m, "y,m,i", 256, 256);
  }
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_VPERMD, ZYDIS_MNEMONIC_VPERMPS}) {
    add(m, "y,y,y", 256);
    add(m, "y,y,m", 256, 256);
  }
  // AVX-512DQ, unmasked on xmm/ymm 0-15 (EVEX; needs a host with it).
  add(ZYDIS_MNEMONIC_VPMULLQ, "x,k,x,x", 128);
  add(ZYDIS_MNEMONIC_VPMULLQ, "x,k,x,m", 128, 128);
  add(ZYDIS_MNEMONIC_VPMULLQ, "y,k,y,y", 256);
  add(ZYDIS_MNEMONIC_VPMULLQ, "y,k,y,m", 256, 256);
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_VPERMILPS, ZYDIS_MNEMONIC_VPERMILPD}) {
    add(m, "x,x,i", 128);
    add(m, "x,m,i", 128, 128);
    add(m, "y,y,i", 256);
    add(m, "y,m,i", 256, 256);
    add(m, "x,x,x", 128);
    add(m, "x,x,m", 128, 128);
    add(m, "y,y,y", 256);
    add(m, "y,y,m", 256, 256);
  }
  add(ZYDIS_MNEMONIC_VPBLENDD, "x,x,x,i", 128);
  add(ZYDIS_MNEMONIC_VPBLENDD, "x,x,m,i", 128, 128);
  add(ZYDIS_MNEMONIC_VPBLENDD, "y,y,y,i", 256);
  add(ZYDIS_MNEMONIC_VPBLENDD, "y,y,m,i", 256, 256);
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_VPBLENDVB, ZYDIS_MNEMONIC_VBLENDVPS,
                          ZYDIS_MNEMONIC_VBLENDVPD}) {
    add(m, "x,x,x,x", 128);
    add(m, "x,x,m,x", 128, 128);
    add(m, "y,y,y,y", 256);
    add(m, "y,y,m,y", 256, 256);
  }
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_PBLENDVB, ZYDIS_MNEMONIC_BLENDVPS,
                          ZYDIS_MNEMONIC_BLENDVPD}) {
    add(m, "x,x", 128);
    add(m, "x,m", 128, 128);
  }
  for (ZydisMnemonic m :
       {ZYDIS_MNEMONIC_VMASKMOVPS, ZYDIS_MNEMONIC_VMASKMOVPD,
        ZYDIS_MNEMONIC_VPMASKMOVD, ZYDIS_MNEMONIC_VPMASKMOVQ}) {
    add(m, "x,x,m", 128, 128);
    add(m, "y,y,m", 256, 256);
    add(m, "m,x,x", 128, 128);
    add(m, "m,y,y", 256, 256);
  }
  for (auto [m, init] :
       {std::pair{ZYDIS_MNEMONIC_VPSLLVD, Form::VarCount32},
        std::pair{ZYDIS_MNEMONIC_VPSLLVQ, Form::VarCount64},
        std::pair{ZYDIS_MNEMONIC_VPSRLVD, Form::VarCount32},
        std::pair{ZYDIS_MNEMONIC_VPSRLVQ, Form::VarCount64},
        std::pair{ZYDIS_MNEMONIC_VPSRAVD, Form::VarCount32}}) {
    add(m, "x,x,x", 128, 0, init, 2);
    add(m, "x,x,m", 128, 128, init, 2);
    add(m, "y,y,y", 256, 0, init, 2);
    add(m, "y,y,m", 256, 256, init, 2);
  }
  // BMI1 / BMI2 (VEX-encoded GPR instructions).
  for (unsigned w : {32u, 64u}) {
    for (ZydisMnemonic m : {ZYDIS_MNEMONIC_ANDN, ZYDIS_MNEMONIC_PDEP,
                            ZYDIS_MNEMONIC_PEXT, ZYDIS_MNEMONIC_MULX}) {
      add(m, "r,r,r", w);
      add(m, "r,r,m", w, w);
    }
    for (ZydisMnemonic m : {ZYDIS_MNEMONIC_BLSI, ZYDIS_MNEMONIC_BLSR,
                            ZYDIS_MNEMONIC_BLSMSK}) {
      add(m, "r,r", w);
      add(m, "r,m", w, w);
    }
    for (ZydisMnemonic m : {ZYDIS_MNEMONIC_BEXTR, ZYDIS_MNEMONIC_BZHI}) {
      add(m, "r,r,r", w, 0, Form::SmallCtl, 2);
      add(m, "r,m,r", w, w, Form::SmallCtl, 2);
    }
    for (ZydisMnemonic m : {ZYDIS_MNEMONIC_SHLX, ZYDIS_MNEMONIC_SHRX,
                            ZYDIS_MNEMONIC_SARX}) {
      add(m, "r,r,r", w);
      add(m, "r,m,r", w, w);
    }
    add(ZYDIS_MNEMONIC_RORX, "r,r,i", w);
    add(ZYDIS_MNEMONIC_RORX, "r,m,i", w, w);
  }
  // F16C (vcvtps2ph immediates restricted to round-to-nearest).
  add(ZYDIS_MNEMONIC_VCVTPH2PS, "x,x", 128);
  add(ZYDIS_MNEMONIC_VCVTPH2PS, "x,m", 128, 64);
  add(ZYDIS_MNEMONIC_VCVTPH2PS, "y,x", 256);
  add(ZYDIS_MNEMONIC_VCVTPH2PS, "y,m", 256, 128);
  add(ZYDIS_MNEMONIC_VCVTPS2PH, "x,x,i", 128, 0, Form::Float32);
  add(ZYDIS_MNEMONIC_VCVTPS2PH, "m,x,i", 128, 64, Form::Float32);
  add(ZYDIS_MNEMONIC_VCVTPS2PH, "x,y,i", 256, 0, Form::Float32);
  add(ZYDIS_MNEMONIC_VCVTPS2PH, "m,y,i", 256, 128, Form::Float32);
  // 256-bit sources narrowed to xmm, from memory.
  for (auto [m, init] : {std::pair{ZYDIS_MNEMONIC_VCVTPD2PS, Form::Float64},
                         std::pair{ZYDIS_MNEMONIC_VCVTTPD2DQ, Form::Float64},
                         std::pair{ZYDIS_MNEMONIC_VCVTPD2DQ, Form::Float64}})
    add(m, "x,m", 256, 256, init);
  for (ZydisMnemonic m : {ZYDIS_MNEMONIC_VTESTPS, ZYDIS_MNEMONIC_VTESTPD}) {
    add(m, "x,x", 128);
    add(m, "x,m", 128, 128);
    add(m, "y,y", 256);
    add(m, "y,m", 256, 256);
  }
  for (const char *op : {"fmadd", "fmsub", "fnmadd", "fnmsub"})
    for (const char *order : {"132", "213", "231"})
      for (auto [sfx, fw] : {std::pair{"ps", 32u}, std::pair{"pd", 64u},
                             std::pair{"ss", 32u}, std::pair{"sd", 64u}}) {
        ZydisMnemonic m = mnemonicNamed(
            (Twine("v") + op + order + sfx).str());
        Form::Init init = fw == 32 ? Form::Float32 : Form::Float64;
        bool scalar = StringRef(sfx) == "ss" || StringRef(sfx) == "sd";
        add(m, "x,x,x", 128, 0, init);
        add(m, "x,x,m", 128, scalar ? fw : 128, init);
        if (!scalar) {
          add(m, "y,y,y", 256, 0, init);
          add(m, "y,y,m", 256, 256, init);
        }
      }
  return f;
}

int runForms(mlir::MLIRContext &ctx) {
  constexpr uint64_t kCodeAddr = 0x20000000;
  BinaryImage pageImage =
      BinaryImage::fromBytes(kCodeAddr, std::vector<uint8_t>(kPage, 0));
  Harness harness(pageImage);
  if (!harness.setup()) {
    errs() << harness.error() << "\n";
    return 2;
  }
  std::mt19937_64 rng(seed);
  std::mt19937_64 inputRng(seed + 1);
  // Mostly moderate values that convert to integers in range, plus random
  // bit patterns, signed zeros, infinities and NaNs.
  // Integer conversion boundaries (cvtt*2si range checks).
  const double kEdges[] = {0x1p31,  -0x1p31,       0x1p31 - 0.5,
                           -0x1p31 - 0.5, -0x1p31 - 1, 0x1p31 - 1,
                           0x1p63,  -0x1p63,       0x1p63 - 1024,
                           -0x1p63 - 2048, 0.5,    -0.5,
                           1.5,     2.5,           -2.5};
  auto randomFloat = [&]() -> double {
    switch (inputRng() % 18) {
    case 16: case 17:
      return kEdges[inputRng() % std::size(kEdges)];
    case 0: return 0.0;
    case 1: return -0.0;
    case 2: return (inputRng() % 2 ? 1 : -1) * HUGE_VAL;
    case 3: return std::nan("");
    case 4: case 5: case 6: {
      uint64_t bits = inputRng();
      double d;
      std::memcpy(&d, &bits, 8);
      return d;
    }
    default:
      return std::ldexp(double(int64_t(inputRng())) / double(1ull << 62),
                        int(inputRng() % 80) - 20);
    }
  };
  unsigned tested = 0, failedForms = 0, skippedTrials = 0;
  constexpr uint32_t kAllFlags = (1 << 0) | (1 << 2) | (1 << 4) | (1 << 6) |
                                 (1 << 7) | (1 << 11);
  std::vector<Form> allForms = buildForms();
  std::vector<Form> vex = vexForms(allForms);
  std::vector<Form> avx = avxForms();
  allForms.insert(allForms.end(), vex.begin(), vex.end());
  allForms.insert(allForms.end(), avx.begin(), avx.end());
  if (verbose)
    outs() << vex.size() << " VEX forms derived from legacy forms\n";
  for (const Form &form : allForms) {
    if (!filter.empty() && filter != ZydisMnemonicGetString(form.mnemonic))
      continue;
    for (unsigned v = 0; v < variants; ++v) {
      auto enc = encodeForm(form, rng);
      if (!enc) {
        outs() << "SKIP " << ZydisMnemonicGetString(form.mnemonic) << " "
               << form.operands << " w" << form.width << ": not encodable\n";
        break;
      }
      ++tested;
      harness.useHost = reference == "host" || enc->vex || form.hostOnly;
      std::vector<uint8_t> page(kPage, 0);
      std::copy(enc->bytes.begin(), enc->bytes.end(), page.begin());
      BinaryImage img = BinaryImage::fromBytes(kCodeAddr, page);
      harness.setCode(enc->bytes);
      auto j = liftAndJit(ctx, img, kCodeAddr, "form");
      if (!j) {
        outs() << "FAIL " << enc->text << ": "
               << toString(j.takeError()) << "\n";
        ++failedForms;
        continue;
      }
      const Encoded &e = *enc;
      auto customize = [&](State &s, uint64_t ptr,
                           MutableArrayRef<uint8_t> mem) {
        uint8_t *memOp = nullptr;
        if (e.baseReg >= 0) {
          s.gpr[e.baseReg] = ptr;
          memOp = &mem[ptr + e.disp - harness.scratchBase()];
        }
        // leave: rsp = rbp; pop rbp. With rbp = rsp - 8 it returns normally.
        if (form.init == Form::FramePointer)
          s.gpr[unsigned(Reg::RBP)] = s.gpr[unsigned(Reg::RSP)] - 8;
        if (form.init == Form::SmallDividend) {
          // Keep rDX:rAX / divisor in range most of the time.
          s.gpr[unsigned(Reg::RDX)] = 0;
          if (form.width == 8)
            s.gpr[unsigned(Reg::RAX)] &= ~0xff00ull;
        }
        uint64_t mask = form.width >= 64 ? ~0ull : (1ull << form.width) - 1;
        if (form.init == Form::SparseSrc) {
          uint64_t v = 0;
          switch (inputRng() % 4) {
          case 0: v = 0; break;
          case 1: v = 1ull << (inputRng() % form.width); break;
          default: v = inputRng(); break;
          }
          if (e.gpr[1] >= 0)
            s.gpr[e.gpr[1]] = v;
          else if (memOp)
            std::memcpy(memOp, &v, form.width / 8);
        }
        if (form.init == Form::EqualAcc && inputRng() % 2) {
          uint64_t d = 0;
          if (e.gpr[0] >= 0)
            d = s.gpr[e.gpr[0]];
          else if (memOp)
            std::memcpy(&d, memOp, 8);
          uint64_t &rax = s.gpr[unsigned(Reg::RAX)];
          rax = (rax & ~mask) | (d & mask);
        }
        if (form.init == Form::SmallCount && inputRng() % 4) {
          uint64_t c = inputRng() % 80;
          if (e.xmm[form.countIdx] >= 0)
            std::memcpy(s.xmm[e.xmm[form.countIdx]], &c, 8);
          else if (memOp)
            std::memcpy(memOp, &c, 8);
        }
        if (form.init == Form::VarCount32 || form.init == Form::VarCount64) {
          unsigned lw = form.init == Form::VarCount32 ? 4 : 8;
          uint8_t *p = e.xmm[form.countIdx] >= 0 ? nullptr : memOp;
          for (unsigned off = 0; off < 32; off += lw) {
            uint64_t c = inputRng() % 70;
            if (p)
              std::memcpy(p + off, &c, lw);
            else if (off < 16)
              std::memcpy(s.xmm[e.xmm[form.countIdx]] + off, &c, lw);
            else
              std::memcpy(s.ymmh[e.xmm[form.countIdx]] + off - 16, &c, lw);
          }
        }
        if (form.init == Form::BitOffset && e.gpr[1] >= 0) {
          int64_t off = int64_t(inputRng() % 1024) - 512;
          uint64_t m = form.width == 64 ? ~0ull : (1ull << form.width) - 1;
          uint64_t &r = s.gpr[e.gpr[1]];
          r = (r & ~m) | (uint64_t(off) & m);
        }
        if (form.init == Form::SmallCtl && e.gpr[form.countIdx] >= 0) {
          uint64_t &r = s.gpr[e.gpr[form.countIdx]];
          r = (r & ~0xFFFFull) | (inputRng() % 70) | (inputRng() % 70) << 8;
        }
        if (form.init == Form::String) {
          // rsi -> ptr, rdi -> ptr + 512, rcx small; equal runs so that
          // repe cmps/scas iterate.
          uint64_t base = ptr - harness.scratchBase();
          s.gpr[unsigned(Reg::RSI)] = ptr;
          s.gpr[unsigned(Reg::RDI)] = ptr + 512;
          s.gpr[unsigned(Reg::RCX)] = inputRng() % 4 ? inputRng() % 24 : 0;
          unsigned run = inputRng() % 200;
          uint8_t fillByte = uint8_t(s.gpr[unsigned(Reg::RAX)]);
          for (unsigned k = 0; k < run; ++k) {
            mem[base + 512 + k] = inputRng() % 2 ? mem[base + k] : fillByte;
            if (inputRng() % 3 == 0)
              mem[base + k] = mem[base + 512 + k];
          }
        }
        if (form.init == Form::Float32 || form.init == Form::Float64) {
          bool dbl = form.init == Form::Float64;
          auto fill = [&](uint8_t *p, unsigned bytes) {
            for (unsigned off = 0; off < bytes; off += dbl ? 8 : 4) {
              double v = randomFloat();
              if (dbl) {
                std::memcpy(p + off, &v, 8);
              } else {
                float f32 = float(v);
                std::memcpy(p + off, &f32, 4);
              }
            }
          };
          for (auto &x : s.xmm)
            fill(x, 16);
          for (auto &x : s.ymmh)
            fill(x, 16);
          if (memOp)
            fill(memOp, 32);
        }
      };
      bool ok = true;
      for (unsigned t = 0; t < trials && ok; ++t) {
        unsigned fpLane = form.init == Form::Float32   ? 32
                          : form.init == Form::Float64 ? 64
                                                       : 0;
        auto r = harness.trial(kCodeAddr, j->fn, {}, t, customize,
                               kAllFlags & ~enc->undefinedFlags, fpLane,
                               form.low32 ? 0xffffffffull : ~0ull);
        if (r == Harness::Skipped)
          ++skippedTrials;
        ok = r != Harness::Mismatch;
      }
      if (!ok) {
        outs() << "FAIL " << enc->text << ": " << harness.error() << "\n";
        ++failedForms;
      } else if (verbose) {
        outs() << "ok   " << enc->text << "\n";
      }
    }
  }
  outs() << tested << " encodings tested, " << failedForms << " failed, "
         << skippedTrials << " trials skipped (hardware fault)\n";
  return failedForms ? 1 : 0;
}

int main(int argc, char **argv) {
  InitLLVM init(argc, argv);
  kraftwerk::installCopyrightVersion();
  cl::ParseCommandLineOptions(
      argc, argv, kraftwerk::withCopyright("Kraftwerk differential tester\n").c_str());
  InitializeNativeTarget();
  InitializeNativeTargetAsmPrinter();

  mlir::MLIRContext ctx;
  ctx.loadDialect<mach::MachDialect, mlir::arith::ArithDialect, mlir::math::MathDialect,
                  mlir::cf::ControlFlowDialect, mlir::func::FuncDialect,
                  mlir::LLVM::LLVMDialect>();
  mlir::registerBuiltinDialectTranslation(ctx);
  mlir::registerLLVMDialectTranslation(ctx);

  A64Options a64;
  a64.trials = trials;
  a64.seed = seed;
  a64.variants = variants;
  a64.samples = samplesOpt;
  a64.filter = filter;
  a64.abi = abi;
  a64.promoteStack = promoteStack;
  a64.noVectorize = noVectorize;
  a64.verbose = verbose;
  a64.resolve = resolve;
  a64.mba = mbaSimplify;
  if (forms && (archOpt == "aarch64" || archOpt == "arm64"))
    return runA64Forms(ctx, a64);
#ifdef KRAFTWERK_HAVE_ARM
  if (forms && (archOpt == "arm" || archOpt == "thumb" || archOpt == "a32"))
    return runArmForms(ctx, a64, archOpt == "thumb", archOpt == "a32");
#endif
  if (forms)
    return runForms(ctx);
  if (inputFile.empty() || funcs.empty()) {
    errs() << "need BINARY --func=... or --forms\n";
    return 2;
  }
  BinaryImage::setPreferredSlice(slice);
  auto image = BinaryImage::load(inputFile);
  if (!image) {
    errs() << toString(image.takeError()) << "\n";
    return 2;
  }
  for (const std::string &n : image->loadNotes())
    errs() << inputFile << ": note: " << n << "\n";
#ifdef KRAFTWERK_HAVE_ARM
  if (image->arch() == BinaryImage::Arch::ARM)
    return runArmFunctions(ctx, *image,
                           std::vector<std::string>(funcs.begin(), funcs.end()),
                           a64);
#endif
  if (image->arch() == BinaryImage::Arch::AArch64) {
    if (emulateLoaderOpt || bridgeCalls || reference != "unicorn") {
      errs() << "AArch64: --emulate-loader, --bridge-calls (always on) and "
                "--reference are not supported\n";
      return 2;
    }
    return runA64Functions(ctx, *image, std::vector<std::string>(funcs.begin(), funcs.end()), a64);
  }
  std::map<uint64_t, std::string> thunks;
  std::optional<LoaderRun> loaderRun;
  if (emulateLoaderOpt) {
    EmulateOptions eo;
    eo.stopAt = emulateStopAt;
    if (!emulateArgs.empty())
      eo.commandLine += " " + emulateArgs;
    auto run = emulateLoader(*image, eo);
    if (!run) {
      errs() << toString(run.takeError()) << "\n";
      return 2;
    }
    if (!run->handedOver) {
      errs() << "the loader did not hand over: " << run->stopReason << "\n";
      return 2;
    }
    applyLoaderRun(*image, *run);
    thunks = run->thunks;
    loaderRun = std::move(*run);
  }

  Harness harness(*image);
  activeHarness = &harness;
  if (!harness.setup() ||
      (emulateLoaderOpt && !harness.setupWindows(thunks)) ||
      (emulateLoaderOpt && emulateStopAt && !harness.loadSnapshot(*loaderRun))) {
    errs() << harness.error() << "\n";
    return 2;
  }
  if (reference != "unicorn" && reference != "host") {
    errs() << "--reference must be unicorn or host\n";
    return 2;
  }
  if (reference == "host") {
    if (emulateLoaderOpt || bridgeCalls) {
      errs() << "--reference=host runs without the Windows environment and "
                "the call bridge\n";
      return 2;
    }
    harness.useHost = true;
  }

  unsigned failures = 0;
  for (const std::string &spec : funcs) {
    auto [name, kindStr] = StringRef(spec).split(':');
    SmallVector<StringRef> kindRefs;
    if (!kindStr.empty())
      kindStr.split(kindRefs, ',');
    // `nan32` / `nan64` in the list: XMM lanes that are NaN on both sides
    // compare equal (payloads are not modelled).
    unsigned nanLane = 0;
    std::vector<std::string> kinds;
    for (StringRef k : kindRefs) {
      if (k == "nan32" || k == "nan64")
        nanLane = k == "nan32" ? 32 : 64;
      else
        kinds.push_back(k.str());
    }

    std::optional<uint64_t> addr = image->symbolAddress(name);
    uint64_t hexAddr = 0;
    if (!addr && name.starts_with("0x") &&
        !name.drop_front(2).getAsInteger(16, hexAddr))
      addr = hexAddr;
    if (!addr) {
      outs() << "FAIL " << name << ": unknown symbol\n";
      ++failures;
      continue;
    }
    auto j = liftAndJit(ctx, *image, *addr, name);
    if (!j) {
      outs() << "FAIL " << name << ": " << toString(j.takeError()) << "\n";
      ++failures;
      continue;
    }
    auto fn = j->fn;
    bool ok = true;
    unsigned compared = 0, incomplete = 0;
    std::string incompleteWhy;
    for (unsigned t = 0; t < trials && ok; ++t) {
      auto r = harness.trial(*addr, fn, kinds, t, nullptr, 0, nanLane);
      ok = r != Harness::Mismatch;
      compared += r == Harness::Ok;
      if (r == Harness::Incomplete && !incomplete++)
        incompleteWhy = harness.error();
    }
    if (ok) {
      outs() << "PASS " << name << " (" << trials << " trials";
      if (compared != trials)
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
