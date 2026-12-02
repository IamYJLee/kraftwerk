//===- Decoder.cpp - ARMv7 (A32/T32) decoding through LLVM MC -------------===//

#include "kraftwerk/Target/ARM/Decoder.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/MC/MCAsmInfo.h"
#include "llvm/MC/MCContext.h"
#include "llvm/MC/MCDisassembler/MCDisassembler.h"
#include "llvm/MC/MCInstPrinter.h"
#include "llvm/MC/MCInstrAnalysis.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/MCTargetOptions.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TargetParser/Triple.h"

#include <mutex>
#include <vector>

extern "C" void LLVMInitializeARMTargetInfo();
extern "C" void LLVMInitializeARMTargetMC();
extern "C" void LLVMInitializeARMDisassembler();

using namespace llvm;
using namespace kraftwerk::arm;

namespace {
constexpr const char *kFeatures =
    "+v7,+vfp3,+neon,+thumb2,+hwdiv,+hwdiv-arm,+d32,+fp16,+mp,+trustzone";

/// One instruction set's MC objects.
struct ISA {
  Triple triple;
  const Target *target = nullptr;
  std::unique_ptr<MCRegisterInfo> mri;
  std::unique_ptr<MCAsmInfo> mai;
  std::unique_ptr<MCSubtargetInfo> sti;
  std::unique_ptr<MCContext> ctx;
  std::unique_ptr<MCDisassembler> dis;
  std::unique_ptr<MCInstPrinter> printer;
  std::unique_ptr<MCInstrAnalysis> mia;

  explicit ISA(const char *t, const MCInstrInfo &mii) : triple(t) {
    std::string err;
    target = TargetRegistry::lookupTarget(triple, err);
    if (!target)
      report_fatal_error(Twine("ARM target not available: ") + err);
    MCTargetOptions opts;
    mri.reset(target->createMCRegInfo(triple));
    mai.reset(target->createMCAsmInfo(*mri, triple, opts));
    sti.reset(target->createMCSubtargetInfo(triple, "cortex-a15", kFeatures));
    ctx = std::make_unique<MCContext>(triple, *mai, *mri, *sti);
    dis.reset(target->createMCDisassembler(*sti, *ctx));
    printer.reset(target->createMCInstPrinter(triple, 0, *mai, mii, *mri));
    printer->setPrintBranchImmAsAddress(true);
    mia.reset(target->createMCInstrAnalysis(&mii));
  }
  void resetIT() { dis.reset(target->createMCDisassembler(*sti, *ctx)); }
};

RegRef classify(StringRef name) {
  RegRef r;
  unsigned n = 0;
  auto num = [&](StringRef s) { return !s.empty() && !s.getAsInteger(10, n); };
  if (name == "SP") return {RegRef::GPR, 13};
  if (name == "LR") return {RegRef::GPR, 14};
  if (name == "PC") return {RegRef::PC, 15};
  if (name == "CPSR" || name == "APSR" || name == "APSR_NZCV" || name == "ITSTATE")
    return {RegRef::CPSR, 0};
  if (name == "FPSCR" || name == "FPSCR_NZCV" || name == "FPSCR_RM")
    return {RegRef::FPSCR, 0};
  if (name.starts_with("R") && num(name.drop_front()) && n <= 12)
    return {RegRef::GPR, n};
  if (name.starts_with("D") && num(name.drop_front()) && n <= 31)
    return {RegRef::D, n};
  if (name.starts_with("S") && num(name.drop_front()) && n <= 31)
    return {RegRef::S, n};
  if (name.starts_with("Q") && num(name.drop_front()) && n <= 15)
    return {RegRef::Q, n};
  return r;
}
} // namespace

struct Decoder::Impl {
  std::unique_ptr<MCInstrInfo> mii;
  std::unique_ptr<ISA> arm, thumb;
  std::vector<RegRef> regs;
  StringMap<unsigned> opcodes;
  uint64_t thumbNext = ~0ull; // where the next sequential T32 decode is
};

Decoder::Decoder() : impl(std::make_unique<Impl>()) {
  static std::once_flag once;
  std::call_once(once, [] {
    LLVMInitializeARMTargetInfo();
    LLVMInitializeARMTargetMC();
    LLVMInitializeARMDisassembler();
  });
  Impl &m = *impl;
  std::string err;
  const Target *t = TargetRegistry::lookupTarget(Triple("armv7a-linux-gnueabi"), err);
  if (!t)
    report_fatal_error(Twine("ARM target not available: ") + err);
  m.mii.reset(t->createMCInstrInfo());
  m.arm = std::make_unique<ISA>("armv7a-linux-gnueabi", *m.mii);
  m.thumb = std::make_unique<ISA>("thumbv7a-linux-gnueabi", *m.mii);
  m.regs.resize(m.arm->mri->getNumRegs());
  m.regs[0] = {RegRef::None, 0};
  for (unsigned r = 1; r < m.arm->mri->getNumRegs(); ++r)
    m.regs[r] = classify(m.arm->mri->getName(r));
  for (unsigned o = 0; o < m.mii->getNumOpcodes(); ++o)
    m.opcodes[m.mii->getName(o)] = o;
}

Decoder::~Decoder() = default;

Decoder &Decoder::get() {
  thread_local Decoder d;
  return d;
}

bool Decoder::decode(ArrayRef<uint8_t> bytes, uint64_t addr, bool thumb,
                     MCInst &inst, unsigned &size) {
  ISA &isa = thumb ? *impl->thumb : *impl->arm;
  if (thumb && addr != impl->thumbNext)
    isa.resetIT();
  if (bytes.size() < 2 || (!thumb && bytes.size() < 4) || (addr & (thumb ? 1 : 3)))
    return false;
  uint64_t sz = 0;
  inst.clear();
  auto st = isa.dis->getInstruction(inst, sz, bytes.take_front(4), addr, nulls());
  if (st != MCDisassembler::Success || !sz)
    return false;
  size = unsigned(sz);
  if (thumb)
    impl->thumbNext = addr + sz;
  return true;
}

std::string Decoder::print(const MCInst &inst, uint64_t addr, bool thumb) {
  ISA &isa = thumb ? *impl->thumb : *impl->arm;
  std::string s;
  raw_string_ostream os(s);
  isa.printer->printInst(&inst, addr, "", *isa.sti, os);
  StringRef t = StringRef(s).trim();
  std::string out;
  bool space = false;
  for (char c : t) {
    if (c == '\t') {
      space = true;
      continue;
    }
    if (space && !out.empty())
      out += ' ';
    space = false;
    out += c;
  }
  return out;
}

StringRef Decoder::opcodeName(unsigned opcode) const {
  return impl->mii->getName(opcode);
}

std::optional<unsigned> Decoder::opcodeNamed(StringRef name) const {
  auto it = impl->opcodes.find(name);
  if (it == impl->opcodes.end())
    return std::nullopt;
  return it->second;
}

unsigned Decoder::numOpcodes() const { return impl->mii->getNumOpcodes(); }

const MCInstrDesc &Decoder::desc(unsigned opcode) const {
  return impl->mii->get(opcode);
}

std::optional<uint64_t> Decoder::branchTarget(const MCInst &inst, uint64_t addr,
                                              bool thumb, unsigned size) const {
  ISA &isa = thumb ? *impl->thumb : *impl->arm;
  uint64_t t;
  if (isa.mia->evaluateBranch(inst, addr, size, t))
    return t & ~1ull;
  return std::nullopt;
}

RegRef Decoder::reg(unsigned mcReg) const {
  if (mcReg >= impl->regs.size())
    return {};
  return impl->regs[mcReg];
}

StringRef Decoder::regName(unsigned mcReg) const {
  return impl->arm->mri->getName(mcReg);
}
