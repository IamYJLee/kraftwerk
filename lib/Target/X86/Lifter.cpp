//===- Lifter.cpp - x86-64 front end ---------------------------------------===//
//
// Zydis decoding and the generated semantics behind the arch-neutral lifter
// driver (Target/Common/Lifter.cpp). x86 specifics: rep string loops (a
// block of their own), `int 0x29` as a trap, EVEX forms the state can hold.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Target/X86/Lifter.h"
#include "kraftwerk/Target/X86/MachineState.h"
#include "kraftwerk/Target/X86/SemBuilder.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"

#include <map>
#include <mutex>

using namespace mlir;
using namespace kraftwerk;
using namespace kraftwerk::x86;

namespace {
struct Insn {
  uint64_t addr = 0;
  ZydisDecodedInstruction insn;
  ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
  std::string text;

  uint64_t next() const { return addr + insn.length; }
  bool isTerminator() const {
    switch (insn.meta.category) {
    case ZYDIS_CATEGORY_COND_BR:
    case ZYDIS_CATEGORY_UNCOND_BR:
    case ZYDIS_CATEGORY_RET:
      return true;
    default:
      return insn.mnemonic == ZYDIS_MNEMONIC_UD2 ||
             insn.mnemonic == ZYDIS_MNEMONIC_HLT ||
             insn.mnemonic == ZYDIS_MNEMONIC_INT3 || isFastFail();
    }
  }
  /// `int 0x29` (Windows __fastfail): terminates the process. Other `int`
  /// vectors are system calls and have no semantics.
  bool isFastFail() const {
    return insn.mnemonic == ZYDIS_MNEMONIC_INT && ops[0].imm.value.u == 0x29;
  }
  /// rep/repe/repne string instruction: lifted as a loop over rcx.
  bool isRepString() const {
    return insn.meta.category == ZYDIS_CATEGORY_STRINGOP &&
           (insn.attributes & (ZYDIS_ATTRIB_HAS_REP | ZYDIS_ATTRIB_HAS_REPE |
                               ZYDIS_ATTRIB_HAS_REPNE));
  }
  /// Direct call target, if any.
  std::optional<uint64_t> callTarget() const {
    if (insn.meta.category != ZYDIS_CATEGORY_CALL)
      return std::nullopt;
    const ZydisDecodedOperand &o = ops[0];
    if (o.type != ZYDIS_OPERAND_TYPE_IMMEDIATE || !o.imm.is_relative)
      return std::nullopt;
    return next() + o.imm.value.u;
  }
  /// Direct branch target, if any.
  std::optional<uint64_t> directTarget() const {
    if (insn.meta.category != ZYDIS_CATEGORY_COND_BR &&
        insn.meta.category != ZYDIS_CATEGORY_UNCOND_BR)
      return std::nullopt;
    const ZydisDecodedOperand &o = ops[0];
    if (o.type != ZYDIS_OPERAND_TYPE_IMMEDIATE || !o.imm.is_relative)
      return std::nullopt;
    return next() + o.imm.value.u;
  }
};

/// EVEX (AVX-512) instructions are lifted only in the form the machine
/// state can hold: no opmask (k1-k7), no embedded broadcast or rounding,
/// and only xmm0-15/ymm0-15 operands (no zmm, no xmm16-31).
bool unsupportedEvex(const Insn &in) {
  if (in.insn.encoding != ZYDIS_INSTRUCTION_ENCODING_EVEX)
    return false;
  if (in.insn.avx.mask.reg != ZYDIS_REGISTER_NONE &&
      in.insn.avx.mask.reg != ZYDIS_REGISTER_K0)
    return true;
  if (in.insn.avx.broadcast.mode != ZYDIS_BROADCAST_MODE_INVALID ||
      in.insn.avx.rounding.mode != ZYDIS_ROUNDING_MODE_INVALID)
    return true;
  for (unsigned i = 0; i < in.insn.operand_count; ++i) {
    if (in.ops[i].type != ZYDIS_OPERAND_TYPE_REGISTER)
      continue;
    ZydisRegister r = in.ops[i].reg.value;
    if ((r >= ZYDIS_REGISTER_XMM16 && r <= ZYDIS_REGISTER_XMM31) ||
        (r >= ZYDIS_REGISTER_YMM16 && r <= ZYDIS_REGISTER_YMM31) ||
        (r >= ZYDIS_REGISTER_ZMM0 && r <= ZYDIS_REGISTER_ZMM31) ||
        (r >= ZYDIS_REGISTER_K1 && r <= ZYDIS_REGISTER_K7))
      return true;
  }
  return false;
}

std::mutex importPopsMu;
std::function<unsigned(llvm::StringRef)> &importPopsHook() {
  static std::function<unsigned(llvm::StringRef)> h;
  return h;
}

class X86FrontEnd : public common::FrontEnd {
public:
  explicit X86FrontEnd(bool mode32 = false) : mode32(mode32) {
    ZydisDecoderInit(&decoder,
                     mode32 ? ZYDIS_MACHINE_MODE_LEGACY_32
                            : ZYDIS_MACHINE_MODE_LONG_64,
                     mode32 ? ZYDIS_STACK_WIDTH_32 : ZYDIS_STACK_WIDTH_64);
    ZydisFormatterInit(&formatter, ZYDIS_FORMATTER_STYLE_INTEL);
  }
  X86FrontEnd(const BinaryImage &image)
      : X86FrontEnd(image.arch() == BinaryImage::Arch::X86_32) {
    img = &image;
  }

  const common::ArchInfo &arch() const override {
    return common::archInfo(mode32 ? common::Arch::X86_32
                                   : common::Arch::X86_64);
  }
  Decoded decode(uint64_t addr, common::InsnInfo &info, bool keep) override;
  Status lift(common::LiftContext &ctx, const common::InsnInfo &info,
              SmallVectorImpl<Value> &state, Terminator &term,
              std::string &err) override;
  void emitStateWrapper(ModuleOp module, func::FuncOp fn) override;

private:
  Status emitRepString(common::LiftContext &ctx, const Insn &in,
                       MachineState &state, SemBuilder &sb, std::string &err);

  /// The N of the callee's `ret N` (0 for a plain ret or if not found):
  /// its code is walked along direct branches.
  unsigned calleePops(uint64_t entry) {
    if (auto it = popsCache.find(entry); it != popsCache.end())
      return it->second;
    unsigned pops = 0;
    std::vector<uint64_t> work{entry};
    std::set<uint64_t> seen;
    while (!work.empty() && seen.size() < 4000) {
      uint64_t a = work.back();
      work.pop_back();
      if (!seen.insert(a).second || !img->isExecutable(a))
        continue;
      ArrayRef<uint8_t> bytes = img->bytesAt(a);
      ZydisDecodedInstruction d;
      ZydisDecodedOperand o[ZYDIS_MAX_OPERAND_COUNT];
      if (ZYAN_FAILED(ZydisDecoderDecodeFull(&decoder, bytes.data(),
                                             bytes.size(), &d, o)))
        continue;
      uint64_t next = a + d.length;
      if (d.mnemonic == ZYDIS_MNEMONIC_RET) {
        if (d.operand_count_visible > 0 &&
            o[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
          pops = unsigned(o[0].imm.value.u);
          break;
        }
        continue;
      }
      if (d.meta.category == ZYDIS_CATEGORY_UNCOND_BR ||
          d.meta.category == ZYDIS_CATEGORY_COND_BR) {
        if (o[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE && o[0].imm.is_relative)
          work.push_back(uint32_t(next + o[0].imm.value.u));
        if (d.meta.category == ZYDIS_CATEGORY_COND_BR)
          work.push_back(next);
        continue;
      }
      work.push_back(next);
    }
    popsCache[entry] = pops;
    return pops;
  }
  std::map<uint64_t, unsigned> popsCache;

  /// True if `std` at `addr` is provably dead: straight-line control flow
  /// (following unconditional direct jumps) reaches `cld` or `popf*` before
  /// any string instruction, `pushf*`, branch, call, ret or trap.
  bool isDeadStd(uint64_t nextAddr) {
    uint64_t a = nextAddr;
    std::set<uint64_t> seen;
    for (unsigned step = 0; step < 32; ++step) {
      if (!seen.insert(a).second || !img->isExecutable(a))
        return false;
      ArrayRef<uint8_t> bytes = img->bytesAt(a);
      ZydisDecodedInstruction d;
      ZydisDecodedOperand o[ZYDIS_MAX_OPERAND_COUNT];
      if (ZYAN_FAILED(ZydisDecoderDecodeFull(&decoder, bytes.data(),
                                             bytes.size(), &d, o)))
        return false;
      if (d.mnemonic == ZYDIS_MNEMONIC_CLD ||
          d.mnemonic == ZYDIS_MNEMONIC_POPFQ ||
          d.mnemonic == ZYDIS_MNEMONIC_POPFD ||
          d.mnemonic == ZYDIS_MNEMONIC_POPF)
        return true;
      if (d.meta.category == ZYDIS_CATEGORY_STRINGOP ||
          d.mnemonic == ZYDIS_MNEMONIC_PUSHFQ ||
          d.mnemonic == ZYDIS_MNEMONIC_PUSHFD ||
          d.mnemonic == ZYDIS_MNEMONIC_PUSHF ||
          d.meta.category == ZYDIS_CATEGORY_CALL ||
          d.meta.category == ZYDIS_CATEGORY_RET ||
          d.meta.category == ZYDIS_CATEGORY_COND_BR ||
          d.meta.category == ZYDIS_CATEGORY_SYSCALL ||
          d.meta.category == ZYDIS_CATEGORY_INTERRUPT)
        return false;
      uint64_t next = a + d.length;
      if (d.meta.category == ZYDIS_CATEGORY_UNCOND_BR) {
        if (o[0].type != ZYDIS_OPERAND_TYPE_IMMEDIATE || !o[0].imm.is_relative)
          return false;
        a = mode32 ? uint32_t(next + o[0].imm.value.u) : next + o[0].imm.value.u;
        continue;
      }
      a = next;
    }
    return false;
  }

  const BinaryImage *img = nullptr;
  bool mode32 = false;
  ZydisDecoder decoder;
  ZydisFormatter formatter;
  std::map<uint64_t, Insn> insns;
};

common::FrontEnd::Decoded X86FrontEnd::decode(uint64_t addr,
                                              common::InsnInfo &info,
                                              bool keep) {
  ArrayRef<uint8_t> bytes = img->bytesAt(addr);
  Insn in;
  in.addr = addr;
  if (ZYAN_FAILED(ZydisDecoderDecodeFull(&decoder, bytes.data(), bytes.size(),
                                         &in.insn, in.ops)))
    return Decoded::Undecodable;
  using Flow = common::InsnInfo::Flow;
  info.length = in.insn.length;
  switch (in.insn.meta.category) {
  case ZYDIS_CATEGORY_COND_BR:
    info.flow = Flow::CondJump;
    break;
  case ZYDIS_CATEGORY_UNCOND_BR:
    info.flow = Flow::Jump;
    break;
  case ZYDIS_CATEGORY_RET:
    info.flow = Flow::Return;
    break;
  default:
    info.flow = in.isTerminator() ? Flow::Trap : Flow::Normal;
  }
  if (auto t = in.directTarget())
    info.target = t;
  info.isCall = in.insn.meta.category == ZYDIS_CATEGORY_CALL;
  if (auto c = in.callTarget())
    info.target = c;
  info.ownBlock = in.isRepString();
  if (!keep)
    return Decoded::Ok;
  info.mnemonic = ZydisMnemonicGetString(in.insn.mnemonic);
  char buf[256];
  ZydisFormatterFormatInstruction(&formatter, &in.insn, in.ops,
                                  in.insn.operand_count_visible, buf,
                                  sizeof(buf), addr, nullptr);
  in.text = buf;
  info.text = in.text;
  // EVEX without masking: drop the k0 operand, so the operands line up
  // with the VEX form the semantics are written for.
  if (in.insn.encoding == ZYDIS_INSTRUCTION_ENCODING_EVEX)
    for (unsigned i = 0; i < in.insn.operand_count; ++i)
      if (in.ops[i].type == ZYDIS_OPERAND_TYPE_REGISTER &&
          in.ops[i].reg.value == ZYDIS_REGISTER_K0) {
        for (unsigned j = i; j + 1 < in.insn.operand_count; ++j)
          in.ops[j] = in.ops[j + 1];
        --in.insn.operand_count;
        if (i < in.insn.operand_count_visible)
          --in.insn.operand_count_visible;
        break;
      }
  insns.insert_or_assign(addr, std::move(in));
  return Decoded::Ok;
}

common::FrontEnd::Status X86FrontEnd::lift(common::LiftContext &ctx,
                                           const common::InsnInfo &info,
                                           SmallVectorImpl<Value> &flat,
                                           Terminator &term,
                                           std::string &err) {
  const Insn &in = insns.at(info.addr);
  uint64_t addr = info.addr;
  OpBuilder &b = ctx.builder();
  Location loc = ctx.locFor(addr);
  if (in.insn.meta.category == ZYDIS_CATEGORY_STRINGOP) {
    if (in.insn.address_width != 64) {
      err = "string instruction with 32-bit addresses: '" + in.text + "'";
      return Status::Error;
    }
    for (unsigned i = 0; i < in.insn.operand_count; ++i)
      if (in.ops[i].type == ZYDIS_OPERAND_TYPE_MEMORY &&
          (in.ops[i].mem.segment == ZYDIS_REGISTER_FS ||
           in.ops[i].mem.segment == ZYDIS_REGISTER_GS)) {
        err = "string instruction with a segment override: '" + in.text + "'";
        return Status::Error;
      }
  }
  MachineState state = MachineState::fromRange(flat);
  SemBuilder sb(b, state);
  sb.mode32 = mode32;
  if (in.isRepString())
    return emitRepString(ctx, in, state, sb, err);
  sb.begin(addr, in.insn, in.ops, loc);
  bool sysInt = in.insn.mnemonic == ZYDIS_MNEMONIC_INT && !in.isFastFail();
  // i386 PIC: `call __x86.get_pc_thunk.REG` (mov REG, [esp]; ret) is
  // REG = the return address; the pushed slot below esp is dead after it.
  if (mode32 && in.insn.mnemonic == ZYDIS_MNEMONIC_CALL &&
      in.ops[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE &&
      in.ops[0].imm.is_relative) {
    uint64_t t = uint32_t(in.next() + in.ops[0].imm.value.u);
    // `call $+5; pop REG`: a push of the return address, not a call.
    if (t == in.next()) {
      sb.push(sb.nextPc());
      if (failed(sb.finish())) {
        err = sb.error();
        return Status::Failed;
      }
      term = sb.terminator();
      auto out = state.flatten();
      flat.assign(out.begin(), out.end());
      return Status::Ok;
    }
    ArrayRef<uint8_t> tb = img->bytesAt(t);
    if (tb.size() >= 4 && tb[0] == 0x8B && (tb[1] & 0xC7) == 0x04 &&
        tb[2] == 0x24 && tb[3] == 0xC3) {
      static const Reg kRegs[8] = {Reg::RAX, Reg::RCX, Reg::RDX, Reg::RBX,
                                   Reg::RSP, Reg::RBP, Reg::RSI, Reg::RDI};
      Reg r = kRegs[(tb[1] >> 3) & 7];
      if (r != Reg::RSP) {
        sb.setGpr(r, sb.cst(int64_t(uint32_t(in.next())), 64));
        if (failed(sb.finish())) {
          err = sb.error();
          return Status::Failed;
        }
        term = sb.terminator();
        auto out = state.flatten();
        flat.assign(out.begin(), out.end());
        return Status::Ok;
      }
    }
  }
  if (in.insn.mnemonic == ZYDIS_MNEMONIC_STD && isDeadStd(in.next())) {
    if (failed(sb.finish())) {
      err = sb.error();
      return Status::Failed;
    }
    term = sb.terminator();
    auto out = state.flatten();
    flat.assign(out.begin(), out.end());
    return Status::Ok;
  }
  if (mode32 && SemBuilder::isX87(in.insn.mnemonic)) {
    if (!sb.x87())
      return Status::NoSemantics;
  } else if (sysInt || unsupportedEvex(in) ||
             !liftInstruction(sb, in.insn.mnemonic)) {
    return Status::NoSemantics;
  }
  // i386 callees that pop their arguments (stdcall, fastcall: `ret N`),
  // imports through their prototypes.
  if (mode32) {
    if (auto t = sb.callTarget())
      sb.callPops = calleePops(*t);
    else if (auto slot = sb.callSlot())
      if (auto name = img->importAt(*slot))
        sb.callPops = x86::importPops(*name);
  }
  if (failed(sb.finish())) {
    err = sb.error();
    return Status::Failed;
  }
  term = sb.terminator();
  auto out = state.flatten();
  flat.assign(out.begin(), out.end());
  return Status::Ok;
}

/// rep string loop. `block` (the instruction's own block) is the header:
///   header: rcx == 0 ? next : body
///   body:   one iteration; rcx -= 1; then
///           rep:   -> header
///           repe:  rcx == 0 || !ZF ? next : header
///           repne: rcx == 0 ||  ZF ? next : header
common::FrontEnd::Status
X86FrontEnd::emitRepString(common::LiftContext &ctx, const Insn &in,
                           MachineState &state, SemBuilder &sb,
                           std::string &err) {
  OpBuilder &b = ctx.builder();
  Location loc = ctx.locFor(in.addr);
  Block *header = b.getInsertionBlock();
  Block *next = ctx.blockFor(in.next());
  if (!next) {
    err = "rep instruction without a following block";
    return Status::Error;
  }
  auto i64 = b.getI64Type();
  auto rcxIdx = unsigned(Reg::RCX);
  Value zero = arith::ConstantOp::create(b, loc, i64, b.getI64IntegerAttr(0));
  Value done = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                     state.gpr[rcxIdx], zero);
  Block *body = new Block();
  auto types = MachineState::types(b.getContext());
  body->addArguments(types, SmallVector<Location>(types.size(), loc));
  header->getParent()->getBlocks().insertAfter(Region::iterator(header),
                                               body);
  auto args = state.flatten();
  cf::CondBranchOp::create(b, loc, done, next, args, body, args);

  b.setInsertionPointToEnd(body);
  state = MachineState::fromRange(body->getArguments());
  sb.begin(in.addr, in.insn, in.ops, loc);
  if (!liftInstruction(sb, in.insn.mnemonic)) {
    err = "no semantics for '" + in.text + "'";
    return Status::Error;
  }
  if (failed(sb.finish())) {
    err = "cannot lift '" + in.text + "': " + sb.error();
    return Status::Error;
  }
  Value one = arith::ConstantOp::create(b, loc, i64, b.getI64IntegerAttr(1));
  Value rcx = arith::SubIOp::create(b, loc, state.gpr[rcxIdx], one);
  state.gpr[rcxIdx] = rcx;
  args = state.flatten();
  bool repe = in.insn.attributes & ZYDIS_ATTRIB_HAS_REPE;
  bool repne = in.insn.attributes & ZYDIS_ATTRIB_HAS_REPNE;
  if (!repe && !repne) {
    cf::BranchOp::create(b, loc, header, args);
    return Status::Done;
  }
  Value exit = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, rcx,
                                     zero);
  Value zf = state.flags[unsigned(mach::FlagKind::zf)];
  Value t = arith::ConstantOp::create(b, loc, b.getI1Type(),
                                      b.getBoolAttr(true));
  Value stop = repe ? Value(arith::XOrIOp::create(b, loc, zf, t)) : zf;
  exit = arith::OrIOp::create(b, loc, exit, stop);
  cf::CondBranchOp::create(b, loc, exit, next, args, header, args);
  return Status::Done;
}

/// Emits `@name.state(%p: !llvm.ptr)`: load state, call, store state.
void X86FrontEnd::emitStateWrapper(ModuleOp module, func::FuncOp fn) {
  MLIRContext *ctx = module.getContext();
  OpBuilder b(ctx);
  b.setInsertionPointAfter(fn);
  Location loc = fn.getLoc();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto wrapper = func::FuncOp::create(
      b, loc, (fn.getName() + ".state").str(), b.getFunctionType({ptrTy}, {}));
  Block *blk = wrapper.addEntryBlock();
  b.setInsertionPointToStart(blk);
  Value base = blk->getArgument(0);
  auto at = [&](unsigned off) -> Value {
    return LLVM::GEPOp::create(b, loc, ptrTy, b.getI8Type(), base,
                               ArrayRef<LLVM::GEPArg>{int32_t(off)});
  };
  SmallVector<Value> args;
  for (unsigned i = 0; i < kNumGPRs; ++i)
    args.push_back(
        LLVM::LoadOp::create(b, loc, b.getI64Type(), at(StateLayout::gpr(i))));
  for (unsigned i = 0; i < kNumFlags; ++i) {
    Value byte =
        LLVM::LoadOp::create(b, loc, b.getI8Type(), at(StateLayout::flag(i)));
    args.push_back(arith::TruncIOp::create(b, loc, b.getI1Type(), byte));
  }
  for (unsigned i = 0; i < kNumXMMs; ++i)
    args.push_back(LLVM::LoadOp::create(b, loc, b.getIntegerType(128),
                                        at(StateLayout::xmm(i)), 1));
  for (unsigned i = 0; i < kNumSegs; ++i)
    args.push_back(
        LLVM::LoadOp::create(b, loc, b.getI64Type(), at(StateLayout::seg(i))));
  for (unsigned i = 0; i < kNumYMMHs; ++i)
    args.push_back(LLVM::LoadOp::create(b, loc, b.getIntegerType(128),
                                        at(StateLayout::ymmh(i)), 1));
  args.push_back(mach::UndefOp::create(b, loc, mach::MemType::get(ctx)));
  auto call = func::CallOp::create(b, loc, fn, args);
  unsigned r = 0;
  for (unsigned i = 0; i < kNumGPRs; ++i)
    LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::gpr(i)));
  for (unsigned i = 0; i < kNumFlags; ++i) {
    Value byte = arith::ExtUIOp::create(b, loc, b.getI8Type(),
                                        call.getResult(r++));
    LLVM::StoreOp::create(b, loc, byte, at(StateLayout::flag(i)));
  }
  for (unsigned i = 0; i < kNumXMMs; ++i)
    LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::xmm(i)),
                          1);
  for (unsigned i = 0; i < kNumSegs; ++i)
    LLVM::StoreOp::create(b, loc, call.getResult(r++), at(StateLayout::seg(i)));
  for (unsigned i = 0; i < kNumYMMHs; ++i)
    LLVM::StoreOp::create(b, loc, call.getResult(r++),
                          at(StateLayout::ymmh(i)), 1);
  func::ReturnOp::create(b, loc);
}

} // namespace

FailureOr<func::FuncOp> kraftwerk::x86::liftFunction(ModuleOp module,
                                                 const BinaryImage &image,
                                                 uint64_t entry,
                                                 StringRef name,
                                                 const LiftOptions &options) {
  X86FrontEnd fe(image);
  return common::liftFunction(fe, module, image, entry, name, options);
}

void kraftwerk::x86::setImportPopsHook(
    std::function<unsigned(llvm::StringRef)> hook) {
  std::lock_guard<std::mutex> g(importPopsMu);
  importPopsHook() = std::move(hook);
}

unsigned kraftwerk::x86::importPops(llvm::StringRef name) {
  std::lock_guard<std::mutex> g(importPopsMu);
  return importPopsHook() ? importPopsHook()(name) : 0;
}
