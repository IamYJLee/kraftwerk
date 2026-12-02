//===- Disassembler.cpp - Instruction listing -----------------------------===//

#include "kraftwerk/Service/Disassembler.h"

#include "kraftwerk/Target/AArch64/Decoder.h"

#include "llvm/MC/MCInstrDesc.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <deque>

using namespace kraftwerk;
using namespace kraftwerk::service;

Disassembler::Disassembler() {
  ZydisDecoderInit(&dec, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
  ZydisDecoderInit(&dec32, ZYDIS_MACHINE_MODE_LEGACY_32, ZYDIS_STACK_WIDTH_32);
  ZydisFormatterInit(&fmt, ZYDIS_FORMATTER_STYLE_INTEL);
  ZydisFormatterSetProperty(&fmt, ZYDIS_FORMATTER_PROP_FORCE_SIZE, ZYAN_TRUE);
  ZydisFormatterSetProperty(&fmt, ZYDIS_FORMATTER_PROP_HEX_UPPERCASE,
                            ZYAN_FALSE);
  ZydisFormatterSetProperty(&fmt, ZYDIS_FORMATTER_PROP_ADDR_PADDING_ABSOLUTE,
                            ZYDIS_PADDING_DISABLED);
  ZydisFormatterSetProperty(&fmt, ZYDIS_FORMATTER_PROP_ADDR_PADDING_RELATIVE,
                            ZYDIS_PADDING_DISABLED);
}

/// AArch64 through LLVM MC: fixed 4-byte instructions, kinds from the MC
/// instruction descriptions.
static Insn decodeA64(const BinaryImage &image, uint64_t addr) {
  Insn out;
  out.addr = addr;
  llvm::ArrayRef<uint8_t> bytes = image.bytesAt(addr);
  a64::Decoder &dec = a64::Decoder::get();
  llvm::MCInst inst;
  if (bytes.size() < 4 || (addr & 3) || !dec.decode(bytes, addr, inst)) {
    out.kind = Insn::Kind::Invalid;
    out.length = bytes.size() >= 4 && !(addr & 3) ? 4 : 1;
    if (bytes.empty()) {
      out.text = "?? (unmapped)";
      out.mnemonic = "db";
      return out;
    }
    out.bytes.assign(bytes.begin(), bytes.begin() + out.length);
    if (out.length == 4) {
      uint32_t w = uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8 |
                   uint32_t(bytes[2]) << 16 | uint32_t(bytes[3]) << 24;
      out.mnemonic = ".inst";
      out.text = llvm::formatv(".inst 0x{0:x-8}", w).str();
    } else {
      out.mnemonic = "db";
      out.text = llvm::formatv("db 0x{0:x-2}", bytes[0]).str();
    }
    return out;
  }
  out.length = 4;
  out.bytes.assign(bytes.begin(), bytes.begin() + 4);
  out.text = dec.print(inst, addr);
  out.mnemonic = llvm::StringRef(out.text).split(' ').first.str();
  const llvm::MCInstrDesc &d = dec.desc(inst.getOpcode());
  llvm::StringRef name = dec.opcodeName(inst.getOpcode());
  out.target = d.isIndirectBranch() ? std::nullopt
                                    : dec.branchTarget(inst, addr);
  out.memRef = dec.pcRelativeRef(inst, addr);
  if (d.isReturn())
    out.kind = Insn::Kind::Ret;
  else if (d.isCall())
    out.kind = out.target ? Insn::Kind::Call : Insn::Kind::IndirectCall;
  else if (d.isBranch())
    out.kind = d.isConditionalBranch() ? Insn::Kind::CondJump
               : out.target            ? Insn::Kind::Jump
                                       : Insn::Kind::IndirectJump;
  else if (name == "BRK" || name == "UDF" || name == "HLT")
    out.kind = Insn::Kind::Trap;
  return out;
}

Insn Disassembler::decode(const BinaryImage &image, uint64_t addr) const {
  if (image.arch() == BinaryImage::Arch::AArch64)
    return decodeA64(image, addr);
  Insn out;
  out.addr = addr;
  llvm::ArrayRef<uint8_t> bytes = image.bytesAt(addr);
  ZydisDecodedInstruction insn;
  ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
  const ZydisDecoder *d =
      image.arch() == BinaryImage::Arch::X86_32 ? &dec32 : &dec;
  if (bytes.empty() ||
      ZYAN_FAILED(ZydisDecoderDecodeFull(d, bytes.data(), bytes.size(),
                                         &insn, ops))) {
    out.kind = Insn::Kind::Invalid;
    out.length = 1;
    out.mnemonic = "db";
    if (!bytes.empty()) {
      out.bytes = {bytes[0]};
      out.text = llvm::formatv("db 0x{0:x-2}", bytes[0]).str();
    } else {
      out.text = "?? (unmapped)";
    }
    return out;
  }
  out.length = insn.length;
  out.bytes.assign(bytes.begin(), bytes.begin() + insn.length);
  out.mnemonic = ZydisMnemonicGetString(insn.mnemonic);
  char buf[256];
  if (ZYAN_SUCCESS(ZydisFormatterFormatInstruction(
          &fmt, &insn, ops, insn.operand_count_visible, buf, sizeof(buf),
          addr, nullptr)))
    out.text = buf;
  else
    out.text = out.mnemonic;

  bool direct = false;
  for (unsigned i = 0; i < insn.operand_count_visible; ++i) {
    const ZydisDecodedOperand &op = ops[i];
    if (op.type == ZYDIS_OPERAND_TYPE_IMMEDIATE && op.imm.is_relative) {
      ZyanU64 t;
      if (ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&insn, &op, addr, &t))) {
        out.target = t;
        direct = true;
      }
    } else if (op.type == ZYDIS_OPERAND_TYPE_MEMORY &&
               op.mem.base == ZYDIS_REGISTER_RIP) {
      ZyanU64 t;
      if (ZYAN_SUCCESS(ZydisCalcAbsoluteAddress(&insn, &op, addr, &t)))
        out.memRef = t;
    }
  }
  switch (insn.meta.category) {
  case ZYDIS_CATEGORY_UNCOND_BR:
    out.kind = direct ? Insn::Kind::Jump : Insn::Kind::IndirectJump;
    break;
  case ZYDIS_CATEGORY_COND_BR:
    out.kind = Insn::Kind::CondJump;
    break;
  case ZYDIS_CATEGORY_CALL:
    out.kind = direct ? Insn::Kind::Call : Insn::Kind::IndirectCall;
    break;
  case ZYDIS_CATEGORY_RET:
    out.kind = Insn::Kind::Ret;
    break;
  default:
    if (insn.mnemonic == ZYDIS_MNEMONIC_INT3 ||
        insn.mnemonic == ZYDIS_MNEMONIC_UD2 ||
        insn.mnemonic == ZYDIS_MNEMONIC_HLT)
      out.kind = Insn::Kind::Trap; // ends the path
    break;
  }
  return out;
}

std::vector<Insn> Disassembler::linear(const BinaryImage &image, uint64_t addr,
                                       unsigned count) const {
  std::vector<Insn> out;
  for (unsigned i = 0; i < count; ++i) {
    if (image.bytesAt(addr).empty())
      break;
    Insn in = decode(image, addr);
    addr += in.length;
    out.push_back(std::move(in));
  }
  return out;
}

FunctionExtent Disassembler::walk(const BinaryImage &image, uint64_t entry,
                                  unsigned maxInstructions) const {
  FunctionExtent ext;
  ext.entry = entry;
  ext.end = entry;
  std::deque<uint64_t> work{entry};
  while (!work.empty()) {
    uint64_t a = work.front();
    work.pop_front();
    while (!ext.instructions.count(a)) {
      if (!image.isExecutable(a))
        break;
      if (ext.instructions.size() >= maxInstructions) {
        ext.truncated = true;
        return ext;
      }
      Insn in = decode(image, a);
      ext.instructions.insert(a);
      ext.end = std::max(ext.end, a + in.length);
      if (in.kind == Insn::Kind::Call && in.target)
        ext.calls.insert(*in.target);
      if ((in.kind == Insn::Kind::Jump || in.kind == Insn::Kind::CondJump) &&
          in.target) {
        if (*in.target != entry &&
            std::binary_search(image.functions().begin(),
                               image.functions().end(), *in.target))
          ext.tailCalls.insert(*in.target);
        else
          work.push_back(*in.target);
      }
      if (in.endsFlow())
        break;
      a += in.length;
    }
  }
  return ext;
}
