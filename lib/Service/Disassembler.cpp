//===- Disassembler.cpp - Instruction listing -----------------------------===//

#include "kraftwerk/Service/Disassembler.h"

#include "kraftwerk/Target/AArch64/Decoder.h"
#ifdef KRAFTWERK_HAVE_ARM
#include "kraftwerk/Target/ARM/Decoder.h"
#include "kraftwerk/Target/ARM/Lifter.h"
#include "llvm/MC/MCInst.h"
#endif

#include "llvm/MC/MCInstrDesc.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <array>
#include <cstring>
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

#ifdef KRAFTWERK_HAVE_ARM
/// ARMv7 through LLVM MC, in the instruction set the image says for the
/// address (A32: 4 bytes; T32: 2 or 4).
static Insn decodeArm(const BinaryImage &image, uint64_t addr) {
  Insn out;
  out.addr = addr;
  llvm::ArrayRef<uint8_t> bytes = image.bytesAt(addr);
  arm::Decoder &dec = arm::Decoder::get();
  bool thumb = image.isThumb(addr);
  unsigned align = thumb ? 2 : 4;
  llvm::MCInst inst;
  unsigned size = 0;
  if (bytes.size() < align || (addr % align) ||
      !dec.decode(bytes, addr, thumb, inst, size)) {
    out.kind = Insn::Kind::Invalid;
    out.length = bytes.size() >= align && !(addr % align) ? align : 1;
    if (bytes.empty()) {
      out.text = "?? (unmapped)";
      out.mnemonic = "db";
      return out;
    }
    out.bytes.assign(bytes.begin(), bytes.begin() + out.length);
    uint32_t w = 0;
    for (unsigned i = out.length; i-- > 0;)
      w = (w << 8) | bytes[i];
    out.mnemonic = out.length == 1 ? "db" : out.length == 2 ? ".short" : ".word";
    out.text = out.length == 1 ? llvm::formatv("db 0x{0:x-2}", w).str()
               : out.length == 2 ? llvm::formatv(".short 0x{0:x-4}", w).str()
                                 : llvm::formatv(".word 0x{0:x-8}", w).str();
    return out;
  }
  out.length = size;
  out.bytes.assign(bytes.begin(), bytes.begin() + size);
  out.text = dec.print(inst, addr, thumb);
  out.mnemonic = llvm::StringRef(out.text).trim().split(' ').first.str();
  const llvm::MCInstrDesc &d = dec.desc(inst.getOpcode());
  llvm::StringRef name = dec.opcodeName(inst.getOpcode());
  auto reg = [&](unsigned i) {
    return i < inst.getNumOperands() && inst.getOperand(i).isReg()
               ? dec.reg(inst.getOperand(i).getReg())
               : arm::RegRef{};
  };
  auto imm = [&](unsigned i) -> int64_t {
    return i < inst.getNumOperands() && inst.getOperand(i).isImm()
               ? inst.getOperand(i).getImm()
               : 0;
  };
  // Writes to pc: defs, or a loaded register list (pop {.., pc}).
  bool toPC = false, popsPC = false;
  for (unsigned i = 0; i < inst.getNumOperands(); ++i)
    if (reg(i).kind == arm::RegRef::PC &&
        (i < d.getNumDefs() ||
         (d.isVariadic() && i >= d.getNumOperands() && d.mayLoad()))) {
      toPC = true;
      popsPC = i >= d.getNumDefs();
    }
  int predIdx = d.findFirstPredOperandIdx();
  unsigned pred = predIdx >= 0 ? unsigned(imm(unsigned(predIdx))) : 14;
  if (name == "tBcc" || name == "t2Bcc")
    pred = unsigned(imm(1));
  uint64_t pcv = addr + (thumb ? 4 : 8);
  // Literal pool and pc-relative addresses.
  if (name.contains("pci")) {
    int64_t k = imm(1) == INT32_MIN ? 0 : imm(1);
    out.memRef = uint32_t((pcv & ~3ull) + k);
  } else if ((name == "LDRi12" || name == "LDRBi12") &&
             reg(1).kind == arm::RegRef::PC) {
    out.memRef = uint32_t(pcv + imm(2));
  } else if ((name == "VLDRD" || name == "VLDRS") &&
             reg(1).kind == arm::RegRef::PC) {
    int64_t o = (imm(2) & 0xff) * 4;
    out.memRef = uint32_t((pcv & ~3ull) + ((imm(2) >> 8) & 1 ? -o : o));
  } else if (name == "tADR") {
    out.memRef = uint32_t((pcv & ~3ull) + imm(1) * 4);
  } else if (name == "t2ADR") {
    out.memRef = uint32_t((pcv & ~3ull) + imm(1));
  }
  bool lrReturn = (name == "tBX" || name == "BX") &&
                  reg(0).kind == arm::RegRef::GPR && reg(0).idx == arm::kLr;
  bool movPcLr = toPC && name.contains("MOV") &&
                 reg(1).kind == arm::RegRef::GPR && reg(1).idx == arm::kLr;
  bool isReturn = d.isReturn() || name == "BX_RET" || name == "tBX_RET" ||
                  name == "MOVPCLR" || lrReturn || movPcLr ||
                  (popsPC && (reg(0).idx == arm::kSp || name.starts_with("tPOP")));
  if (d.isCall()) {
    out.target = d.isIndirectBranch() ? std::nullopt
                                      : dec.branchTarget(inst, addr, thumb, size);
    out.kind = out.target ? Insn::Kind::Call : Insn::Kind::IndirectCall;
    if (out.target) {
      bool switches = name == "BLXi" || name == "tBLXi";
      image.noteCodeMode(*out.target, switches ? !thumb : thumb);
    }
  } else if (isReturn) {
    out.kind = pred == 14 ? Insn::Kind::Ret : Insn::Kind::Other;
  } else if (d.isBranch() || toPC) {
    out.target = d.isIndirectBranch() || toPC
                     ? std::nullopt
                     : dec.branchTarget(inst, addr, thumb, size);
    bool cond = pred != 14 || name == "tCBZ" || name == "tCBNZ";
    out.kind = cond && out.target ? Insn::Kind::CondJump
               : out.target       ? Insn::Kind::Jump
               : cond             ? Insn::Kind::Other
                                  : Insn::Kind::IndirectJump;
    if (out.target)
      image.noteCodeMode(*out.target, thumb);
  } else if (name == "TRAP" || name == "tTRAP" || name == "UDF" ||
             name == "tUDF" || name == "t2UDF" || name == "BKPT" ||
             name == "tBKPT") {
    out.kind = Insn::Kind::Trap;
  }
  return out;
}
#endif

Insn Disassembler::decode(const BinaryImage &image, uint64_t addr) const {
  if (image.arch() == BinaryImage::Arch::AArch64)
    return decodeA64(image, addr);
#ifdef KRAFTWERK_HAVE_ARM
  if (image.arch() == BinaryImage::Arch::ARM)
    return decodeArm(image, addr);
#endif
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
    } else if (op.type == ZYDIS_OPERAND_TYPE_IMMEDIATE && op.imm.value.u > 0xffff) {
      out.absRef = op.imm.value.u &
                   (insn.machine_mode == ZYDIS_MACHINE_MODE_LONG_64 ? ~0ull : 0xffffffffull);
    } else if (op.type == ZYDIS_OPERAND_TYPE_MEMORY && op.mem.base == ZYDIS_REGISTER_NONE &&
               op.mem.index == ZYDIS_REGISTER_NONE && op.mem.disp.has_displacement &&
               op.mem.disp.value > 0xffff) {
      out.absRef = uint64_t(op.mem.disp.value);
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

namespace {

static bool parseImm(llvm::StringRef s, uint64_t &out) {
  s = s.trim().ltrim('#').rtrim(']');
  if (s.empty())
    return false;
  if (!s.getAsInteger(0, out))
    return true;
  int64_t sv = 0;
  if (!s.getAsInteger(0, sv)) {
    out = uint64_t(sv);
    return true;
  }
  return false;
}

static int parseA64Gpr(llvm::StringRef r, bool &is32) {
  r = r.trim();
  is32 = false;
  if (r.size() < 2 || (r[0] != 'x' && r[0] != 'w'))
    return -1;
  is32 = (r[0] == 'w');
  unsigned idx = 0;
  if (r.drop_front().getAsInteger(10, idx) || idx > 30)
    return -1;
  return int(idx);
}

static bool hasPrefixBytes(llvm::ArrayRef<uint8_t> data,
                           llvm::ArrayRef<uint8_t> pat) {
  return data.size() >= pat.size() &&
         std::memcmp(data.data(), pat.data(), pat.size()) == 0;
}

static uint32_t readU32LE(const uint8_t *p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
         (uint32_t(p[3]) << 24);
}

static uint64_t readU64LE(const uint8_t *p) {
  return uint64_t(readU32LE(p)) | (uint64_t(readU32LE(p + 4)) << 32);
}

static bool isX86ByteReg(llvm::StringRef r) {
  r = r.trim();
  if (r.size() == 2 && (r[1] == 'l' || r[1] == 'h') &&
      (r[0] == 'a' || r[0] == 'b' || r[0] == 'c' || r[0] == 'd'))
    return true;
  if (r == "sil" || r == "dil" || r == "bpl" || r == "spl")
    return true;
  return r.size() >= 3 && r[0] == 'r' && r.back() == 'b';
}

struct TagDetector {
  const BinaryImage &image;
  uint64_t entry;
  BinaryImage::Arch arch;
  bool isImportThunk = false;

  unsigned insns = 0;
  unsigned indirectJumps = 0;
  unsigned unguardedIndirectJumps = 0;
  unsigned condJumps = 0;
  unsigned backEdges = 0;
  unsigned fetchBackEdges = 0;
  unsigned rets = 0;
  unsigned calls = 0;
  unsigned pushes = 0;
  unsigned xors = 0;
  unsigned ands = 0;
  unsigned muls = 0;
  unsigned shifts = 0;
  unsigned bitwiseOps = 0;
  unsigned addSubs = 0;
  unsigned simdCompute = 0;
  unsigned byteLoads = 0;
  unsigned byteStores = 0;
  unsigned eor3Count = 0;
  uint64_t firstByteLoadAddr = 0;

  bool hasByteXor = false;
  bool hasByteMaskOr256 = false;
  bool has256 = false;
  bool hasFpArith = false;
  bool hasFlagsPushPop = false;
  bool hasCmpOrCondBeforeIjump = false;
  bool seenCondBeforeIjump = false;
  bool hasSyscall = false;
  bool hasAntiDbg = false;
  bool hasRdtsc = false;
  bool hasCpuid = false;

  bool hwAes = false, hwSha256 = false, hwSha512 = false, hwSha1 = false;
  bool hwSha3 = false, hwCrc32 = false, hwCrypto = false;
  bool tblAes = false, tblSha256 = false, tblSha512 = false, tblSha3 = false;
  bool tblMd5 = false, tblCrc32 = false, tblChacha = false;
  bool apiAes = false, apiSha256 = false, apiSha512 = false, apiSha1 = false;
  bool apiSha3 = false, apiMd5 = false, apiChacha = false, apiRc4 = false;
  bool apiCrc32 = false, apiCrypto = false, apiAntiDbg = false;
  bool hasTeaDelta = false, hasTeaC6 = false, hasCrcPoly = false;

  std::set<uint32_t> sha256Hits, sha1UniqueHits, md5SharedIvHits, md5THits,
      chachaHits;
  std::set<uint64_t> sha512Hits, keccakHits;
  std::set<uint64_t> dataRefs;

  std::array<uint64_t, 32> a64RegVal{};
  std::array<bool, 32> a64RegValSet{};
  std::array<uint64_t, 32> a64Page{};
  std::array<bool, 32> a64PageSet{};

  TagDetector(const BinaryImage &img, uint64_t e)
      : image(img), entry(e), arch(img.arch()),
        isImportThunk(img.importThunks().count(e) != 0) {}

  void noteConst(uint64_t v) {
    // 64-bit constants (SHA-512, Keccak/SHA-3)
    switch (v) {
    case 0x6a09e667f3bcc908ULL:
    case 0xbb67ae8584caa73bULL:
    case 0x3c6ef372fe94f82bULL:
    case 0xa54ff53a5f1d36f1ULL:
    case 0x510e527fade682d1ULL:
    case 0x9b05688c2b3e6c1fULL:
    case 0x1f83d9abfb41bd6bULL:
    case 0x5be0cd19137e2179ULL:
    case 0x428a2f98d728ae22ULL:
    case 0x7137449123ef65cdULL:
    case 0xb5c0fbcfec4d3b2fULL:
    case 0xe9b5dba58189dbbcULL:
      sha512Hits.insert(v);
      return;
    case 0x800000000000808aULL:
    case 0x8000000080008000ULL:
    case 0x800000000000808bULL:
    case 0x8000000080008081ULL:
    case 0x8000000000008080ULL:
    case 0x8000000080008008ULL:
    case 0x8000000080000001ULL:
    case 0x8000000080008009ULL:
      keccakHits.insert(v);
      return;
    default:
      break;
    }

    // 32-bit constants (zero- or sign-extended).
    if ((v >> 32) != 0 && (v >> 32) != 0xffffffffULL)
      return;
    uint32_t u = uint32_t(v);
    switch (u) {
    case 0x6a09e667U:
    case 0xbb67ae85U:
    case 0x3c6ef372U:
    case 0xa54ff53aU:
    case 0x510e527fU:
    case 0x9b05688cU:
    case 0x1f83d9abU:
    case 0x5be0cd19U:
    case 0x428a2f98U:
    case 0x71374491U:
    case 0xb5c0fbcfU:
    case 0xe9b5dba5U:
    case 0x3956c25bU:
    case 0x59f111f1U:
    case 0x923f82a4U:
    case 0xab1c5ed5U:
      sha256Hits.insert(u);
      break;
    case 0xc3d2e1f0U:
    case 0x5a827999U:
    case 0x6ed9eba1U:
    case 0x8f1bbcdcU:
    case 0xca62c1d6U:
      sha1UniqueHits.insert(u);
      break;
    case 0x67452301U:
    case 0xefcdab89U:
    case 0x98badcfeU:
    case 0x10325476U:
      md5SharedIvHits.insert(u);
      break;
    case 0xd76aa478U:
    case 0xe8c7b756U:
    case 0x242070dbU:
    case 0xc1bdceeeU:
    case 0xf57c0fafU:
    case 0x4787c62aU:
    case 0xa8304613U:
    case 0xfd469501U:
    case 0x698098d8U:
    case 0x8b44f7afU:
    case 0xffff5bb1U:
    case 0x895cd7beU:
      md5THits.insert(u);
      break;
    case 0x61707865U:
    case 0x3320646eU:
    case 0x3120646eU:
    case 0x79622d32U:
    case 0x79622d36U:
    case 0x6b206574U:
      chachaHits.insert(u);
      break;
    case 0xedb88320U:
    case 0x82f63b78U:
    case 0x04c11db7U:
      hasCrcPoly = true;
      break;
    case 0x9e3779b9U:
    case 0x61c88647U:
      hasTeaDelta = true;
      break;
    case 0xc6ef3720U:
      hasTeaC6 = true;
      break;
    default:
      break;
    }
  }

  void noteDataRef(uint64_t addr) {
    if (addr == 0 || addr == entry || dataRefs.size() >= 64)
      return;
    if (!image.bytesAt(addr).empty())
      dataRefs.insert(addr);
  }

  void noteCalleeSymbol(llvm::StringRef raw) {
    if (raw.empty() || isImportThunk)
      return;
    // Strip DLL prefix ("dll!name") and leading underscores.
    if (size_t bang = raw.find('!'); bang != llvm::StringRef::npos)
      raw = raw.drop_front(bang + 1);
    std::string lo = raw.lower();
    llvm::StringRef s(lo);
    while (s.starts_with("_"))
      s = s.drop_front();
    if (s.starts_with("imp_"))
      s = s.drop_front(4);
    while (s.starts_with("_"))
      s = s.drop_front();

    if (s.contains("sha256") || s.contains("sha_256"))
      apiSha256 = true;
    else if (s.contains("sha512") || s.contains("sha_512") ||
             s.contains("sha384") || s.contains("sha_384"))
      apiSha512 = true;
    else if (s.contains("sha1") || s.contains("sha_1"))
      apiSha1 = true;
    else if (s.contains("sha3") || s.contains("keccak"))
      apiSha3 = true;
    else if (s.starts_with("md5") || s.contains("_md5") || s.contains("cc_md5"))
      apiMd5 = true;
    else if (s.starts_with("aes_") || s.starts_with("aes128") ||
             s.starts_with("aes192") || s.starts_with("aes256") ||
             s.starts_with("aesencrypt") || s.starts_with("aesdecrypt") ||
             s.contains("_aes_") || s.contains("evp_aes") ||
             s.contains("mbedtls_aes") || s.contains("aes_encrypt") ||
             s.contains("aes_decrypt") || s.contains("aes_set_"))
      apiAes = true;
    else if (s.contains("chacha") || s.contains("salsa20"))
      apiChacha = true;
    else if (!s.contains("arc4random") &&
             (s.starts_with("rc4") || s.contains("_rc4") ||
              s.contains("mbedtls_arc4") || s.starts_with("arc4_")))
      apiRc4 = true;
    else if (s.contains("crc32"))
      apiCrc32 = true;
    else if (s.starts_with("cccrypt") || s.starts_with("cckeyderivation") ||
             s.starts_with("cchmac") || s.starts_with("ccdigest") ||
             s.starts_with("cc_sha") || s.starts_with("evp_cipher") ||
             s.starts_with("evp_encrypt") || s.starts_with("evp_decrypt") ||
             s.starts_with("evp_digest") || s.starts_with("evp_sign") ||
             s.starts_with("evp_verify") || s.starts_with("evp_pkey") ||
             s.starts_with("rsa_") || s.starts_with("ecdsa_") ||
             s.starts_with("ecdh_") || s.starts_with("hmac") ||
             s.starts_with("pbkdf2") || s.starts_with("pkcs5") ||
             s.starts_with("bcryptencrypt") || s.starts_with("bcryptdecrypt") ||
             s.starts_with("bcryptcreatehash") ||
             s.starts_with("bcrypthashdata") ||
             s.starts_with("bcryptgenrandom") ||
             s.starts_with("cryptencrypt") || s.starts_with("cryptdecrypt") ||
             s.starts_with("cryptcreatehash") ||
             s.starts_with("crypthashdata") ||
             s.starts_with("cryptderivekey") || s.starts_with("seckey") ||
             s.starts_with("sectrust") || s.starts_with("secrandom") ||
             s.starts_with("mbedtls_") || s.starts_with("sodium_") ||
             s.starts_with("crypto_box") || s.starts_with("crypto_secretbox") ||
             s.starts_with("crypto_aead") || s.starts_with("crypto_sign") ||
             s.starts_with("crypto_pwhash") ||
             s.starts_with("deviceidentitycreatehostsignature"))
      apiCrypto = true;

    if (s == "ptrace" || s == "isdebuggerpresent" ||
        s == "checkremotedebuggerpresent" ||
        s == "ntqueryinformationprocess" || s == "ntsetinformationthread" ||
        s == "debugactiveprocess")
      apiAntiDbg = true;
  }

  void observe(const Insn &in) {
    ++insns;
    llvm::StringRef mn(in.mnemonic);
    llvm::StringRef text(in.text);
    llvm::StringRef rest = text.split(' ').second.trim();

    // Control-flow counters.
    if (in.kind == Insn::Kind::Ret)
      ++rets;
    else if (in.kind == Insn::Kind::Call || in.kind == Insn::Kind::IndirectCall)
      ++calls;
    else if (in.kind == Insn::Kind::IndirectJump) {
      ++indirectJumps;
      if (seenCondBeforeIjump)
        hasCmpOrCondBeforeIjump = true;
      else
        ++unguardedIndirectJumps;
      seenCondBeforeIjump = false;
    } else if (in.kind == Insn::Kind::CondJump) {
      ++condJumps;
      seenCondBeforeIjump = true;
    }

    if ((in.kind == Insn::Kind::Jump || in.kind == Insn::Kind::CondJump) &&
        in.target && *in.target < in.addr && *in.target >= entry) {
      ++backEdges;
      if (firstByteLoadAddr != 0 && *in.target <= firstByteLoadAddr)
        ++fetchBackEdges;
    }

    // Callee symbol / import slot check.
    if ((in.kind == Insn::Kind::Call || in.kind == Insn::Kind::Jump) &&
        in.target) {
      if (auto it = image.importThunks().find(*in.target);
          it != image.importThunks().end())
        noteCalleeSymbol(it->second);
      else if (auto sym = image.symbolAt(*in.target))
        noteCalleeSymbol(*sym);
    }
    if (in.kind == Insn::Kind::IndirectCall && in.memRef) {
      if (auto imp = image.importAt(*in.memRef))
        noteCalleeSymbol(*imp);
    }

    // Common hardware crypto / syscall instructions across arches.
    if (mn.starts_with("sha256") || mn.contains("sha256"))
      hwSha256 = true;
    else if (mn.starts_with("sha512") || mn.contains("sha512"))
      hwSha512 = true;
    else if (mn.starts_with("sha1"))
      hwSha1 = true;
    else if (mn.starts_with("crc32"))
      hwCrc32 = true;
    else if (mn.starts_with("sm3") || mn.starts_with("sm4") ||
             mn.starts_with("vsm3") || mn.starts_with("vsm4"))
      hwCrypto = true;

    if (arch == BinaryImage::Arch::AArch64)
      observeA64(in, mn, text, rest);
    else if (arch == BinaryImage::Arch::ARM)
      observeArm(in, mn, text, rest);
    else
      observeX86(in, mn, text, rest);
  }

  void observeX86(const Insn &in, llvm::StringRef mn, llvm::StringRef text,
                  llvm::StringRef rest) {
    if (mn.starts_with("aes") || mn.starts_with("vaes"))
      hwAes = true;
    else if (mn == "pclmulqdq" || mn == "vpclmulqdq" || mn == "rdrand" ||
             mn == "rdseed")
      hwCrypto = true;
    else if (mn == "syscall" || mn == "sysenter" ||
             (mn == "int" && (rest == "0x80" || rest == "0x2e")))
      hasSyscall = true;
    else if (mn == "rdtsc" || mn == "rdtscp")
      hasRdtsc = true;
    else if (mn == "cpuid")
      hasCpuid = true;
    else if ((mn == "int" && rest == "0x2d") || mn == "sidt" || mn == "sgdt" ||
             mn == "sldt")
      hasAntiDbg = true;
    else if (mn == "pushf" || mn == "pushfd" || mn == "pushfq" ||
             mn == "popf" || mn == "popfd" || mn == "popfq" || mn == "lahf" ||
             mn == "sahf")
      hasFlagsPushPop = true;
    else if (mn == "push")
      ++pushes;

    // Split operands (up to 3) for zeroing-idiom & byte-op checks.
    llvm::SmallVector<llvm::StringRef, 4> ops;
    rest.split(ops, ',');
    for (llvm::StringRef &o : ops)
      o = o.trim();

    bool isSelfXor =
        (mn == "xor" || mn == "pxor" || mn == "xorps" || mn == "xorpd" ||
         mn == "vpxor" || mn == "vxorps" || mn == "vxorpd") &&
        ((ops.size() == 2 && ops[0] == ops[1]) ||
         (ops.size() == 3 && ops[1] == ops[2]));

    if (mn == "xor" && !isSelfXor) {
      ++xors;
      ++bitwiseOps;
      if (text.contains("byte ptr") ||
          (ops.size() >= 2 && (isX86ByteReg(ops[0]) || isX86ByteReg(ops[1]))))
        hasByteXor = true;
      if (ops.size() >= 2 && ops[0].starts_with("byte ptr")) {
        ++byteLoads;
        ++byteStores;
      }
    } else if (mn == "and") {
      ++ands;
      ++bitwiseOps;
      if (ops.size() >= 2 && (ops[1] == "0xff" || ops[1] == "255"))
        hasByteMaskOr256 = true;
    } else if (mn == "or" || mn == "not") {
      ++bitwiseOps;
    } else if (mn == "mul" || mn == "imul") {
      ++muls;
    } else if (mn == "shl" || mn == "shr" || mn == "sar" || mn == "sal" ||
               mn == "rol" || mn == "ror" || mn == "shld" || mn == "shrd") {
      ++shifts;
    } else if ((mn == "add" || mn == "sub" || mn == "adc" || mn == "sbb") &&
               (ops.empty() || (ops[0] != "rsp" && ops[0] != "esp"))) {
      ++addSubs;
      if (mn == "add" && ops.size() >= 2 && isX86ByteReg(ops[0]))
        hasByteMaskOr256 = true;
    } else if (mn == "inc" && !ops.empty() && isX86ByteReg(ops[0])) {
      hasByteMaskOr256 = true;
    }

    // 256 / 0x100 / 0xff checks for RC4.
    if (ops.size() >= 2 && (ops.back() == "0x100" || ops.back() == "256")) {
      has256 = true;
      hasByteMaskOr256 = true;
    } else if (ops.size() >= 2 &&
               (ops.back() == "0xff" || ops.back() == "255")) {
      hasByteMaskOr256 = true;
    }

    // Byte loads & stores (and movzx from 8-bit reg = & 0xff).
    if (mn == "movzx" && ops.size() >= 2 && isX86ByteReg(ops[1]))
      hasByteMaskOr256 = true;
    if ((mn == "movzx" || mn == "movsx" || mn == "mov") &&
        ops.size() >= 2 && ops[1].contains("byte ptr")) {
      ++byteLoads;
      if (firstByteLoadAddr == 0)
        firstByteLoadAddr = in.addr;
    } else if (mn == "mov" && ops.size() >= 2 &&
               ops[0].starts_with("byte ptr")) {
      ++byteStores;
    }

    // Scalar FP arithmetic.
    if (mn.ends_with("ss") || mn.ends_with("sd")) {
      if (mn.starts_with("add") || mn.starts_with("sub") ||
          mn.starts_with("mul") || mn.starts_with("div") ||
          mn.starts_with("vadd") || mn.starts_with("vsub") ||
          mn.starts_with("vmul") || mn.starts_with("vdiv"))
        hasFpArith = true;
    }

    // Vector SIMD compute (exclude zeroing idioms & pure moves).
    if (!isSelfXor &&
        (mn.starts_with("vpadd") || mn.starts_with("vpsub") ||
         mn.starts_with("vpmul") || mn.starts_with("vpxor") ||
         mn.starts_with("vpand") || mn.starts_with("vpor") ||
         mn.starts_with("vpshuf") || mn.starts_with("vpalign") ||
         mn.starts_with("vperm") || mn.starts_with("vpsll") ||
         mn.starts_with("vpsrl") || mn.starts_with("vpsra") ||
         mn.starts_with("vfmadd") || mn.starts_with("vfmsub") ||
         mn.starts_with("vfnmadd") || mn.starts_with("vaddp") ||
         mn.starts_with("vsubp") || mn.starts_with("vmulp") ||
         mn.starts_with("vdivp") || mn.starts_with("vshufp") ||
         mn.starts_with("padd") || mn.starts_with("psub") ||
         mn.starts_with("pmul") || mn.starts_with("pxor") ||
         mn.starts_with("pshuf") || mn == "palignr" || mn.starts_with("psll") ||
         mn.starts_with("psrl") || mn.starts_with("psra") ||
         mn.starts_with("punpck") || mn.starts_with("packus") ||
         mn.starts_with("packss") || mn == "addps" || mn == "addpd" ||
         mn == "subps" || mn == "subpd" || mn == "mulps" || mn == "mulpd" ||
         mn == "shufps" || mn == "shufpd"))
      ++simdCompute;

    if (in.absRef) {
      noteConst(*in.absRef);
      if (!image.isExecutable(*in.absRef))
        noteDataRef(*in.absRef);
    }
    if (in.memRef)
      noteDataRef(*in.memRef);
  }

  void observeA64(const Insn &in, llvm::StringRef mn, llvm::StringRef text,
                  llvm::StringRef rest) {
    if (mn == "aese" || mn == "aesd" || mn == "aesmc" || mn == "aesimc")
      hwAes = true;
    else if (mn == "rax1" || mn == "xar" || mn == "bcax")
      hwSha3 = true;
    else if (mn == "eor3")
      ++eor3Count;
    else if (mn == "pmull" || mn == "pmull2" || mn == "rndr" || mn == "rndrrs")
      hwCrypto = true;
    else if (mn == "svc")
      hasSyscall = true;
    else if (mn == "mrs" &&
             (rest.contains_insensitive("cntvct_el0") ||
              rest.contains_insensitive("pmccntr_el0")))
      hasAntiDbg = true;

    llvm::SmallVector<llvm::StringRef, 4> ops;
    rest.split(ops, ',');
    for (llvm::StringRef &o : ops)
      o = o.trim();

    // Track adrp + add/ldr for data references & mov/movz/movk/movn for
    // 32/64-bit software crypto constants.
    bool is32 = false;
    int rd = ops.empty() ? -1 : parseA64Gpr(ops[0], is32);

    if (mn == "adrp" && in.memRef && rd >= 0) {
      a64Page[rd] = *in.memRef;
      a64PageSet[rd] = true;
      a64RegValSet[rd] = false;
    } else if (mn == "add" && ops.size() == 3) {
      bool b32 = false;
      int rn = parseA64Gpr(ops[1], b32);
      uint64_t off = 0;
      if (rn >= 0 && a64PageSet[rn] && parseImm(ops[2], off)) {
        uint64_t target = a64Page[rn] + off;
        noteDataRef(target);
        if (auto imp = image.importAt(target))
          noteCalleeSymbol(*imp);
      }
      if (rd >= 0) {
        a64PageSet[rd] = false;
        a64RegValSet[rd] = false;
      }
    } else if ((mn.starts_with("ldr") || mn.starts_with("ldp")) &&
               ops.size() >= 2) {
      if (in.memRef) {
        noteDataRef(*in.memRef);
        // Literal pool load: feed scalar/vector words directly into noteConst.
        llvm::ArrayRef<uint8_t> lit = image.bytesAt(*in.memRef);
        if (lit.size() >= 4)
          noteConst(readU32LE(lit.data()));
        if (lit.size() >= 8)
          noteConst(readU64LE(lit.data()));
      } else if (ops[1].starts_with("[")) {
        llvm::StringRef base = ops[1].drop_front().rtrim(']');
        bool b32 = false;
        int rn = parseA64Gpr(base, b32);
        uint64_t off = 0;
        if (rn >= 0 && a64PageSet[rn] &&
            (ops.size() == 2 || parseImm(ops[2], off))) {
          uint64_t target = a64Page[rn] + off;
          noteDataRef(target);
          if (auto imp = image.importAt(target))
            noteCalleeSymbol(*imp);
        }
      }
      if (rd >= 0) {
        a64PageSet[rd] = false;
        a64RegValSet[rd] = false;
      }
    } else if ((mn == "mov" || mn == "movz" || mn == "movn" || mn == "movk") &&
               rd >= 0 && ops.size() >= 2) {
      a64PageSet[rd] = false;
      uint64_t imm = 0;
      if (parseImm(ops[1], imm)) {
        unsigned shift = 0;
        if (ops.size() >= 3 && ops[2].starts_with("lsl")) {
          uint64_t sh = 0;
          if (parseImm(ops[2].drop_front(3), sh) && sh < 64)
            shift = unsigned(sh);
        }
        if (mn == "mov" || mn == "movz") {
          uint64_t val = (imm << shift);
          if (is32)
            val &= 0xffffffffULL;
          a64RegVal[rd] = val;
          a64RegValSet[rd] = true;
          noteConst(val);
        } else if (mn == "movn") {
          uint64_t val = ~(imm << shift);
          if (is32)
            val &= 0xffffffffULL;
          a64RegVal[rd] = val;
          a64RegValSet[rd] = true;
          noteConst(val);
        } else if (mn == "movk") {
          uint64_t cur = a64RegValSet[rd] ? a64RegVal[rd] : 0;
          uint64_t mask = 0xffffULL << shift;
          uint64_t val = (cur & ~mask) | ((imm & 0xffffULL) << shift);
          if (is32)
            val &= 0xffffffffULL;
          a64RegVal[rd] = val;
          a64RegValSet[rd] = true;
          noteConst(val);
        }
      } else {
        a64RegValSet[rd] = false;
      }
    } else if (rd >= 0 && !mn.starts_with("st") && !mn.starts_with("b") &&
               !mn.starts_with("cb") && !mn.starts_with("tb") &&
               !mn.starts_with("cmp") && !mn.starts_with("tst")) {
      a64PageSet[rd] = false;
      a64RegValSet[rd] = false;
    }

    if (in.memRef && mn != "adrp")
      noteDataRef(*in.memRef);

    // Track csel/cmp before br on AArch64 (bounds-checked jump tables).
    if (mn == "csel" || mn == "cmp")
      seenCondBeforeIjump = true;

    // Check vector NEON compute ops (operating on lane arrangement .16b/.4s/...).
    bool isNeonVec =
        rest.contains(".16b") || rest.contains(".8b") || rest.contains(".8h") ||
        rest.contains(".4h") || rest.contains(".4s") || rest.contains(".2s") ||
        rest.contains(".2d");
    if (isNeonVec &&
        (mn == "add" || mn == "sub" || mn == "mul" || mn == "mla" ||
         mn == "mls" || mn == "fmla" || mn == "fmls" || mn == "fadd" ||
         mn == "fsub" || mn == "fmul" || mn == "eor" || mn == "and" ||
         mn == "orr" || mn == "bic" || mn == "tbl" || mn == "tbx" ||
         mn == "ext" || mn == "uzp1" || mn == "uzp2" || mn == "trn1" ||
         mn == "trn2" || mn == "zip1" || mn == "zip2" || mn == "rev64" ||
         mn == "rev32" || mn == "rev16" || mn == "shl" || mn == "ushr" ||
         mn == "sshr" || mn == "sri" || mn == "sli" || mn == "cnt" ||
         mn == "addv" || mn == "umax" || mn == "umin" || mn == "smax" ||
         mn == "smin" || mn == "cmeq" || mn == "cmgt" || mn == "cmhi" ||
         mn == "bsl" || mn == "bit" || mn == "bif" || mn == "sqdmulh" ||
         mn == "pmul" || mn == "eor3")) {
      bool zeroVec = (mn == "eor" && ops.size() >= 3 && ops[1] == ops[2]);
      if (!zeroVec)
        ++simdCompute;
    }

    // Scalar arithmetic / bitwise / byte ops.
    if (mn == "eor" || mn == "eon") {
      if (!(ops.size() >= 3 && ops[1] == ops[2])) {
        ++xors;
        ++bitwiseOps;
        if (!isNeonVec)
          hasByteXor = true;
      }
    } else if (mn == "and" || mn == "ands" || mn == "bic" || mn == "bics") {
      ++ands;
      ++bitwiseOps;
      if (ops.size() >= 3 && (ops[2] == "#0xff" || ops[2] == "#255"))
        hasByteMaskOr256 = true;
    } else if (mn == "orr" || mn == "orn" || mn == "mvn") {
      if (!(mn == "orr" && ops.size() >= 3 &&
            (ops[1] == "xzr" || ops[1] == "wzr")))
        ++bitwiseOps;
    } else if (mn == "mul" || mn == "madd" || mn == "msub" || mn == "smull" ||
               mn == "umull" || mn == "smaddl" || mn == "umaddl" ||
               mn == "smulh" || mn == "umulh") {
      ++muls;
    } else if (mn == "lsl" || mn == "lsr" || mn == "asr" || mn == "ror" ||
               mn == "extr" || mn == "ubfm" || mn == "sbfm") {
      ++shifts;
    } else if ((mn == "add" || mn == "adds" || mn == "sub" || mn == "subs") &&
               !ops.empty() && ops[0] != "sp") {
      ++addSubs;
    } else if (mn == "uxtb") {
      hasByteMaskOr256 = true;
    }

    if (mn == "ldrb" || mn == "ldrsb" || mn == "ldarb" || mn == "ldxrb") {
      ++byteLoads;
      if (firstByteLoadAddr == 0)
        firstByteLoadAddr = in.addr;
    } else if (mn == "strb" || mn == "stlrb" || mn == "stxrb") {
      ++byteStores;
    }

    if (!ops.empty() &&
        (ops.back() == "#0x100" || ops.back() == "#256")) {
      has256 = true;
      hasByteMaskOr256 = true;
    } else if (!ops.empty() &&
               (ops.back() == "#0xff" || ops.back() == "#255")) {
      hasByteMaskOr256 = true;
    }

    if (!isNeonVec &&
        (mn == "fadd" || mn == "fsub" || mn == "fmul" || mn == "fdiv" ||
         mn == "fmadd" || mn == "fmsub"))
      hasFpArith = true;
  }

  void observeArm(const Insn &in, llvm::StringRef mn, llvm::StringRef text,
                  llvm::StringRef rest) {
    if (mn == "aese" || mn == "aesd" || mn == "aesmc" || mn == "aesimc")
      hwAes = true;
    else if (mn == "svc" || mn == "swi")
      hasSyscall = true;
    else if (mn.starts_with("eor")) {
      ++xors;
      ++bitwiseOps;
      hasByteXor = true;
    } else if (mn.starts_with("and") || mn.starts_with("bic")) {
      ++ands;
      ++bitwiseOps;
    } else if (mn.starts_with("orr") || mn.starts_with("mvn")) {
      ++bitwiseOps;
    } else if (mn.starts_with("mul") || mn.starts_with("mla") ||
               mn.starts_with("mls")) {
      ++muls;
    } else if (mn.starts_with("lsl") || mn.starts_with("lsr") ||
               mn.starts_with("asr") || mn.starts_with("ror")) {
      ++shifts;
    } else if (mn.starts_with("ldrb") || mn.starts_with("ldrsb")) {
      ++byteLoads;
      if (firstByteLoadAddr == 0)
        firstByteLoadAddr = in.addr;
    } else if (mn.starts_with("strb")) {
      ++byteStores;
    } else if (mn == "uxtb") {
      hasByteMaskOr256 = true;
    } else if (mn.starts_with("vadd") || mn.starts_with("vsub") ||
               mn.starts_with("vmul") || mn.starts_with("veor") ||
               mn.starts_with("vmla")) {
      ++simdCompute;
    }

    if (rest.contains("#256") || rest.contains("#0x100")) {
      has256 = true;
      hasByteMaskOr256 = true;
    } else if (rest.contains("#255") || rest.contains("#0xff")) {
      hasByteMaskOr256 = true;
    }

    if (in.memRef) {
      noteDataRef(*in.memRef);
      llvm::ArrayRef<uint8_t> lit = image.bytesAt(*in.memRef);
      if (lit.size() >= 4)
        noteConst(readU32LE(lit.data()));
    }
  }

  void inspectDataRefs() {
    static constexpr uint8_t kAesSbox[16] = {
        0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5,
        0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76};
    static constexpr uint8_t kAesInvSbox[16] = {
        0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38,
        0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb};
    static constexpr uint8_t kAesTe0LE[16] = {
        0xa5, 0x63, 0x63, 0xc6, 0x84, 0x7c, 0x7c, 0xf8,
        0x99, 0x77, 0x77, 0xee, 0x8d, 0x7b, 0x7b, 0xf6};
    static constexpr uint8_t kAesTe0BE[16] = {
        0xc6, 0x63, 0x63, 0xa5, 0xf8, 0x7c, 0x7c, 0x84,
        0xee, 0x77, 0x77, 0x99, 0xf6, 0x7b, 0x7b, 0x8d};
    static constexpr uint8_t kAesTd0LE[16] = {
        0x50, 0xa7, 0xf4, 0x51, 0x53, 0x65, 0x41, 0x7e,
        0xc3, 0xa4, 0x17, 0x1a, 0x96, 0x5e, 0x27, 0x3a};
    static constexpr uint8_t kAesTd0BE[16] = {
        0x51, 0xf4, 0xa7, 0x50, 0x7e, 0x41, 0x65, 0x53,
        0x1a, 0x17, 0xa4, 0xc3, 0x3a, 0x27, 0x5e, 0x96};
    static constexpr uint8_t kAesRcon[10] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36};
    static constexpr uint8_t kSha256KLE[16] = {
        0x98, 0x2f, 0x8a, 0x42, 0x91, 0x44, 0x37, 0x71,
        0xcf, 0xfb, 0xc0, 0xb5, 0xa5, 0xdb, 0xb5, 0xe9};
    static constexpr uint8_t kSha256KBE[16] = {
        0x42, 0x8a, 0x2f, 0x98, 0x71, 0x37, 0x44, 0x91,
        0xb5, 0xc0, 0xfb, 0xcf, 0xe9, 0xb5, 0xdb, 0xa5};
    static constexpr uint8_t kSha256HLE[16] = {
        0x67, 0xe6, 0x09, 0x6a, 0x85, 0xae, 0x67, 0xbb,
        0x72, 0xf3, 0x6e, 0x3c, 0x3a, 0xf5, 0x4f, 0xa5};
    static constexpr uint8_t kSha512KLE[16] = {
        0x22, 0xae, 0x28, 0xd7, 0x98, 0x2f, 0x8a, 0x42,
        0xcd, 0x65, 0xef, 0x23, 0x91, 0x44, 0x37, 0x71};
    static constexpr uint8_t kSha512HLE[16] = {
        0x08, 0xc9, 0xbc, 0xf3, 0x67, 0xe6, 0x09, 0x6a,
        0x3b, 0xa7, 0xca, 0x84, 0x85, 0xae, 0x67, 0xbb};
    static constexpr uint8_t kKeccakRCLE[32] = {
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x82, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x8a, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
        0x00, 0x80, 0x00, 0x80, 0x00, 0x00, 0x00, 0x80};
    static constexpr uint8_t kMd5TLE[16] = {
        0x78, 0xa4, 0x6a, 0xd7, 0x56, 0xb7, 0xc7, 0xe8,
        0xdb, 0x70, 0x20, 0x24, 0xee, 0xce, 0xbd, 0xc1};
    static constexpr uint8_t kCrc32IeeeLE[16] = {
        0x00, 0x00, 0x00, 0x00, 0x96, 0x30, 0x07, 0x77,
        0x2c, 0x61, 0x0e, 0xee, 0xba, 0x51, 0x09, 0x99};
    static constexpr uint8_t kCrc32CastLE[16] = {
        0x00, 0x00, 0x00, 0x00, 0x03, 0x83, 0x6b, 0xf2,
        0xf7, 0x70, 0x3b, 0xe1, 0xf4, 0xf3, 0x50, 0x13};
    static constexpr uint8_t kChaCha32[16] = {
        'e', 'x', 'p', 'a', 'n', 'd', ' ', '3',
        '2', '-', 'b', 'y', 't', 'e', ' ', 'k'};
    static constexpr uint8_t kChaCha16[16] = {
        'e', 'x', 'p', 'a', 'n', 'd', ' ', '1',
        '6', '-', 'b', 'y', 't', 'e', ' ', 'k'};

    for (uint64_t ref : dataRefs) {
      llvm::ArrayRef<uint8_t> d = image.bytesAt(ref);
      if (d.size() < 4)
        continue;
      if (hasPrefixBytes(d, kAesSbox) || hasPrefixBytes(d, kAesInvSbox) ||
          hasPrefixBytes(d, kAesTe0LE) || hasPrefixBytes(d, kAesTe0BE) ||
          hasPrefixBytes(d, kAesTd0LE) || hasPrefixBytes(d, kAesTd0BE) ||
          hasPrefixBytes(d, kAesRcon))
        tblAes = true;
      if (hasPrefixBytes(d, kSha256KLE) || hasPrefixBytes(d, kSha256KBE) ||
          hasPrefixBytes(d, kSha256HLE))
        tblSha256 = true;
      if (hasPrefixBytes(d, kSha512KLE) || hasPrefixBytes(d, kSha512HLE))
        tblSha512 = true;
      if (hasPrefixBytes(d, kKeccakRCLE))
        tblSha3 = true;
      if (hasPrefixBytes(d, kMd5TLE))
        tblMd5 = true;
      if (hasPrefixBytes(d, kCrc32IeeeLE) || hasPrefixBytes(d, kCrc32CastLE))
        tblCrc32 = true;
      if (hasPrefixBytes(d, kChaCha32) || hasPrefixBytes(d, kChaCha16))
        tblChacha = true;

      // Also check vector/literal constant pools (up to 16 bytes) for non-exec
      // data refs.
      if (!image.isExecutable(ref)) {
        size_t nWords = std::min<size_t>(d.size() / 4, 4);
        for (size_t i = 0; i < nWords; ++i)
          noteConst(readU32LE(d.data() + i * 4));
        size_t nQwords = std::min<size_t>(d.size() / 8, 2);
        for (size_t i = 0; i < nQwords; ++i)
          noteConst(readU64LE(d.data() + i * 8));
      }
    }
  }

  std::vector<std::string> finalize(const Disassembler &disasm,
                                    const FunctionExtent &ext) {
    inspectDataRefs();

    std::vector<std::string> tags;
    auto add = [&](const char *t) { tags.emplace_back(t); };

    bool isAes = hwAes || tblAes || apiAes;
    bool isSha256 = hwSha256 || tblSha256 || apiSha256 || sha256Hits.size() >= 2;
    bool isSha512 = hwSha512 || tblSha512 || apiSha512 || sha512Hits.size() >= 2;
    bool isSha1 =
        hwSha1 || apiSha1 || sha1UniqueHits.size() >= 2 ||
        (!sha1UniqueHits.empty() && !md5SharedIvHits.empty());
    bool isSha3 = hwSha3 || tblSha3 || apiSha3 || keccakHits.size() >= 2 ||
                  eor3Count >= 4;
    bool isMd5 = tblMd5 || apiMd5 || md5THits.size() >= 2 ||
                 (!isSha1 && md5SharedIvHits.size() >= 3);
    bool isChacha = tblChacha || apiChacha || chachaHits.size() >= 2;
    bool isCrc32 = hwCrc32 || tblCrc32 || apiCrc32 || hasCrcPoly;
    bool isTea = hasTeaC6 ||
                 (hasTeaDelta && backEdges >= 1 && shifts >= 2 && xors >= 1);

    // RC4 structural heuristic (KSA or PRGA) + API name match.
    bool isRc4 = apiRc4;
    if (!isRc4 && !isImportThunk && !isAes && !isSha256 && !isSha512 &&
        !isSha1 && !isMd5 && !isChacha && !hasFpArith && insns >= 15 &&
        insns <= 220 && backEdges >= 1) {
      bool prgaLike = byteLoads >= 3 && byteStores >= 3 && hasByteXor &&
                      hasByteMaskOr256;
      bool ksaLike = backEdges >= 2 && has256 && byteLoads >= 2 &&
                     byteStores >= 3;
      if (prgaLike || ksaLike)
        isRc4 = true;
    }

    if (isAes)
      add("aes");
    if (isSha256)
      add("sha256");
    if (isSha512)
      add("sha512");
    if (isSha1)
      add("sha1");
    if (isSha3)
      add("sha3");
    if (isMd5)
      add("md5");
    if (isChacha)
      add("chacha");
    if (isRc4)
      add("rc4");
    if (isTea)
      add("tea");
    if (isCrc32)
      add("crc32");

    bool hasSpecificCrypto = isAes || isSha256 || isSha512 || isSha1 ||
                             isSha3 || isMd5 || isChacha || isRc4 || isTea;
    if ((hwCrypto || apiCrypto) && !hasSpecificCrypto)
      add("crypto");

    // VM interpreter / bytecode dispatcher detection.
    bool isVm = false;
    if (!isImportThunk && indirectJumps >= 1 && insns >= 8) {
      if (hasFlagsPushPop || (pushes >= 6 && rets == 0) ||
          unguardedIndirectJumps >= 4) {
        isVm = true;
      } else if (fetchBackEdges >= 3 && insns >= 25) {
        isVm = true;
      } else if (indirectJumps == 1 && firstByteLoadAddr != 0 && calls <= 1 &&
                 insns <= 80) {
        // Check for jump-table handlers in unwalked gaps [entry, limit) that
        // loop back to the bytecode fetch header (dispatch loop).
        uint64_t limit = std::max(ext.end, entry + 4096);
        const auto &fns = image.functions();
        auto nextFn = std::upper_bound(fns.begin(), fns.end(), entry);
        if (nextFn != fns.end() && *nextFn > entry && *nextFn < limit)
          limit = *nextFn;
        unsigned handlerBackJumps = fetchBackEdges;
        bool hasDirectLoopReturn = fetchBackEdges > 0;
        uint64_t p = entry;
        for (unsigned step = 0; step < 512 && p < limit; ++step) {
          if (!image.isExecutable(p))
            break;
          Insn hin = disasm.decode(image, p);
          if (hin.kind == Insn::Kind::Invalid || hin.length == 0)
            break;
          if (!ext.instructions.count(p) &&
              (hin.kind == Insn::Kind::Jump ||
               hin.kind == Insn::Kind::CondJump) &&
              hin.target && *hin.target >= entry &&
              *hin.target <= firstByteLoadAddr) {
            ++handlerBackJumps;
            if (ext.instructions.count(*hin.target))
              hasDirectLoopReturn = true;
          }
          p += hin.length;
        }
        if (handlerBackJumps >= 3 && hasDirectLoopReturn)
          isVm = true;
      }
    }
    if (isVm)
      add("vm");

    // Obfuscation detection: encrypted indirect-jump thunks, multiple dynamic
    // indirect branches, or dense mixed Boolean-arithmetic (MBA).
    bool isObf = false;
    if (!isImportThunk) {
      bool encryptedThunk = indirectJumps >= 1 && rets == 0 && insns >= 5 &&
                            insns <= 80 &&
                            ((!hasCmpOrCondBeforeIjump && xors >= 2) ||
                             (condJumps == 0 && xors >= 1 && muls >= 1));
      bool multiIndirect = unguardedIndirectJumps >= 2 && insns > 6 && !isVm;
      bool denseMba = !hasSpecificCrypto && !isCrc32 && insns >= 25 &&
                      bitwiseOps >= 12 && (bitwiseOps * 100 / insns >= 45) &&
                      (muls >= 2 || (xors >= 4 && ands >= 4 && addSubs >= 6));
      if (encryptedThunk || multiIndirect || denseMba)
        isObf = true;
    }
    if (isObf)
      add("obf");

    if (hasSyscall)
      add("syscall");
    if (hasAntiDbg || apiAntiDbg || hasRdtsc || (hasCpuid && hasRdtsc))
      add("anti-dbg");
    if (simdCompute >= 4 && !hwAes && !hwSha256 && !hwSha512 && !hwSha1 &&
        !hwSha3)
      add("simd");

    return tags;
  }
};

} // namespace

FunctionExtent Disassembler::walk(const BinaryImage &image, uint64_t entry,
                                  unsigned maxInstructions,
                                  bool detectTags) const {
  FunctionExtent ext;
  ext.entry = entry;
  ext.end = entry;
  std::optional<TagDetector> detector;
  if (detectTags)
    detector.emplace(image, entry);
  std::deque<uint64_t> work{entry};
  while (!work.empty()) {
    uint64_t a = work.front();
    work.pop_front();
    while (!ext.instructions.count(a)) {
      if (!image.isExecutable(a))
        break;
      if (ext.instructions.size() >= maxInstructions) {
        ext.truncated = true;
        if (detector)
          ext.tags = detector->finalize(*this, ext);
        return ext;
      }
      Insn in = decode(image, a);
      ext.instructions.insert(a);
      ext.end = std::max(ext.end, a + in.length);
      if (detector)
        detector->observe(in);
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
  if (detector)
    ext.tags = detector->finalize(*this, ext);
  return ext;
}
