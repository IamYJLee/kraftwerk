//===- Decoder.cpp - Hardened WebAssembly binary decoder ------------------===//

#include "kraftwerk/Wasm/Decoder.h"

#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"

#include <cstring>

using namespace kraftwerk::wasm;
using llvm::Error;
using llvm::Expected;
using llvm::createStringError;
using llvm::formatv;

namespace {

Error decodeErr(uint32_t off, llvm::StringRef msg) {
  return createStringError(llvm::inconvertibleErrorCode(),
                           formatv("wasm decode error at 0x{0:x}: {1}", off, msg).str());
}

struct Reader {
  llvm::ArrayRef<uint8_t> buf;
  size_t pos = 0;
  size_t end = 0;

  Reader(llvm::ArrayRef<uint8_t> b) : buf(b), pos(0), end(b.size()) {}
  Reader(llvm::ArrayRef<uint8_t> b, size_t p, size_t e)
      : buf(b), pos(p), end(e) {}

  size_t remaining() const { return end > pos ? end - pos : 0; }
  bool atEnd() const { return pos >= end; }

  Expected<uint8_t> readByte() {
    if (pos >= end)
      return decodeErr(static_cast<uint32_t>(pos), "unexpected end of input");
    return buf[pos++];
  }

  Expected<llvm::ArrayRef<uint8_t>> readBytes(size_t n) {
    if (n > remaining())
      return decodeErr(static_cast<uint32_t>(pos), "truncated byte range");
    auto slice = buf.slice(pos, n);
    pos += n;
    return slice;
  }

  Expected<uint32_t> readU32() {
    uint32_t result = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 5; ++i) {
      auto b = readByte();
      if (!b)
        return b.takeError();
      if (i == 4 && (*b & 0xF0) != 0)
        return decodeErr(static_cast<uint32_t>(pos - 1), "u32 LEB128 overflow");
      result |= static_cast<uint32_t>(*b & 0x7F) << shift;
      if ((*b & 0x80) == 0)
        return result;
      shift += 7;
    }
    return decodeErr(static_cast<uint32_t>(pos), "u32 LEB128 too long");
  }

  Expected<uint64_t> readU64() {
    uint64_t result = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 10; ++i) {
      auto b = readByte();
      if (!b)
        return b.takeError();
      if (i == 9 && (*b & 0xFE) != 0)
        return decodeErr(static_cast<uint32_t>(pos - 1), "u64 LEB128 overflow");
      result |= static_cast<uint64_t>(*b & 0x7F) << shift;
      if ((*b & 0x80) == 0)
        return result;
      shift += 7;
    }
    return decodeErr(static_cast<uint32_t>(pos), "u64 LEB128 too long");
  }

  Expected<int32_t> readS32() {
    uint32_t result = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 5; ++i) {
      auto b = readByte();
      if (!b)
        return b.takeError();
      if (i == 4) {
        uint8_t hi = *b & 0xF8;
        if ((*b & 0x08) ? (hi != 0x78) : (hi != 0x00))
          return decodeErr(static_cast<uint32_t>(pos - 1), "s32 LEB128 overflow");
      }
      result |= static_cast<uint32_t>(*b & 0x7F) << shift;
      shift += 7;
      if ((*b & 0x80) == 0) {
        if (shift < 32 && (*b & 0x40))
          result |= (~0u << shift);
        return static_cast<int32_t>(result);
      }
    }
    return decodeErr(static_cast<uint32_t>(pos), "s32 LEB128 too long");
  }

  Expected<int64_t> readS33() {
    uint64_t result = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 5; ++i) {
      auto b = readByte();
      if (!b)
        return b.takeError();
      if (i == 4 && (*b & 0x80))
        return decodeErr(static_cast<uint32_t>(pos - 1), "s33 LEB128 too long");
      result |= static_cast<uint64_t>(*b & 0x7F) << shift;
      shift += 7;
      if ((*b & 0x80) == 0) {
        if (shift < 64 && (*b & 0x40))
          result |= (~0ull << shift);
        return static_cast<int64_t>(result);
      }
    }
    return decodeErr(static_cast<uint32_t>(pos), "s33 LEB128 too long");
  }

  Expected<int64_t> readS64() {
    uint64_t result = 0;
    unsigned shift = 0;
    for (unsigned i = 0; i < 10; ++i) {
      auto b = readByte();
      if (!b)
        return b.takeError();
      if (i == 9) {
        uint8_t hi = *b & 0xFE;
        if ((*b & 0x01) ? (hi != 0x7E) : (hi != 0x00))
          return decodeErr(static_cast<uint32_t>(pos - 1), "s64 LEB128 overflow");
      }
      result |= static_cast<uint64_t>(*b & 0x7F) << shift;
      shift += 7;
      if ((*b & 0x80) == 0) {
        if (shift < 64 && (*b & 0x40))
          result |= (~0ull << shift);
        return static_cast<int64_t>(result);
      }
    }
    return decodeErr(static_cast<uint32_t>(pos), "s64 LEB128 too long");
  }

  Expected<uint32_t> readFixedU32() {
    auto s = readBytes(4);
    if (!s)
      return s.takeError();
    uint32_t v = 0;
    std::memcpy(&v, s->data(), 4);
    return v;
  }

  Expected<uint64_t> readFixedU64() {
    auto s = readBytes(8);
    if (!s)
      return s.takeError();
    uint64_t v = 0;
    std::memcpy(&v, s->data(), 8);
    return v;
  }

  Expected<std::string> readString(uint32_t maxLen) {
    auto len = readU32();
    if (!len)
      return len.takeError();
    if (*len > maxLen)
      return decodeErr(static_cast<uint32_t>(pos), "string exceeds limit");
    auto s = readBytes(*len);
    if (!s)
      return s.takeError();
    return std::string(reinterpret_cast<const char *>(s->data()), s->size());
  }

  Expected<ValType> readValType() {
    auto b = readByte();
    if (!b)
      return b.takeError();
    switch (*b) {
    case 0x7F: return ValType::I32;
    case 0x7E: return ValType::I64;
    case 0x7D: return ValType::F32;
    case 0x7C: return ValType::F64;
    case 0x7B: return ValType::V128;
    case 0x70: return ValType::FuncRef;
    case 0x6F: return ValType::ExternRef;
    default:
      return decodeErr(static_cast<uint32_t>(pos - 1),
                       formatv("unsupported value type 0x{0:x}", *b).str());
    }
  }

  Expected<Limits> readLimits() {
    auto flags = readByte();
    if (!flags)
      return flags.takeError();
    Limits lim;
    lim.hasMax = (*flags & 0x01) != 0;
    lim.memory64 = (*flags & 0x04) != 0;
    if (lim.memory64) {
      auto mn = readU64();
      if (!mn) return mn.takeError();
      lim.min = *mn;
      if (lim.hasMax) {
        auto mx = readU64();
        if (!mx) return mx.takeError();
        lim.max = *mx;
      }
    } else {
      auto mn = readU32();
      if (!mn) return mn.takeError();
      lim.min = *mn;
      if (lim.hasMax) {
        auto mx = readU32();
        if (!mx) return mx.takeError();
        lim.max = *mx;
      }
    }
    return lim;
  }

  Error readMemArg(Insn &ins) {
    auto align = readU32();
    if (!align)
      return align.takeError();
    uint32_t memIdx = 0;
    uint32_t alignVal = *align;
    // Multi-memory proposal: bit 6 of align indicates explicit memory index.
    if (alignVal & 0x40u) {
      alignVal &= ~0x40u;
      auto mi = readU32();
      if (!mi)
        return mi.takeError();
      memIdx = *mi;
    }
    auto off = readU64();
    if (!off)
      return off.takeError();
    ins.imm = static_cast<int64_t>(*off);
    ins.imm2 = (static_cast<uint64_t>(memIdx) << 32) | alignVal;
    return Error::success();
  }
};

/// Decodes a sequence of instructions until the matching `end` of depth 0.
Error decodeExpr(Reader &r, std::vector<Insn> &insns,
                 std::vector<BrTableData> *brTables,
                 std::vector<std::array<uint8_t, 16>> *v128Imms,
                 const DecodeOptions &opts, uint64_t &totalInsns) {
  uint32_t depth = 1;
  while (depth > 0) {
    if (insns.size() >= opts.maxInsnsPerFunc ||
        totalInsns >= opts.maxTotalInsns)
      return decodeErr(static_cast<uint32_t>(r.pos),
                       "instruction count exceeds limit");
    uint32_t startOff = static_cast<uint32_t>(r.pos);
    auto b = r.readByte();
    if (!b)
      return b.takeError();
    Insn ins;
    ins.offset = startOff;
    ins.opcode = *b;

    switch (*b) {
    case op::Unreachable:
    case op::Nop:
    case op::Return:
    case op::Drop:
    case op::Select:
    case op::RefIsNull:
      break;

    case op::Block:
    case op::Loop:
    case op::If: {
      if (depth >= opts.maxNesting)
        return decodeErr(startOff, "block nesting depth exceeds limit");
      auto bt = r.readS33();
      if (!bt)
        return bt.takeError();
      ins.imm = *bt;
      ++depth;
      break;
    }
    case op::Else:
      break;
    case op::End:
      --depth;
      break;

    case op::Br:
    case op::BrIf:
    case op::Call:
    case op::ReturnCall:
    case op::LocalGet:
    case op::LocalSet:
    case op::LocalTee:
    case op::GlobalGet:
    case op::GlobalSet:
    case op::TableGet:
    case op::TableSet:
    case op::RefFunc: {
      auto idx = r.readU32();
      if (!idx)
        return idx.takeError();
      ins.imm = *idx;
      break;
    }

    case op::BrTable: {
      if (!brTables)
        return decodeErr(startOff, "br_table not allowed in constant expr");
      auto cnt = r.readU32();
      if (!cnt)
        return cnt.takeError();
      if (*cnt > opts.maxVectorLen)
        return decodeErr(startOff, "br_table target count exceeds limit");
      BrTableData tbl;
      tbl.targets.reserve(*cnt);
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto t = r.readU32();
        if (!t)
          return t.takeError();
        tbl.targets.push_back(*t);
      }
      auto def = r.readU32();
      if (!def)
        return def.takeError();
      tbl.defaultTarget = *def;
      ins.imm = static_cast<int64_t>(brTables->size());
      brTables->push_back(std::move(tbl));
      break;
    }

    case op::CallIndirect:
    case op::ReturnCallIndirect: {
      auto tidx = r.readU32();
      if (!tidx)
        return tidx.takeError();
      auto tbl = r.readU32();
      if (!tbl)
        return tbl.takeError();
      ins.imm = *tidx;
      ins.imm2 = *tbl;
      break;
    }

    case op::SelectT: {
      auto cnt = r.readU32();
      if (!cnt)
        return cnt.takeError();
      if (*cnt == 0 || *cnt > 16)
        return decodeErr(startOff, "invalid select_t type vector");
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto vt = r.readValType();
        if (!vt)
          return vt.takeError();
        if (i == 0)
          ins.imm = static_cast<int64_t>(*vt);
      }
      break;
    }

    case op::RefNull: {
      auto rt = r.readValType();
      if (!rt)
        return rt.takeError();
      ins.imm = static_cast<int64_t>(*rt);
      break;
    }

    case op::I32Load: case op::I64Load: case op::F32Load: case op::F64Load:
    case op::I32Load8S: case op::I32Load8U: case op::I32Load16S: case op::I32Load16U:
    case op::I64Load8S: case op::I64Load8U: case op::I64Load16S: case op::I64Load16U:
    case op::I64Load32S: case op::I64Load32U:
    case op::I32Store: case op::I64Store: case op::F32Store: case op::F64Store:
    case op::I32Store8: case op::I32Store16:
    case op::I64Store8: case op::I64Store16: case op::I64Store32: {
      if (Error e = r.readMemArg(ins))
        return e;
      break;
    }

    case op::MemorySize:
    case op::MemoryGrow: {
      auto memIdx = r.readU32();
      if (!memIdx)
        return memIdx.takeError();
      ins.imm = *memIdx;
      break;
    }

    case op::I32Const: {
      auto v = r.readS32();
      if (!v)
        return v.takeError();
      ins.imm = *v;
      break;
    }
    case op::I64Const: {
      auto v = r.readS64();
      if (!v)
        return v.takeError();
      ins.imm = *v;
      break;
    }
    case op::F32Const: {
      auto bits = r.readFixedU32();
      if (!bits)
        return bits.takeError();
      ins.imm = static_cast<int64_t>(*bits);
      break;
    }
    case op::F64Const: {
      auto bits = r.readFixedU64();
      if (!bits)
        return bits.takeError();
      ins.imm = static_cast<int64_t>(*bits);
      break;
    }

    case 0xFC: {
      auto sub = r.readU32();
      if (!sub)
        return sub.takeError();
      if (*sub > 0xFF)
        return decodeErr(startOff, formatv("unsupported 0xFC sub-opcode {0}", *sub).str());
      ins.opcode = static_cast<uint16_t>(op::PrefixFC | *sub);
      switch (*sub) {
      case 0: case 1: case 2: case 3: case 4: case 5: case 6: case 7:
        break; // saturating truncs
      case 8: { // memory.init dataidx memidx
        auto d = r.readU32(); if (!d) return d.takeError();
        auto m = r.readU32(); if (!m) return m.takeError();
        ins.imm = *d; ins.imm2 = *m;
        break;
      }
      case 9: { // data.drop dataidx
        auto d = r.readU32(); if (!d) return d.takeError();
        ins.imm = *d;
        break;
      }
      case 10: { // memory.copy dst src
        auto dst = r.readU32(); if (!dst) return dst.takeError();
        auto src = r.readU32(); if (!src) return src.takeError();
        ins.imm = *dst; ins.imm2 = *src;
        break;
      }
      case 11: { // memory.fill memidx
        auto m = r.readU32(); if (!m) return m.takeError();
        ins.imm = *m;
        break;
      }
      case 12: { // table.init elemidx tableidx
        auto e = r.readU32(); if (!e) return e.takeError();
        auto t = r.readU32(); if (!t) return t.takeError();
        ins.imm = *e; ins.imm2 = *t;
        break;
      }
      case 13: { // elem.drop elemidx
        auto e = r.readU32(); if (!e) return e.takeError();
        ins.imm = *e;
        break;
      }
      case 14: { // table.copy dst src
        auto dst = r.readU32(); if (!dst) return dst.takeError();
        auto src = r.readU32(); if (!src) return src.takeError();
        ins.imm = *dst; ins.imm2 = *src;
        break;
      }
      case 15: case 16: case 17: { // table.grow / table.size / table.fill
        auto t = r.readU32(); if (!t) return t.takeError();
        ins.imm = *t;
        break;
      }
      default:
        return decodeErr(startOff, formatv("unsupported 0xFC sub-opcode {0}", *sub).str());
      }
      break;
    }

    case 0xFD: {
      auto sub = r.readU32();
      if (!sub)
        return sub.takeError();
      if (*sub > 0xFF)
        return decodeErr(startOff, formatv("unsupported 0xFD SIMD sub-opcode {0}", *sub).str());
      ins.opcode = static_cast<uint16_t>(op::PrefixFD | *sub);
      if (*sub <= 0x0B || *sub == 0x5C || *sub == 0x5D) {
        // v128.load*, v128.store, v128.load32_zero, v128.load64_zero
        if (Error e = r.readMemArg(ins))
          return e;
      } else if (*sub >= 0x54 && *sub <= 0x5B) {
        // v128.load{8,16,32,64}_lane / v128.store{8,16,32,64}_lane
        if (Error e = r.readMemArg(ins))
          return e;
        auto lane = r.readByte();
        if (!lane)
          return lane.takeError();
        ins.imm2 |= static_cast<uint64_t>(*lane) << 48;
      } else if (*sub == 0x0C || *sub == 0x0D) {
        // v128.const / i8x16.shuffle: 16 bytes
        auto raw = r.readBytes(16);
        if (!raw)
          return raw.takeError();
        if (v128Imms) {
          std::array<uint8_t, 16> arr{};
          std::memcpy(arr.data(), raw->data(), 16);
          ins.imm = static_cast<int64_t>(v128Imms->size());
          v128Imms->push_back(arr);
        }
      } else if (*sub >= 0x15 && *sub <= 0x22) {
        // extract_lane / replace_lane: 1 lane byte
        auto lane = r.readByte();
        if (!lane)
          return lane.takeError();
        ins.imm = *lane;
      }
      break;
    }

    default:
      // All remaining single-byte numeric/comparison/conversion ops (0x45..0xC4)
      if (*b >= 0x45 && *b <= 0xC4)
        break;
      return decodeErr(startOff, formatv("unsupported opcode 0x{0:x}", *b).str());
    }

    ins.size = static_cast<uint32_t>(r.pos) - startOff;
    insns.push_back(ins);
    ++totalInsns;
  }
  return Error::success();
}

void parseNameSection(llvm::ArrayRef<uint8_t> bytes, NameSection &out,
                      std::vector<std::string> &warnings) {
  Reader r(bytes);
  auto readNameMap = [&](std::map<uint32_t, std::string> &dst) -> Error {
    auto cnt = r.readU32();
    if (!cnt) return cnt.takeError();
    if (*cnt > 500000) return decodeErr(static_cast<uint32_t>(r.pos), "name map too large");
    for (uint32_t i = 0; i < *cnt; ++i) {
      auto idx = r.readU32();
      if (!idx) return idx.takeError();
      auto nm = r.readString(65536);
      if (!nm) return nm.takeError();
      dst[*idx] = std::move(*nm);
    }
    return Error::success();
  };

  while (!r.atEnd()) {
    auto id = r.readByte();
    if (!id) { llvm::consumeError(id.takeError()); break; }
    auto sz = r.readU32();
    if (!sz) { llvm::consumeError(sz.takeError()); break; }
    if (*sz > r.remaining()) {
      warnings.push_back("truncated custom 'name' subsection");
      break;
    }
    Reader sub(bytes, r.pos, r.pos + *sz);
    r.pos += *sz;
    if (*id == 0) {
      if (auto nm = sub.readString(65536))
        out.moduleName = std::move(*nm);
      else
        llvm::consumeError(nm.takeError());
    } else if (*id == 1) {
      if (Error e = readNameMap(out.funcNames)) {
        warnings.push_back("partial name section (functions): " + llvm::toString(std::move(e)));
      }
    } else if (*id == 2) {
      auto fcnt = sub.readU32();
      if (!fcnt) { llvm::consumeError(fcnt.takeError()); continue; }
      for (uint32_t i = 0; i < *fcnt && i < 200000; ++i) {
        auto fidx = sub.readU32();
        if (!fidx) { llvm::consumeError(fidx.takeError()); break; }
        auto lcnt = sub.readU32();
        if (!lcnt) { llvm::consumeError(lcnt.takeError()); break; }
        auto &lm = out.localNames[*fidx];
        for (uint32_t j = 0; j < *lcnt && j < 50000; ++j) {
          auto lidx = sub.readU32();
          if (!lidx) { llvm::consumeError(lidx.takeError()); break; }
          auto nm = sub.readString(4096);
          if (!nm) { llvm::consumeError(nm.takeError()); break; }
          lm[*lidx] = std::move(*nm);
        }
      }
    } else if (*id == 5) {
      if (Error e = readNameMap(out.tableNames)) llvm::consumeError(std::move(e));
    } else if (*id == 6) {
      if (Error e = readNameMap(out.memNames)) llvm::consumeError(std::move(e));
    } else if (*id == 7) {
      if (Error e = readNameMap(out.globalNames)) llvm::consumeError(std::move(e));
    } else if (*id == 9) {
      if (Error e = readNameMap(out.dataNames)) llvm::consumeError(std::move(e));
    }
  }
}

} // namespace

Expected<std::unique_ptr<Module>>
kraftwerk::wasm::decodeModule(llvm::ArrayRef<uint8_t> bytes,
                              const DecodeOptions &opts) {
  if (bytes.size() < 8)
    return decodeErr(0, "file too small for WebAssembly header");
  if (bytes[0] != 0x00 || bytes[1] != 0x61 || bytes[2] != 0x73 || bytes[3] != 0x6D)
    return decodeErr(0, "bad WebAssembly magic (expected \\0asm)");
  uint32_t ver = 0;
  std::memcpy(&ver, bytes.data() + 4, 4);
  if (ver != 1)
    return decodeErr(4, formatv("unsupported WebAssembly version {0}", ver).str());

  auto mod = std::make_unique<Module>();
  mod->version = ver;
  mod->fileSize = static_cast<uint32_t>(bytes.size());

  Reader r(bytes);
  r.pos = 8;
  uint64_t totalInsns = 0;
  uint64_t totalDataBytes = 0;

  while (!r.atEnd()) {
    uint32_t secStart = static_cast<uint32_t>(r.pos);
    auto secId = r.readByte();
    if (!secId)
      return secId.takeError();
    auto secLen = r.readU32();
    if (!secLen)
      return secLen.takeError();
    if (*secLen > r.remaining())
      return decodeErr(secStart, "section length exceeds file size");
    Reader sec(bytes, r.pos, r.pos + *secLen);
    r.pos += *secLen;

    switch (*secId) {
    case 0: { // Custom section
      auto nm = sec.readString(65536);
      if (!nm) {
        mod->warnings.push_back("malformed custom section: " + llvm::toString(nm.takeError()));
        break;
      }
      auto payload = sec.buf.slice(sec.pos, sec.remaining());
      if (*nm == "name")
        parseNameSection(payload, mod->names, mod->warnings);
      CustomSection cs;
      cs.name = std::move(*nm);
      cs.fileOffset = secStart;
      cs.bytes.assign(payload.begin(), payload.end());
      mod->customSections.push_back(std::move(cs));
      break;
    }

    case 1: { // Type section
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt > opts.maxTypes) return decodeErr(secStart, "too many types");
      mod->types.reserve(*cnt);
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto form = sec.readByte();
        if (!form) return form.takeError();
        if (*form != 0x60)
          return decodeErr(static_cast<uint32_t>(sec.pos - 1),
                           formatv("unsupported type form 0x{0:x}", *form).str());
        FuncType ft;
        auto np = sec.readU32(); if (!np) return np.takeError();
        if (*np > opts.maxVectorLen) return decodeErr(secStart, "too many params");
        ft.params.reserve(*np);
        for (uint32_t j = 0; j < *np; ++j) {
          auto vt = sec.readValType(); if (!vt) return vt.takeError();
          ft.params.push_back(*vt);
        }
        auto nr = sec.readU32(); if (!nr) return nr.takeError();
        if (*nr > opts.maxVectorLen) return decodeErr(secStart, "too many results");
        ft.results.reserve(*nr);
        for (uint32_t j = 0; j < *nr; ++j) {
          auto vt = sec.readValType(); if (!vt) return vt.takeError();
          ft.results.push_back(*vt);
        }
        mod->types.push_back(std::move(ft));
      }
      break;
    }

    case 2: { // Import section
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt > opts.maxFunctions) return decodeErr(secStart, "too many imports");
      mod->imports.reserve(*cnt);
      for (uint32_t i = 0; i < *cnt; ++i) {
        Import imp;
        auto m = sec.readString(65536); if (!m) return m.takeError();
        auto n = sec.readString(65536); if (!n) return n.takeError();
        auto k = sec.readByte(); if (!k) return k.takeError();
        imp.module = std::move(*m);
        imp.name = std::move(*n);
        uint32_t idx = static_cast<uint32_t>(mod->imports.size());
        switch (*k) {
        case 0: {
          imp.kind = ExternKind::Func;
          auto ti = sec.readU32(); if (!ti) return ti.takeError();
          imp.typeIdx = *ti;
          mod->importFuncIndices.push_back(idx);
          mod->importedFuncCount++;
          break;
        }
        case 1: {
          imp.kind = ExternKind::Table;
          auto et = sec.readValType(); if (!et) return et.takeError();
          auto lim = sec.readLimits(); if (!lim) return lim.takeError();
          imp.elemType = *et;
          imp.limits = *lim;
          mod->importTableIndices.push_back(idx);
          mod->importedTableCount++;
          break;
        }
        case 2: {
          imp.kind = ExternKind::Memory;
          auto lim = sec.readLimits(); if (!lim) return lim.takeError();
          imp.limits = *lim;
          mod->importMemoryIndices.push_back(idx);
          mod->importedMemoryCount++;
          break;
        }
        case 3: {
          imp.kind = ExternKind::Global;
          auto gt = sec.readValType(); if (!gt) return gt.takeError();
          auto mut = sec.readByte(); if (!mut) return mut.takeError();
          imp.globalType = *gt;
          imp.globalMutable = (*mut != 0);
          mod->importGlobalIndices.push_back(idx);
          mod->importedGlobalCount++;
          break;
        }
        default:
          return decodeErr(static_cast<uint32_t>(sec.pos - 1), "unsupported import kind");
        }
        mod->imports.push_back(std::move(imp));
      }
      break;
    }

    case 3: { // Function section
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt > opts.maxFunctions) return decodeErr(secStart, "too many functions");
      mod->funcTypeIndices.reserve(*cnt);
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto ti = sec.readU32(); if (!ti) return ti.takeError();
        if (*ti >= mod->types.size())
          return decodeErr(static_cast<uint32_t>(sec.pos), "function type index out of bounds");
        mod->funcTypeIndices.push_back(*ti);
      }
      break;
    }

    case 4: { // Table section
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt > opts.maxVectorLen) return decodeErr(secStart, "too many tables");
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto et = sec.readValType(); if (!et) return et.takeError();
        auto lim = sec.readLimits(); if (!lim) return lim.takeError();
        mod->tables.push_back({*et, *lim});
      }
      break;
    }

    case 5: { // Memory section
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt > opts.maxVectorLen) return decodeErr(secStart, "too many memories");
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto lim = sec.readLimits(); if (!lim) return lim.takeError();
        mod->memories.push_back({*lim});
      }
      break;
    }

    case 6: { // Global section
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt > opts.maxVectorLen) return decodeErr(secStart, "too many globals");
      mod->globals.reserve(*cnt);
      for (uint32_t i = 0; i < *cnt; ++i) {
        Global g;
        auto gt = sec.readValType(); if (!gt) return gt.takeError();
        auto mut = sec.readByte(); if (!mut) return mut.takeError();
        g.type = *gt;
        g.isMutable = (*mut != 0);
        if (Error e = decodeExpr(sec, g.init, nullptr, &g.v128Imms, opts, totalInsns))
          return e;
        mod->globals.push_back(std::move(g));
      }
      break;
    }

    case 7: { // Export section
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt > opts.maxFunctions) return decodeErr(secStart, "too many exports");
      mod->exports.reserve(*cnt);
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto nm = sec.readString(65536); if (!nm) return nm.takeError();
        auto k = sec.readByte(); if (!k) return k.takeError();
        auto idx = sec.readU32(); if (!idx) return idx.takeError();
        if (*k > 3)
          return decodeErr(static_cast<uint32_t>(sec.pos), "invalid export kind");
        Export ex{std::move(*nm), static_cast<ExternKind>(*k), *idx};
        if (ex.kind == ExternKind::Func && !mod->exportFuncNames.count(ex.index))
          mod->exportFuncNames[ex.index] = ex.name;
        if (ex.kind == ExternKind::Global && !mod->exportGlobalNames.count(ex.index))
          mod->exportGlobalNames[ex.index] = ex.name;
        mod->exports.push_back(std::move(ex));
      }
      break;
    }

    case 8: { // Start section
      auto fi = sec.readU32();
      if (!fi) return fi.takeError();
      mod->startFunc = *fi;
      break;
    }

    case 9: { // Element section (flags 0..7)
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt > opts.maxVectorLen) return decodeErr(secStart, "too many element segments");
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto flags = sec.readU32();
        if (!flags) return flags.takeError();
        if (*flags > 7)
          return decodeErr(static_cast<uint32_t>(sec.pos), "unsupported elem flags");
        ElemSegment el;
        bool passive = (*flags & 1) != 0;
        bool hasTableIdx = (!passive && (*flags & 2) != 0);
        bool declarative = (passive && (*flags & 2) != 0);
        bool usesExprs = (*flags & 4) != 0;
        el.mode = declarative ? ElemSegment::Mode::Declarative
                              : (passive ? ElemSegment::Mode::Passive
                                         : ElemSegment::Mode::Active);
        if (hasTableIdx) {
          auto ti = sec.readU32(); if (!ti) return ti.takeError();
          el.tableIdx = *ti;
        }
        if (!passive) {
          if (Error e = decodeExpr(sec, el.offset, nullptr, nullptr, opts, totalInsns))
            return e;
        }
        if (passive || hasTableIdx) {
          if (usesExprs) {
            auto rt = sec.readValType(); if (!rt) return rt.takeError();
            el.elemType = *rt;
          } else {
            auto ek = sec.readByte(); if (!ek) return ek.takeError();
          }
        }
        auto ecnt = sec.readU32(); if (!ecnt) return ecnt.takeError();
        if (*ecnt > opts.maxVectorLen) return decodeErr(secStart, "too many elem entries");
        el.funcIndices.reserve(*ecnt);
        for (uint32_t j = 0; j < *ecnt; ++j) {
          if (!usesExprs) {
            auto fi = sec.readU32(); if (!fi) return fi.takeError();
            el.funcIndices.push_back(*fi);
          } else {
            std::vector<Insn> itemExpr;
            if (Error e = decodeExpr(sec, itemExpr, nullptr, nullptr, opts, totalInsns))
              return e;
            std::optional<uint32_t> f;
            for (const Insn &ins : itemExpr)
              if (ins.opcode == op::RefFunc)
                f = static_cast<uint32_t>(ins.imm);
            el.funcIndices.push_back(f);
          }
        }
        mod->elements.push_back(std::move(el));
      }
      break;
    }

    case 10: { // Code section
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt != mod->funcTypeIndices.size())
        return decodeErr(secStart, "code count does not match function section count");
      mod->functions.reserve(*cnt);
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto bodySize = sec.readU32();
        if (!bodySize) return bodySize.takeError();
        if (*bodySize > sec.remaining())
          return decodeErr(static_cast<uint32_t>(sec.pos), "function body exceeds section");
        uint32_t bodyStart = static_cast<uint32_t>(sec.pos);
        Reader br(bytes, sec.pos, sec.pos + *bodySize);
        sec.pos += *bodySize;

        FuncBody fn;
        fn.funcIdx = mod->importedFuncCount + i;
        fn.typeIdx = mod->funcTypeIndices[i];
        fn.fileOffset = bodyStart;
        fn.byteSize = *bodySize;

        auto localDecls = br.readU32();
        if (!localDecls) return localDecls.takeError();
        for (uint32_t d = 0; d < *localDecls; ++d) {
          auto lcnt = br.readU32(); if (!lcnt) return lcnt.takeError();
          auto lt = br.readValType(); if (!lt) return lt.takeError();
          if (fn.locals.size() + *lcnt > opts.maxLocalsPerFunc)
            return decodeErr(bodyStart, "too many locals in function");
          fn.locals.insert(fn.locals.end(), *lcnt, *lt);
        }
        if (Error e = decodeExpr(br, fn.insns, &fn.brTables, &fn.v128Imms,
                                 opts, totalInsns))
          return e;
        if (!br.atEnd())
          mod->warnings.push_back(
              formatv("trailing {0} bytes in function {1}", br.remaining(), fn.funcIdx).str());
        mod->functions.push_back(std::move(fn));
      }
      break;
    }

    case 11: { // Data section
      auto cnt = sec.readU32();
      if (!cnt) return cnt.takeError();
      if (*cnt > opts.maxVectorLen) return decodeErr(secStart, "too many data segments");
      mod->dataSegments.reserve(*cnt);
      for (uint32_t i = 0; i < *cnt; ++i) {
        auto flags = sec.readU32(); if (!flags) return flags.takeError();
        if (*flags > 2)
          return decodeErr(static_cast<uint32_t>(sec.pos), "unsupported data segment flags");
        DataSegment ds;
        ds.passive = (*flags == 1);
        if (*flags == 2) {
          auto mi = sec.readU32(); if (!mi) return mi.takeError();
          ds.memIdx = *mi;
        }
        if (!ds.passive) {
          if (Error e = decodeExpr(sec, ds.offset, nullptr, nullptr, opts, totalInsns))
            return e;
        }
        auto dlen = sec.readU32(); if (!dlen) return dlen.takeError();
        if (totalDataBytes + *dlen > opts.maxDataBytes)
          return decodeErr(static_cast<uint32_t>(sec.pos), "total data size exceeds limit");
        ds.fileOffset = static_cast<uint32_t>(sec.pos);
        auto raw = sec.readBytes(*dlen); if (!raw) return raw.takeError();
        ds.bytes.assign(raw->begin(), raw->end());
        totalDataBytes += *dlen;
        mod->dataSegments.push_back(std::move(ds));
      }
      break;
    }

    case 12: { // DataCount section
      auto dc = sec.readU32();
      if (!dc) return dc.takeError();
      mod->dataCount = *dc;
      break;
    }

    default:
      return decodeErr(secStart, formatv("unknown section id {0}", *secId).str());
    }
  }

  return mod;
}
