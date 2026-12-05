//===- WAT.cpp - WebAssembly Text (WAT) printer ---------------------------===//

#include "kraftwerk/Wasm/WAT.h"

#include "llvm/Support/Format.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <cstring>

using namespace kraftwerk::wasm;
using llvm::formatv;

llvm::StringRef kraftwerk::wasm::opcodeName(uint16_t opcode) {
  switch (opcode) {
  case 0x00: return "unreachable";
  case 0x01: return "nop";
  case 0x02: return "block";
  case 0x03: return "loop";
  case 0x04: return "if";
  case 0x05: return "else";
  case 0x0B: return "end";
  case 0x0C: return "br";
  case 0x0D: return "br_if";
  case 0x0E: return "br_table";
  case 0x0F: return "return";
  case 0x10: return "call";
  case 0x11: return "call_indirect";
  case 0x12: return "return_call";
  case 0x13: return "return_call_indirect";
  case 0x1A: return "drop";
  case 0x1B: return "select";
  case 0x1C: return "select";
  case 0x20: return "local.get";
  case 0x21: return "local.set";
  case 0x22: return "local.tee";
  case 0x23: return "global.get";
  case 0x24: return "global.set";
  case 0x25: return "table.get";
  case 0x26: return "table.set";
  case 0x28: return "i32.load";
  case 0x29: return "i64.load";
  case 0x2A: return "f32.load";
  case 0x2B: return "f64.load";
  case 0x2C: return "i32.load8_s";
  case 0x2D: return "i32.load8_u";
  case 0x2E: return "i32.load16_s";
  case 0x2F: return "i32.load16_u";
  case 0x30: return "i64.load8_s";
  case 0x31: return "i64.load8_u";
  case 0x32: return "i64.load16_s";
  case 0x33: return "i64.load16_u";
  case 0x34: return "i64.load32_s";
  case 0x35: return "i64.load32_u";
  case 0x36: return "i32.store";
  case 0x37: return "i64.store";
  case 0x38: return "f32.store";
  case 0x39: return "f64.store";
  case 0x3A: return "i32.store8";
  case 0x3B: return "i32.store16";
  case 0x3C: return "i64.store8";
  case 0x3D: return "i64.store16";
  case 0x3E: return "i64.store32";
  case 0x3F: return "memory.size";
  case 0x40: return "memory.grow";
  case 0x41: return "i32.const";
  case 0x42: return "i64.const";
  case 0x43: return "f32.const";
  case 0x44: return "f64.const";
  case 0x45: return "i32.eqz";
  case 0x46: return "i32.eq";
  case 0x47: return "i32.ne";
  case 0x48: return "i32.lt_s";
  case 0x49: return "i32.lt_u";
  case 0x4A: return "i32.gt_s";
  case 0x4B: return "i32.gt_u";
  case 0x4C: return "i32.le_s";
  case 0x4D: return "i32.le_u";
  case 0x4E: return "i32.ge_s";
  case 0x4F: return "i32.ge_u";
  case 0x50: return "i64.eqz";
  case 0x51: return "i64.eq";
  case 0x52: return "i64.ne";
  case 0x53: return "i64.lt_s";
  case 0x54: return "i64.lt_u";
  case 0x55: return "i64.gt_s";
  case 0x56: return "i64.gt_u";
  case 0x57: return "i64.le_s";
  case 0x58: return "i64.le_u";
  case 0x59: return "i64.ge_s";
  case 0x5A: return "i64.ge_u";
  case 0x5B: return "f32.eq";
  case 0x5C: return "f32.ne";
  case 0x5D: return "f32.lt";
  case 0x5E: return "f32.gt";
  case 0x5F: return "f32.le";
  case 0x60: return "f32.ge";
  case 0x61: return "f64.eq";
  case 0x62: return "f64.ne";
  case 0x63: return "f64.lt";
  case 0x64: return "f64.gt";
  case 0x65: return "f64.le";
  case 0x66: return "f64.ge";
  case 0x67: return "i32.clz";
  case 0x68: return "i32.ctz";
  case 0x69: return "i32.popcnt";
  case 0x6A: return "i32.add";
  case 0x6B: return "i32.sub";
  case 0x6C: return "i32.mul";
  case 0x6D: return "i32.div_s";
  case 0x6E: return "i32.div_u";
  case 0x6F: return "i32.rem_s";
  case 0x70: return "i32.rem_u";
  case 0x71: return "i32.and";
  case 0x72: return "i32.or";
  case 0x73: return "i32.xor";
  case 0x74: return "i32.shl";
  case 0x75: return "i32.shr_s";
  case 0x76: return "i32.shr_u";
  case 0x77: return "i32.rotl";
  case 0x78: return "i32.rotr";
  case 0x79: return "i64.clz";
  case 0x7A: return "i64.ctz";
  case 0x7B: return "i64.popcnt";
  case 0x7C: return "i64.add";
  case 0x7D: return "i64.sub";
  case 0x7E: return "i64.mul";
  case 0x7F: return "i64.div_s";
  case 0x80: return "i64.div_u";
  case 0x81: return "i64.rem_s";
  case 0x82: return "i64.rem_u";
  case 0x83: return "i64.and";
  case 0x84: return "i64.or";
  case 0x85: return "i64.xor";
  case 0x86: return "i64.shl";
  case 0x87: return "i64.shr_s";
  case 0x88: return "i64.shr_u";
  case 0x89: return "i64.rotl";
  case 0x8A: return "i64.rotr";
  case 0x8B: return "f32.abs";
  case 0x8C: return "f32.neg";
  case 0x8D: return "f32.ceil";
  case 0x8E: return "f32.floor";
  case 0x8F: return "f32.trunc";
  case 0x90: return "f32.nearest";
  case 0x91: return "f32.sqrt";
  case 0x92: return "f32.add";
  case 0x93: return "f32.sub";
  case 0x94: return "f32.mul";
  case 0x95: return "f32.div";
  case 0x96: return "f32.min";
  case 0x97: return "f32.max";
  case 0x98: return "f32.copysign";
  case 0x99: return "f64.abs";
  case 0x9A: return "f64.neg";
  case 0x9B: return "f64.ceil";
  case 0x9C: return "f64.floor";
  case 0x9D: return "f64.trunc";
  case 0x9E: return "f64.nearest";
  case 0x9F: return "f64.sqrt";
  case 0xA0: return "f64.add";
  case 0xA1: return "f64.sub";
  case 0xA2: return "f64.mul";
  case 0xA3: return "f64.div";
  case 0xA4: return "f64.min";
  case 0xA5: return "f64.max";
  case 0xA6: return "f64.copysign";
  case 0xA7: return "i32.wrap_i64";
  case 0xA8: return "i32.trunc_f32_s";
  case 0xA9: return "i32.trunc_f32_u";
  case 0xAA: return "i32.trunc_f64_s";
  case 0xAB: return "i32.trunc_f64_u";
  case 0xAC: return "i64.extend_i32_s";
  case 0xAD: return "i64.extend_i32_u";
  case 0xAE: return "i64.trunc_f32_s";
  case 0xAF: return "i64.trunc_f32_u";
  case 0xB0: return "i64.trunc_f64_s";
  case 0xB1: return "i64.trunc_f64_u";
  case 0xB2: return "f32.convert_i32_s";
  case 0xB3: return "f32.convert_i32_u";
  case 0xB4: return "f32.convert_i64_s";
  case 0xB5: return "f32.convert_i64_u";
  case 0xB6: return "f32.demote_f64";
  case 0xB7: return "f64.convert_i32_s";
  case 0xB8: return "f64.convert_i32_u";
  case 0xB9: return "f64.convert_i64_s";
  case 0xBA: return "f64.convert_i64_u";
  case 0xBB: return "f64.promote_f32";
  case 0xBC: return "i32.reinterpret_f32";
  case 0xBD: return "i64.reinterpret_f64";
  case 0xBE: return "f32.reinterpret_i32";
  case 0xBF: return "f64.reinterpret_i64";
  case 0xC0: return "i32.extend8_s";
  case 0xC1: return "i32.extend16_s";
  case 0xC2: return "i64.extend8_s";
  case 0xC3: return "i64.extend16_s";
  case 0xC4: return "i64.extend32_s";
  case 0xD0: return "ref.null";
  case 0xD1: return "ref.is_null";
  case 0xD2: return "ref.func";
  case 0xFC00: return "i32.trunc_sat_f32_s";
  case 0xFC01: return "i32.trunc_sat_f32_u";
  case 0xFC02: return "i32.trunc_sat_f64_s";
  case 0xFC03: return "i32.trunc_sat_f64_u";
  case 0xFC04: return "i64.trunc_sat_f32_s";
  case 0xFC05: return "i64.trunc_sat_f32_u";
  case 0xFC06: return "i64.trunc_sat_f64_s";
  case 0xFC07: return "i64.trunc_sat_f64_u";
  case 0xFC08: return "memory.init";
  case 0xFC09: return "data.drop";
  case 0xFC0A: return "memory.copy";
  case 0xFC0B: return "memory.fill";
  case 0xFC0C: return "table.init";
  case 0xFC0D: return "elem.drop";
  case 0xFC0E: return "table.copy";
  case 0xFC0F: return "table.grow";
  case 0xFC10: return "table.size";
  case 0xFC11: return "table.fill";
  // Common SIMD names
  case 0xFD00: return "v128.load";
  case 0xFD01: return "v128.load8x8_s";
  case 0xFD02: return "v128.load8x8_u";
  case 0xFD03: return "v128.load16x4_s";
  case 0xFD04: return "v128.load16x4_u";
  case 0xFD05: return "v128.load32x2_s";
  case 0xFD06: return "v128.load32x2_u";
  case 0xFD07: return "v128.load8_splat";
  case 0xFD08: return "v128.load16_splat";
  case 0xFD09: return "v128.load32_splat";
  case 0xFD0A: return "v128.load64_splat";
  case 0xFD0B: return "v128.store";
  case 0xFD0C: return "v128.const";
  case 0xFD0D: return "i8x16.shuffle";
  case 0xFD0E: return "i8x16.swizzle";
  case 0xFD0F: return "i8x16.splat";
  case 0xFD10: return "i16x8.splat";
  case 0xFD11: return "i32x4.splat";
  case 0xFD12: return "i64x2.splat";
  case 0xFD13: return "f32x4.splat";
  case 0xFD14: return "f64x2.splat";
  case 0xFD15: return "i8x16.extract_lane_s";
  case 0xFD16: return "i8x16.extract_lane_u";
  case 0xFD17: return "i8x16.replace_lane";
  case 0xFD18: return "i16x8.extract_lane_s";
  case 0xFD19: return "i16x8.extract_lane_u";
  case 0xFD1A: return "i16x8.replace_lane";
  case 0xFD1B: return "i32x4.extract_lane";
  case 0xFD1C: return "i32x4.replace_lane";
  case 0xFD1D: return "i64x2.extract_lane";
  case 0xFD1E: return "i64x2.replace_lane";
  case 0xFD1F: return "f32x4.extract_lane";
  case 0xFD20: return "f32x4.replace_lane";
  case 0xFD21: return "f64x2.extract_lane";
  case 0xFD22: return "f64x2.replace_lane";
  case 0xFD4D: return "v128.not";
  case 0xFD4E: return "v128.and";
  case 0xFD4F: return "v128.andnot";
  case 0xFD50: return "v128.or";
  case 0xFD51: return "v128.xor";
  case 0xFD52: return "v128.bitselect";
  case 0xFD53: return "v128.any_true";
  case 0xFD6E: return "i8x16.add";
  case 0xFD71: return "i8x16.sub";
  case 0xFD8E: return "i16x8.add";
  case 0xFD91: return "i16x8.sub";
  case 0xFD95: return "i16x8.mul";
  case 0xFDAE: return "i32x4.add";
  case 0xFDB1: return "i32x4.sub";
  case 0xFDB5: return "i32x4.mul";
  case 0xFDCE: return "i64x2.add";
  case 0xFDD1: return "i64x2.sub";
  case 0xFDD5: return "i64x2.mul";
  case 0xFDE4: return "f32x4.add";
  case 0xFDE5: return "f32x4.sub";
  case 0xFDE6: return "f32x4.mul";
  case 0xFDE7: return "f32x4.div";
  case 0xFDF0: return "f64x2.add";
  case 0xFDF1: return "f64x2.sub";
  case 0xFDF2: return "f64x2.mul";
  case 0xFDF3: return "f64x2.div";
  default:
    return "";
  }
}

namespace {

std::string resolveFuncName(const Module &mod, uint32_t idx,
                            const WATPrintOptions &opts) {
  if (opts.funcNames) {
    auto it = opts.funcNames->find(idx);
    if (it != opts.funcNames->end() && !it->second.empty())
      return it->second;
  }
  return mod.funcDisplayName(idx);
}

std::string resolveGlobalName(const Module &mod, uint32_t idx,
                              const WATPrintOptions &opts) {
  if (opts.globalNames) {
    auto it = opts.globalNames->find(idx);
    if (it != opts.globalNames->end() && !it->second.empty())
      return it->second;
  }
  return mod.globalDisplayName(idx);
}

void printBlockType(llvm::raw_ostream &os, const Module &mod, int64_t bt) {
  if (bt == -64)
    return;
  if (bt < 0) {
    ValType vt = static_cast<ValType>(bt & 0x7F);
    os << " (result " << valTypeName(vt) << ")";
    return;
  }
  uint32_t tidx = static_cast<uint32_t>(bt);
  os << " (type " << tidx << ")";
  if (tidx < mod.types.size()) {
    const FuncType &ft = mod.types[tidx];
    for (ValType p : ft.params) os << " (param " << valTypeName(p) << ")";
    for (ValType r : ft.results) os << " (result " << valTypeName(r) << ")";
  }
}

void printMemArg(llvm::raw_ostream &os, const Insn &ins, uint32_t naturalAlign) {
  if (ins.memIdx() != 0)
    os << " " << ins.memIdx();
  if (ins.imm != 0)
    os << " offset=" << static_cast<uint64_t>(ins.imm);
  uint32_t align = ins.memAlign();
  if (align != naturalAlign && align < 30)
    os << " align=" << (1u << align);
}

uint32_t naturalLog2Align(uint16_t opcode) {
  switch (opcode) {
  case op::I32Load8S: case op::I32Load8U: case op::I64Load8S: case op::I64Load8U:
  case op::I32Store8: case op::I64Store8:
    return 0;
  case op::I32Load16S: case op::I32Load16U: case op::I64Load16S: case op::I64Load16U:
  case op::I32Store16: case op::I64Store16:
    return 1;
  case op::I32Load: case op::F32Load: case op::I64Load32S: case op::I64Load32U:
  case op::I32Store: case op::F32Store: case op::I64Store32:
    return 2;
  case op::I64Load: case op::F64Load: case op::I64Store: case op::F64Store:
    return 3;
  default:
    return 4; // v128
  }
}

void printInsn(llvm::raw_ostream &os, const Module &mod, const FuncBody *fn,
               const Insn &ins, const WATPrintOptions &opts) {
  llvm::StringRef mn = opcodeName(ins.opcode);
  if (!mn.empty())
    os << mn;
  else
    os << formatv("op_0x{0:x}", ins.opcode);

  switch (ins.opcode) {
  case op::Block:
  case op::Loop:
  case op::If:
    printBlockType(os, mod, ins.imm);
    break;
  case op::Br:
  case op::BrIf:
  case op::MemorySize:
  case op::MemoryGrow:
  case op::TableGet:
  case op::TableSet:
  case op::DataDrop:
  case op::ElemDrop:
  case op::TableGrow:
  case op::TableSize:
  case op::TableFill:
    if (ins.opcode == op::MemorySize || ins.opcode == op::MemoryGrow) {
      if (ins.imm != 0) os << " " << ins.imm;
    } else {
      os << " " << ins.imm;
    }
    break;
  case op::BrTable:
    if (fn && static_cast<size_t>(ins.imm) < fn->brTables.size()) {
      const auto &bt = fn->brTables[ins.imm];
      for (uint32_t t : bt.targets)
        os << " " << t;
      os << " " << bt.defaultTarget;
    }
    break;
  case op::Call:
  case op::ReturnCall:
  case op::RefFunc:
    os << " $" << resolveFuncName(mod, static_cast<uint32_t>(ins.imm), opts)
       << " (; " << ins.imm << " ;)";
    break;
  case op::CallIndirect:
  case op::ReturnCallIndirect:
    if (ins.imm2 != 0)
      os << " " << ins.imm2;
    os << " (type " << ins.imm << ")";
    if (static_cast<size_t>(ins.imm) < mod.types.size())
      os << " (; " << mod.types[ins.imm].format() << " ;)";
    break;
  case op::LocalGet:
  case op::LocalSet:
  case op::LocalTee:
    os << " " << ins.imm;
    if (fn) {
      std::string ln = mod.localDisplayName(fn->funcIdx, static_cast<uint32_t>(ins.imm));
      if (!ln.empty() && ln[0] != 'p' && ln[0] != 'l')
        os << " (; $" << ln << " ;)";
    }
    break;
  case op::GlobalGet:
  case op::GlobalSet:
    os << " $" << resolveGlobalName(mod, static_cast<uint32_t>(ins.imm), opts)
       << " (; " << ins.imm << " ;)";
    break;
  case op::I32Const:
    os << " " << static_cast<int32_t>(ins.imm);
    break;
  case op::I64Const:
    os << " " << ins.imm;
    break;
  case op::F32Const: {
    float f = 0;
    uint32_t bits = static_cast<uint32_t>(ins.imm);
    std::memcpy(&f, &bits, 4);
    if (std::isnan(f))
      os << formatv(" nan:0x{0:x}", bits & 0x7FFFFFu);
    else
      os << " " << llvm::format("%g", static_cast<double>(f));
    break;
  }
  case op::F64Const: {
    double d = 0;
    uint64_t bits = static_cast<uint64_t>(ins.imm);
    std::memcpy(&d, &bits, 8);
    if (std::isnan(d))
      os << formatv(" nan:0x{0:x}", bits & 0x000FFFFFFFFFFFFFull);
    else
      os << " " << llvm::format("%g", d);
    break;
  }
  case op::RefNull:
    os << " " << (static_cast<ValType>(ins.imm) == ValType::ExternRef ? "extern" : "func");
    break;
  case op::SelectT:
    os << " (result " << valTypeName(static_cast<ValType>(ins.imm)) << ")";
    break;
  case op::MemoryInit:
  case op::TableInit:
  case op::MemoryCopy:
  case op::TableCopy:
    os << " " << ins.imm << " " << ins.imm2;
    break;
  case op::I32Load: case op::I64Load: case op::F32Load: case op::F64Load:
  case op::I32Load8S: case op::I32Load8U: case op::I32Load16S: case op::I32Load16U:
  case op::I64Load8S: case op::I64Load8U: case op::I64Load16S: case op::I64Load16U:
  case op::I64Load32S: case op::I64Load32U:
  case op::I32Store: case op::I64Store: case op::F32Store: case op::F64Store:
  case op::I32Store8: case op::I32Store16:
  case op::I64Store8: case op::I64Store16: case op::I64Store32:
    printMemArg(os, ins, naturalLog2Align(ins.opcode));
    break;
  default:
    if ((ins.opcode & 0xFF00) == op::PrefixFD) {
      uint8_t sub = static_cast<uint8_t>(ins.opcode & 0xFF);
      if (sub <= 0x0B || sub == 0x5C || sub == 0x5D)
        printMemArg(os, ins, 4);
      else if (sub >= 0x54 && sub <= 0x5B) {
        printMemArg(os, ins, 0);
        os << " " << static_cast<unsigned>(ins.laneIdx());
      } else if ((sub == 0x0C || sub == 0x0D) && fn &&
                 static_cast<size_t>(ins.imm) < fn->v128Imms.size()) {
        if (sub == 0x0C) os << " i8x16";
        for (uint8_t b : fn->v128Imms[ins.imm])
          os << " " << static_cast<unsigned>(b);
      } else if (sub >= 0x15 && sub <= 0x22) {
        os << " " << ins.imm;
      }
    }
    break;
  }
}

void printExprInline(llvm::raw_ostream &os, const Module &mod,
                     llvm::ArrayRef<Insn> expr, const WATPrintOptions &opts) {
  bool first = true;
  for (const Insn &ins : expr) {
    if (ins.opcode == op::End)
      continue;
    if (!first) os << " ";
    first = false;
    os << "(";
    printInsn(os, mod, nullptr, ins, opts);
    os << ")";
  }
}

} // namespace

WATOutput kraftwerk::wasm::printFunctionWAT(const Module &mod, uint32_t funcIdx,
                                            const WATPrintOptions &opts) {
  WATOutput out;
  llvm::raw_string_ostream os(out.text);
  auto emitLine = [&](uint32_t off, llvm::StringRef line) {
    if (opts.showOffsets && off)
      os << formatv("{0:x-6}  ", off);
    os << line;
    if (opts.comments && off) {
      auto cit = opts.comments->find(off);
      if (cit != opts.comments->end() && !cit->second.empty())
        os << "  ;; " << cit->second;
    }
    os << "\n";
    out.lineOffsets.push_back(off);
  };

  const FuncBody *fn = mod.funcBody(funcIdx);
  const FuncType *ft = mod.funcType(funcIdx);
  if (!fn || !ft) {
    emitLine(0, "(; imported or invalid function ;)");
    return out;
  }

  std::string hdr;
  llvm::raw_string_ostream hos(hdr);
  hos << "(func $" << resolveFuncName(mod, funcIdx, opts) << " (type " << fn->typeIdx << ")";
  for (size_t i = 0; i < ft->params.size(); ++i)
    hos << " (param $" << mod.localDisplayName(funcIdx, i) << " " << valTypeName(ft->params[i]) << ")";
  for (ValType r : ft->results)
    hos << " (result " << valTypeName(r) << ")";
  emitLine(fn->fileOffset, hos.str());

  if (!fn->locals.empty()) {
    std::string locLine = "  (local";
    for (ValType lt : fn->locals) {
      locLine += " ";
      locLine += valTypeName(lt);
    }
    locLine += ")";
    emitLine(fn->fileOffset, locLine);
  }

  unsigned indent = 1;
  for (size_t i = 0; i < fn->insns.size(); ++i) {
    const Insn &ins = fn->insns[i];
    // Final function-closing `end` prints as `)`.
    if (i + 1 == fn->insns.size() && ins.opcode == op::End && indent == 1) {
      emitLine(ins.offset, ")");
      break;
    }
    if ((ins.opcode == op::End || ins.opcode == op::Else) && indent > 1)
      --indent;
    std::string line(indent * 2, ' ');
    llvm::raw_string_ostream los(line);
    printInsn(los, mod, fn, ins, opts);
    emitLine(ins.offset, los.str());
    if (ins.opcode == op::Block || ins.opcode == op::Loop ||
        ins.opcode == op::If || ins.opcode == op::Else)
      ++indent;
  }
  return out;
}

std::string kraftwerk::wasm::printModuleWAT(const Module &mod,
                                            const WATPrintOptions &opts) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "(module";
  if (!mod.names.moduleName.empty())
    os << " $" << mod.names.moduleName;
  os << "\n";

  for (size_t i = 0; i < mod.types.size(); ++i) {
    os << "  (type (;" << i << ";) (func";
    for (ValType p : mod.types[i].params) os << " (param " << valTypeName(p) << ")";
    for (ValType r : mod.types[i].results) os << " (result " << valTypeName(r) << ")";
    os << "))\n";
  }
  for (const Import &imp : mod.imports) {
    os << "  (import \"" << imp.module << "\" \"" << imp.name << "\" ";
    switch (imp.kind) {
    case ExternKind::Func:
      os << "(func (type " << imp.typeIdx << "))";
      break;
    case ExternKind::Table:
      os << "(table " << imp.limits.min;
      if (imp.limits.hasMax) os << " " << imp.limits.max;
      os << " " << valTypeName(imp.elemType) << ")";
      break;
    case ExternKind::Memory:
      os << "(memory " << imp.limits.min;
      if (imp.limits.hasMax) os << " " << imp.limits.max;
      os << ")";
      break;
    case ExternKind::Global:
      os << "(global ";
      if (imp.globalMutable) os << "(mut " << valTypeName(imp.globalType) << ")";
      else os << valTypeName(imp.globalType);
      os << ")";
      break;
    }
    os << ")\n";
  }
  for (size_t i = 0; i < mod.tables.size(); ++i) {
    os << "  (table (;" << (mod.importedTableCount + i) << ";) "
       << mod.tables[i].limits.min;
    if (mod.tables[i].limits.hasMax) os << " " << mod.tables[i].limits.max;
    os << " " << valTypeName(mod.tables[i].elemType) << ")\n";
  }
  for (size_t i = 0; i < mod.memories.size(); ++i) {
    os << "  (memory (;" << (mod.importedMemoryCount + i) << ";) "
       << mod.memories[i].limits.min;
    if (mod.memories[i].limits.hasMax) os << " " << mod.memories[i].limits.max;
    os << ")\n";
  }
  for (size_t i = 0; i < mod.globals.size(); ++i) {
    uint32_t gidx = mod.importedGlobalCount + static_cast<uint32_t>(i);
    const Global &g = mod.globals[i];
    os << "  (global $" << resolveGlobalName(mod, gidx, opts) << " (;" << gidx << ";) ";
    if (g.isMutable) os << "(mut " << valTypeName(g.type) << ") ";
    else os << valTypeName(g.type) << " ";
    printExprInline(os, mod, g.init, opts);
    os << ")\n";
  }
  for (const Export &ex : mod.exports) {
    const char *k = ex.kind == ExternKind::Func ? "func"
                    : ex.kind == ExternKind::Table ? "table"
                    : ex.kind == ExternKind::Memory ? "memory"
                                                    : "global";
    os << "  (export \"" << ex.name << "\" (" << k << " " << ex.index << "))\n";
  }
  if (mod.startFunc)
    os << "  (start " << *mod.startFunc << ")\n";

  for (const FuncBody &fn : mod.functions) {
    WATOutput fwat = printFunctionWAT(mod, fn.funcIdx, opts);
    llvm::StringRef rem(fwat.text);
    while (!rem.empty()) {
      auto [line, rest] = rem.split('\n');
      os << "  " << line << "\n";
      rem = rest;
    }
  }

  for (size_t i = 0; i < mod.dataSegments.size(); ++i) {
    const DataSegment &ds = mod.dataSegments[i];
    os << "  (data (;" << i << ";) ";
    if (!ds.passive) {
      printExprInline(os, mod, ds.offset, opts);
      os << " ";
    }
    os << "\"" << ds.bytes.size() << " bytes\")\n";
  }
  os << ")\n";
  return out;
}

std::string kraftwerk::wasm::printSectionsSummary(const Module &mod) {
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "WebAssembly module (version " << mod.version << ", " << mod.fileSize << " bytes)\n";
  os << "  types:     " << mod.types.size() << "\n";
  os << "  imports:   " << mod.imports.size()
     << " (funcs=" << mod.importedFuncCount
     << ", tables=" << mod.importedTableCount
     << ", memories=" << mod.importedMemoryCount
     << ", globals=" << mod.importedGlobalCount << ")\n";
  os << "  functions: " << mod.functions.size() << " defined ("
     << mod.totalFuncCount() << " total)\n";
  os << "  tables:    " << mod.tables.size() << "\n";
  os << "  memories:  " << mod.memories.size() << "\n";
  os << "  globals:   " << mod.globals.size() << "\n";
  os << "  exports:   " << mod.exports.size() << "\n";
  if (mod.startFunc)
    os << "  start:     func " << *mod.startFunc << " (" << mod.funcDisplayName(*mod.startFunc) << ")\n";
  os << "  elements:  " << mod.elements.size() << "\n";
  uint64_t totalData = 0;
  for (const auto &d : mod.dataSegments) totalData += d.bytes.size();
  os << "  data:      " << mod.dataSegments.size() << " segments (" << totalData << " bytes)\n";
  if (!mod.customSections.empty()) {
    os << "  custom:    ";
    for (size_t i = 0; i < mod.customSections.size(); ++i) {
      if (i) os << ", ";
      os << mod.customSections[i].name << " (" << mod.customSections[i].bytes.size() << "B)";
    }
    os << "\n";
  }
  if (auto sp = mod.findStackPointerGlobal())
    os << "  stack ptr: global " << *sp << " (" << mod.globalDisplayName(*sp) << ")\n";
  return out;
}
