//===- VMDevirt.cpp - WebAssembly VM devirtualization ---------------------===//

#include "kraftwerk/Target/Wasm/VMDevirt.h"
#include "kraftwerk/Dialect/VM/VMDialect.h"
#include "kraftwerk/Dialect/Wasm/WasmDialect.h"
#include "kraftwerk/Dialect/Wasm/WasmOps.h"
#include "kraftwerk/Target/Wasm/LiftWasm.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <vector>

using namespace mlir;
using namespace kraftwerk::wasm;
using namespace kraftwerk::wasmir;

namespace {

static constexpr uint32_t kPageSize = 65536;

uint32_t clz32(uint32_t x) { return x == 0 ? 32 : static_cast<uint32_t>(__builtin_clz(x)); }
uint32_t ctz32(uint32_t x) { return x == 0 ? 32 : static_cast<uint32_t>(__builtin_ctz(x)); }
uint32_t pop32(uint32_t x) { return static_cast<uint32_t>(__builtin_popcount(x)); }
uint64_t clz64(uint64_t x) { return x == 0 ? 64 : static_cast<uint64_t>(__builtin_clzll(x)); }
uint64_t ctz64(uint64_t x) { return x == 0 ? 64 : static_cast<uint64_t>(__builtin_ctzll(x)); }
uint64_t pop64(uint64_t x) { return static_cast<uint64_t>(__builtin_popcountll(x)); }

uint32_t rotl32(uint32_t x, uint32_t r) { r &= 31u; return r ? (x << r) | (x >> (32u - r)) : x; }
uint32_t rotr32(uint32_t x, uint32_t r) { r &= 31u; return r ? (x >> r) | (x << (32u - r)) : x; }
uint64_t rotl64(uint64_t x, uint64_t r) { r &= 63u; return r ? (x << r) | (x >> (64u - r)) : x; }
uint64_t rotr64(uint64_t x, uint64_t r) { r &= 63u; return r ? (x >> r) | (x << (64u - r)) : x; }

Type mlirTypeOf(OpBuilder &b, ValType vt) {
  switch (vt) {
  case ValType::I32: return b.getI32Type();
  case ValType::I64: return b.getI64Type();
  case ValType::F32: return b.getF32Type();
  case ValType::F64: return b.getF64Type();
  default: return Type();
  }
}

struct SymVal {
  ValType type = ValType::I32;
  bool concrete = true;
  uint64_t raw = 0;
  Value val;
  /// When concrete and derived from a read-only / initial data segment byte,
  /// records the linear-memory address of the fetched bytecode byte.
  std::optional<uint64_t> dataOrigin;

  static SymVal makeI32(uint32_t v, std::optional<uint64_t> orig = std::nullopt) {
    return {ValType::I32, true, v, {}, orig};
  }
  static SymVal makeI64(uint64_t v, std::optional<uint64_t> orig = std::nullopt) {
    return {ValType::I64, true, v, {}, orig};
  }
  static SymVal makeF32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return {ValType::F32, true, u, {}, std::nullopt};
  }
  static SymVal makeF64(double d) {
    uint64_t u = 0;
    std::memcpy(&u, &d, 8);
    return {ValType::F64, true, u, {}, std::nullopt};
  }
  static SymVal makeZero(ValType t) { return {t, true, 0, {}, std::nullopt}; }
  static SymVal makeSym(ValType t, Value v) { return {t, false, 0, v, std::nullopt}; }

  uint32_t u32() const { return static_cast<uint32_t>(raw); }
  int32_t s32() const { return static_cast<int32_t>(static_cast<uint32_t>(raw)); }
  uint64_t u64() const { return raw; }
  int64_t s64() const { return static_cast<int64_t>(raw); }
  float f32() const { float f = 0; uint32_t u = u32(); std::memcpy(&f, &u, 4); return f; }
  double f64() const { double d = 0; std::memcpy(&d, &raw, 8); return d; }

  Value materialize(OpBuilder &b, Location loc) const {
    if (!concrete)
      return val;
    switch (type) {
    case ValType::I32:
      return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(s32()));
    case ValType::I64:
      return arith::ConstantOp::create(b, loc, b.getI64IntegerAttr(s64()));
    case ValType::F32:
      return arith::ConstantOp::create(b, loc, b.getF32FloatAttr(f32()));
    case ValType::F64:
      return arith::ConstantOp::create(b, loc, b.getF64FloatAttr(f64()));
    default:
      return arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
    }
  }
};

std::optional<uint64_t> mergeOrigin(const SymVal &a, const SymVal &b) {
  if (a.dataOrigin) return a.dataOrigin;
  return b.dataOrigin;
}

struct SymSlot {
  uint32_t width = 0; // bytes: 1, 2, 4, 8
  ValType type = ValType::I32;
  Value val;
};

struct BlockTarget {
  uint32_t elsePc = UINT32_MAX;
  uint32_t endPc = UINT32_MAX;
};

struct FuncControlMap {
  std::vector<BlockTarget> targets;
};

FuncControlMap buildControlMap(const FuncBody &fn) {
  FuncControlMap cm;
  cm.targets.resize(fn.insns.size());
  std::vector<uint32_t> stack;
  for (uint32_t i = 0; i < fn.insns.size(); ++i) {
    uint32_t op = fn.insns[i].opcode;
    if (op == op::Block || op == op::Loop || op == op::If) {
      stack.push_back(i);
    } else if (op == op::Else) {
      if (!stack.empty())
        cm.targets[stack.back()].elsePc = i;
    } else if (op == op::End) {
      if (!stack.empty()) {
        uint32_t open = stack.back();
        stack.pop_back();
        cm.targets[open].endPc = i;
        if (cm.targets[open].elsePc != UINT32_MAX)
          cm.targets[cm.targets[open].elsePc].endPc = i;
      }
    }
  }
  return cm;
}

void blockArity(const Module &mod, int64_t bt, uint32_t &params, uint32_t &results) {
  params = 0;
  results = 0;
  if (bt == -64) return;
  if (bt < 0) { results = 1; return; }
  uint32_t tidx = static_cast<uint32_t>(bt);
  if (tidx < mod.types.size()) {
    params = static_cast<uint32_t>(mod.types[tidx].params.size());
    results = static_cast<uint32_t>(mod.types[tidx].results.size());
  }
}

struct Label {
  bool isLoop = false;
  uint32_t targetPc = 0;
  uint32_t endPc = 0;
  size_t stackHeight = 0;
  uint32_t arity = 0;
};

struct CallFrame {
  uint32_t funcIdx = 0;
  uint32_t pc = 0;
  std::vector<SymVal> locals;
  std::vector<SymVal> vstack;
  std::vector<Label> labels;
  bool hasLoop() const {
    for (const auto &l : labels)
      if (l.isLoop) return true;
    return false;
  }
};

struct EvalState {
  std::map<uint32_t, std::array<uint8_t, kPageSize>> pages;
  std::map<uint64_t, SymSlot> symMem;
  std::set<uint64_t> dirtyAddrs;
  uint32_t memPages = 1;
  std::vector<SymVal> globals;
  std::vector<CallFrame> frames;

  bool enteredVm = false;
  uint32_t vmInterpFunc = 0;
  uint64_t vmBytecodeAddr = 0;
  uint64_t vmInsns = 0;
  std::optional<uint64_t> lastCondVip;

  uint8_t readByte(uint64_t addr) const {
    uint32_t p = static_cast<uint32_t>(addr / kPageSize);
    auto it = pages.find(p);
    if (it == pages.end()) return 0;
    return it->second[addr % kPageSize];
  }

  void writeByte(uint64_t addr, uint8_t b) {
    uint32_t p = static_cast<uint32_t>(addr / kPageSize);
    auto it = pages.find(p);
    if (it == pages.end()) {
      auto &arr = pages[p];
      arr.fill(0);
      arr[addr % kPageSize] = b;
    } else {
      it->second[addr % kPageSize] = b;
    }
  }

  void clearSymOverlap(uint64_t addr, uint32_t width) {
    if (symMem.empty()) return;
    uint64_t end = addr + width;
    auto it = symMem.lower_bound(addr > 8 ? addr - 8 : 0);
    while (it != symMem.end() && it->first < end) {
      if (it->first + it->second.width > addr)
        it = symMem.erase(it);
      else
        ++it;
    }
  }

  bool hasSymOverlap(uint64_t addr, uint32_t width) const {
    if (symMem.empty()) return false;
    uint64_t end = addr + width;
    auto it = symMem.lower_bound(addr > 8 ? addr - 8 : 0);
    while (it != symMem.end() && it->first < end) {
      if (it->first + it->second.width > addr)
        return true;
      ++it;
    }
    return false;
  }
};

struct Devirtualizer {
  const Module &mod;
  uint32_t rootFuncIdx;
  const VMDevirtOptions &opts;
  func::FuncOp newFn;
  Value memArg;
  Location loc;

  std::map<uint32_t, FuncControlMap> ctrlMaps;
  std::vector<std::vector<std::optional<uint32_t>>> tables;
  std::vector<std::pair<uint64_t, uint64_t>> initDataRanges;

  uint64_t totalSteps = 0;
  unsigned totalForks = 0;
  uint64_t totalVmInsns = 0;
  bool anyEnteredVm = false;
  uint32_t vmInterpFunc = 0;
  uint64_t vmBytecodeAddr = 0;
  bool aborted = false;
  std::string abortReason;

  Devirtualizer(const Module &m, uint32_t rootIdx, const VMDevirtOptions &o,
                func::FuncOp fn, Value mem, Location l)
      : mod(m), rootFuncIdx(rootIdx), opts(o), newFn(fn), memArg(mem), loc(l) {
    // Initialize tables.
    tables.resize(mod.totalTableCount());
    for (uint32_t ti = 0; ti < mod.totalTableCount(); ++ti) {
      uint64_t sz = (ti < mod.importedTableCount)
                        ? mod.imports[mod.importTableIndices[ti]].limits.min
                        : mod.tables[ti - mod.importedTableCount].limits.min;
      tables[ti].assign(static_cast<size_t>(std::min<uint64_t>(sz, 65536)), std::nullopt);
    }
    for (const ElemSegment &el : mod.elements) {
      if (el.mode != ElemSegment::Mode::Active || el.tableIdx >= tables.size())
        continue;
      auto base = mod.evalConstU64(el.offset);
      if (!base) continue;
      auto &tbl = tables[el.tableIdx];
      if (*base + el.funcIndices.size() > tbl.size() &&
          *base + el.funcIndices.size() <= 65536)
        tbl.resize(static_cast<size_t>(*base + el.funcIndices.size()), std::nullopt);
      for (size_t i = 0; i < el.funcIndices.size() && *base + i < tbl.size(); ++i)
        tbl[static_cast<size_t>(*base + i)] = el.funcIndices[i];
    }
  }

  const FuncControlMap &getControlMap(uint32_t funcIdx) {
    auto it = ctrlMaps.find(funcIdx);
    if (it != ctrlMaps.end()) return it->second;
    const FuncBody *fb = mod.funcBody(funcIdx);
    return ctrlMaps.emplace(funcIdx, buildControlMap(*fb)).first->second;
  }

  bool isInitDataAddr(uint64_t addr, const EvalState &st) const {
    if (st.dirtyAddrs.count(addr)) return false;
    for (auto [lo, hi] : initDataRanges)
      if (addr >= lo && addr < hi) return true;
    return false;
  }

  void fail(llvm::StringRef msg) {
    if (!aborted) {
      aborted = true;
      abortReason = msg.str();
    }
  }

  void recordVmDispatch(OpBuilder &b, EvalState &st, uint32_t interpFunc,
                        uint64_t vip, uint64_t opcode, uint64_t handler,
                        uint64_t dispatchOff) {
    if (!st.enteredVm) {
      st.enteredVm = true;
      st.vmInterpFunc = interpFunc;
      st.vmBytecodeAddr = vip;
      kraftwerk::vm::EnterOp::create(b, loc, b.getI64IntegerAttr(interpFunc),
                                     b.getI64IntegerAttr(vip));
      if (!anyEnteredVm) {
        anyEnteredVm = true;
        vmInterpFunc = interpFunc;
        vmBytecodeAddr = vip;
      }
    }
    kraftwerk::vm::InsnOp::create(
        b, loc, b.getI64IntegerAttr(vip), b.getI64IntegerAttr(opcode),
        b.getI64IntegerAttr(handler), b.getI64IntegerAttr(dispatchOff));
    st.vmInsns++;
    totalVmInsns++;
  }

  bool pushCallFrame(EvalState &st, uint32_t calleeIdx,
                     llvm::ArrayRef<SymVal> args) {
    if (st.frames.size() >= opts.maxCallDepth) {
      fail("call depth exceeded");
      return false;
    }
    const FuncBody *fb = mod.funcBody(calleeIdx);
    const FuncType *ft = mod.funcType(calleeIdx);
    if (!fb || !ft) {
      fail("call to imported or invalid function");
      return false;
    }
    if (args.size() != ft->params.size()) {
      fail("argument count mismatch");
      return false;
    }
    CallFrame cf;
    cf.funcIdx = calleeIdx;
    cf.pc = 0;
    cf.locals.assign(args.begin(), args.end());
    for (ValType lt : fb->locals)
      cf.locals.push_back(SymVal::makeZero(lt));
    uint32_t endPc = fb->insns.empty() ? 0 : static_cast<uint32_t>(fb->insns.size() - 1);
    cf.labels.push_back(Label{false, endPc, endPc, 0,
                              static_cast<uint32_t>(ft->results.size())});
    st.frames.push_back(std::move(cf));
    return true;
  }

  bool doBranch(CallFrame &cf, uint32_t depth) {
    if (depth >= cf.labels.size()) {
      fail("invalid branch depth");
      return false;
    }
    size_t idx = cf.labels.size() - 1 - depth;
    Label lbl = cf.labels[idx];
    if (cf.vstack.size() < lbl.stackHeight + lbl.arity) {
      fail("stack underflow on branch");
      return false;
    }
    std::vector<SymVal> carried(cf.vstack.end() - lbl.arity, cf.vstack.end());
    cf.vstack.resize(lbl.stackHeight);
    for (auto &v : carried) cf.vstack.push_back(std::move(v));
    if (lbl.isLoop) {
      cf.labels.resize(idx + 1);
      cf.pc = lbl.targetPc + 1;
    } else {
      cf.labels.resize(idx);
      cf.pc = lbl.endPc + 1;
    }
    return true;
  }

  SymVal evalIntBinop(OpBuilder &b, uint32_t opcode, const SymVal &a,
                      const SymVal &c, bool is64) {
    if (a.concrete && c.concrete) {
      auto orig = mergeOrigin(a, c);
      if (!is64) {
        uint32_t x = a.u32(), y = c.u32();
        switch (opcode) {
        case op::I32Add: return SymVal::makeI32(x + y, orig);
        case op::I32Sub: return SymVal::makeI32(x - y, orig);
        case op::I32Mul: return SymVal::makeI32(x * y, orig);
        case op::I32DivS:
          if (y == 0 || (a.s32() == INT32_MIN && c.s32() == -1)) { fail("div trap"); return {}; }
          return SymVal::makeI32(static_cast<uint32_t>(a.s32() / c.s32()), orig);
        case op::I32DivU:
          if (y == 0) { fail("div trap"); return {}; }
          return SymVal::makeI32(x / y, orig);
        case op::I32RemS:
          if (y == 0) { fail("rem trap"); return {}; }
          return SymVal::makeI32(a.s32() == INT32_MIN && c.s32() == -1 ? 0 : static_cast<uint32_t>(a.s32() % c.s32()), orig);
        case op::I32RemU:
          if (y == 0) { fail("rem trap"); return {}; }
          return SymVal::makeI32(x % y, orig);
        case op::I32And: return SymVal::makeI32(x & y, orig);
        case op::I32Or:  return SymVal::makeI32(x | y, orig);
        case op::I32Xor: return SymVal::makeI32(x ^ y, orig);
        case op::I32Shl: return SymVal::makeI32(x << (y & 31u), orig);
        case op::I32ShrS: return SymVal::makeI32(static_cast<uint32_t>(a.s32() >> (y & 31u)), orig);
        case op::I32ShrU: return SymVal::makeI32(x >> (y & 31u), orig);
        case op::I32Rotl: return SymVal::makeI32(rotl32(x, y), orig);
        case op::I32Rotr: return SymVal::makeI32(rotr32(x, y), orig);
        default: break;
        }
      } else {
        uint64_t x = a.u64(), y = c.u64();
        switch (opcode) {
        case op::I64Add: return SymVal::makeI64(x + y, orig);
        case op::I64Sub: return SymVal::makeI64(x - y, orig);
        case op::I64Mul: return SymVal::makeI64(x * y, orig);
        case op::I64DivS:
          if (y == 0 || (a.s64() == INT64_MIN && c.s64() == -1)) { fail("div trap"); return {}; }
          return SymVal::makeI64(static_cast<uint64_t>(a.s64() / c.s64()), orig);
        case op::I64DivU:
          if (y == 0) { fail("div trap"); return {}; }
          return SymVal::makeI64(x / y, orig);
        case op::I64RemS:
          if (y == 0) { fail("rem trap"); return {}; }
          return SymVal::makeI64(a.s64() == INT64_MIN && c.s64() == -1 ? 0 : static_cast<uint64_t>(a.s64() % c.s64()), orig);
        case op::I64RemU:
          if (y == 0) { fail("rem trap"); return {}; }
          return SymVal::makeI64(x % y, orig);
        case op::I64And: return SymVal::makeI64(x & y, orig);
        case op::I64Or:  return SymVal::makeI64(x | y, orig);
        case op::I64Xor: return SymVal::makeI64(x ^ y, orig);
        case op::I64Shl: return SymVal::makeI64(x << (y & 63u), orig);
        case op::I64ShrS: return SymVal::makeI64(static_cast<uint64_t>(a.s64() >> (y & 63u)), orig);
        case op::I64ShrU: return SymVal::makeI64(x >> (y & 63u), orig);
        case op::I64Rotl: return SymVal::makeI64(rotl64(x, y), orig);
        case op::I64Rotr: return SymVal::makeI64(rotr64(x, y), orig);
        default: break;
        }
      }
    }

    // Algebraic identities for cleaner symbolic IR.
    if (c.concrete) {
      uint64_t cv = is64 ? c.u64() : c.u32();
      if ((opcode == op::I32Add || opcode == op::I64Add ||
           opcode == op::I32Sub || opcode == op::I64Sub ||
           opcode == op::I32Or  || opcode == op::I64Or  ||
           opcode == op::I32Xor || opcode == op::I64Xor ||
           opcode == op::I32Shl || opcode == op::I64Shl ||
           opcode == op::I32ShrU || opcode == op::I64ShrU ||
           opcode == op::I32ShrS || opcode == op::I64ShrS) && cv == 0)
        return a;
      if ((opcode == op::I32Mul || opcode == op::I64Mul) && cv == 1)
        return a;
      if ((opcode == op::I32Mul || opcode == op::I64Mul ||
           opcode == op::I32And || opcode == op::I64And) && cv == 0)
        return is64 ? SymVal::makeI64(0) : SymVal::makeI32(0);
    }

    ValType vt = is64 ? ValType::I64 : ValType::I32;
    Type ty = mlirTypeOf(b, vt);
    Value lhs = a.materialize(b, loc);
    Value rhs = c.materialize(b, loc);
    auto maskShift = [&](Value s) -> Value {
      uint64_t m = is64 ? 63u : 31u;
      Value mask = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, m));
      return arith::AndIOp::create(b, loc, s, mask);
    };
    Value r;
    switch (opcode) {
    case op::I32Add: case op::I64Add: r = arith::AddIOp::create(b, loc, lhs, rhs); break;
    case op::I32Sub: case op::I64Sub: r = arith::SubIOp::create(b, loc, lhs, rhs); break;
    case op::I32Mul: case op::I64Mul: r = arith::MulIOp::create(b, loc, lhs, rhs); break;
    case op::I32DivS: case op::I64DivS: r = arith::DivSIOp::create(b, loc, lhs, rhs); break;
    case op::I32DivU: case op::I64DivU: r = arith::DivUIOp::create(b, loc, lhs, rhs); break;
    case op::I32RemS: case op::I64RemS: r = arith::RemSIOp::create(b, loc, lhs, rhs); break;
    case op::I32RemU: case op::I64RemU: r = arith::RemUIOp::create(b, loc, lhs, rhs); break;
    case op::I32And: case op::I64And: r = arith::AndIOp::create(b, loc, lhs, rhs); break;
    case op::I32Or:  case op::I64Or:  r = arith::OrIOp::create(b, loc, lhs, rhs); break;
    case op::I32Xor: case op::I64Xor: r = arith::XOrIOp::create(b, loc, lhs, rhs); break;
    case op::I32Shl: case op::I64Shl: r = arith::ShLIOp::create(b, loc, lhs, maskShift(rhs)); break;
    case op::I32ShrS: case op::I64ShrS: r = arith::ShRSIOp::create(b, loc, lhs, maskShift(rhs)); break;
    case op::I32ShrU: case op::I64ShrU: r = arith::ShRUIOp::create(b, loc, lhs, maskShift(rhs)); break;
    case op::I32Rotl: case op::I64Rotl: {
      Value bits = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, is64 ? 64 : 32));
      Value s = maskShift(rhs);
      Value inv = arith::AndIOp::create(b, loc, arith::SubIOp::create(b, loc, bits, s),
                                        arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, is64 ? 63 : 31)));
      r = arith::OrIOp::create(b, loc, arith::ShLIOp::create(b, loc, lhs, s),
                               arith::ShRUIOp::create(b, loc, lhs, inv));
      break;
    }
    case op::I32Rotr: case op::I64Rotr: {
      Value bits = arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, is64 ? 64 : 32));
      Value s = maskShift(rhs);
      Value inv = arith::AndIOp::create(b, loc, arith::SubIOp::create(b, loc, bits, s),
                                        arith::ConstantOp::create(b, loc, b.getIntegerAttr(ty, is64 ? 63 : 31)));
      r = arith::OrIOp::create(b, loc, arith::ShRUIOp::create(b, loc, lhs, s),
                               arith::ShLIOp::create(b, loc, lhs, inv));
      break;
    }
    default:
      fail("unsupported int binop");
      return {};
    }
    return SymVal::makeSym(vt, r);
  }

  SymVal evalIntCmp(OpBuilder &b, arith::CmpIPredicate pred, const SymVal &a,
                    const SymVal &c, bool is64) {
    if (a.concrete && c.concrete) {
      bool res = false;
      if (!is64) {
        uint32_t xu = a.u32(), yu = c.u32();
        int32_t xs = a.s32(), ys = c.s32();
        switch (pred) {
        case arith::CmpIPredicate::eq:  res = (xu == yu); break;
        case arith::CmpIPredicate::ne:  res = (xu != yu); break;
        case arith::CmpIPredicate::slt: res = (xs < ys); break;
        case arith::CmpIPredicate::sle: res = (xs <= ys); break;
        case arith::CmpIPredicate::sgt: res = (xs > ys); break;
        case arith::CmpIPredicate::sge: res = (xs >= ys); break;
        case arith::CmpIPredicate::ult: res = (xu < yu); break;
        case arith::CmpIPredicate::ule: res = (xu <= yu); break;
        case arith::CmpIPredicate::ugt: res = (xu > yu); break;
        case arith::CmpIPredicate::uge: res = (xu >= yu); break;
        }
      } else {
        uint64_t xu = a.u64(), yu = c.u64();
        int64_t xs = a.s64(), ys = c.s64();
        switch (pred) {
        case arith::CmpIPredicate::eq:  res = (xu == yu); break;
        case arith::CmpIPredicate::ne:  res = (xu != yu); break;
        case arith::CmpIPredicate::slt: res = (xs < ys); break;
        case arith::CmpIPredicate::sle: res = (xs <= ys); break;
        case arith::CmpIPredicate::sgt: res = (xs > ys); break;
        case arith::CmpIPredicate::sge: res = (xs >= ys); break;
        case arith::CmpIPredicate::ult: res = (xu < yu); break;
        case arith::CmpIPredicate::ule: res = (xu <= yu); break;
        case arith::CmpIPredicate::ugt: res = (xu > yu); break;
        case arith::CmpIPredicate::uge: res = (xu >= yu); break;
        }
      }
      return SymVal::makeI32(res ? 1u : 0u, mergeOrigin(a, c));
    }
    Value cmp = arith::CmpIOp::create(b, loc, pred, a.materialize(b, loc),
                                      c.materialize(b, loc));
    Value ext = arith::ExtUIOp::create(b, loc, b.getI32Type(), cmp);
    return SymVal::makeSym(ValType::I32, ext);
  }

  void runPath(EvalState st, Block *curBlock) {
    OpBuilder b(curBlock, curBlock->end());
    while (!aborted) {
      if (st.frames.empty()) {
        fail("empty call stack");
        return;
      }
      CallFrame &cf = st.frames.back();
      const FuncBody *fb = mod.funcBody(cf.funcIdx);
      if (!fb || cf.pc >= fb->insns.size()) {
        // Function completed normally!
        const FuncType *ft = mod.funcType(cf.funcIdx);
        size_t nres = ft ? ft->results.size() : 0;
        if (cf.vstack.size() < nres) {
          fail("return stack underflow");
          return;
        }
        std::vector<SymVal> results(cf.vstack.end() - nres, cf.vstack.end());
        st.frames.pop_back();
        if (st.frames.empty()) {
          // Root function returned: emit vm.exit (if entered) + func.return!
          if (st.enteredVm)
            kraftwerk::vm::ExitOp::create(b, loc, b.getI64IntegerAttr(st.vmInsns));
          SmallVector<Value> retVals{memArg};
          for (const SymVal &r : results)
            retVals.push_back(r.materialize(b, loc));
          func::ReturnOp::create(b, loc, retVals);
          return;
        }
        for (auto &r : results) st.frames.back().vstack.push_back(std::move(r));
        continue;
      }

      if (++totalSteps > opts.maxSteps) {
        fail("step budget exceeded");
        return;
      }

      const Insn &ins = fb->insns[cf.pc];
      const FuncControlMap &cm = getControlMap(cf.funcIdx);

      auto pop = [&]() -> SymVal {
        if (cf.vstack.empty()) { fail("stack underflow"); return {}; }
        SymVal v = std::move(cf.vstack.back());
        cf.vstack.pop_back();
        return v;
      };
      auto push = [&](SymVal v) { cf.vstack.push_back(std::move(v)); };

      switch (ins.opcode) {
      case op::Unreachable:
        fail("reached unreachable");
        return;
      case op::Nop:
        cf.pc++;
        break;
      case op::Drop:
        pop();
        cf.pc++;
        break;
      case op::Select:
      case op::SelectT: {
        SymVal cond = pop();
        SymVal v2 = pop();
        SymVal v1 = pop();
        if (aborted) return;
        if (cond.concrete) {
          push(cond.u32() != 0 ? v1 : v2);
        } else {
          Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
          Value c1 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                           cond.materialize(b, loc), zero);
          Value sel = arith::SelectOp::create(b, loc, c1, v1.materialize(b, loc),
                                              v2.materialize(b, loc));
          push(SymVal::makeSym(v1.type, sel));
        }
        cf.pc++;
        break;
      }

      // Control flow
      case op::Block: {
        uint32_t np = 0, nr = 0;
        blockArity(mod, ins.imm, np, nr);
        uint32_t endPc = cm.targets[cf.pc].endPc;
        cf.labels.push_back(Label{false, endPc, endPc, cf.vstack.size() - np, nr});
        cf.pc++;
        break;
      }
      case op::Loop: {
        uint32_t np = 0, nr = 0;
        blockArity(mod, ins.imm, np, nr);
        uint32_t endPc = cm.targets[cf.pc].endPc;
        cf.labels.push_back(Label{true, cf.pc, endPc, cf.vstack.size() - np, np});
        cf.pc++;
        break;
      }
      case op::If: {
        SymVal cond = pop();
        if (aborted) return;
        uint32_t np = 0, nr = 0;
        blockArity(mod, ins.imm, np, nr);
        uint32_t elsePc = cm.targets[cf.pc].elsePc;
        uint32_t endPc = cm.targets[cf.pc].endPc;
        if (cond.concrete) {
          if (cond.dataOrigin && cf.hasLoop() && st.lastCondVip != cond.dataOrigin) {
            st.lastCondVip = cond.dataOrigin;
            uint32_t target = cond.u32() ? (cf.pc + 1) : (elsePc != UINT32_MAX ? elsePc + 1 : endPc + 1);
            uint64_t handlerOff = target < fb->insns.size() ? fb->insns[target].offset : ins.offset;
            recordVmDispatch(b, st, cf.funcIdx, *cond.dataOrigin,
                             st.readByte(*cond.dataOrigin), handlerOff, ins.offset);
          }
          if (cond.u32() != 0) {
            cf.labels.push_back(Label{false, endPc, endPc, cf.vstack.size() - np, nr});
            cf.pc++;
          } else if (elsePc != UINT32_MAX) {
            cf.labels.push_back(Label{false, endPc, endPc, cf.vstack.size() - np, nr});
            cf.pc = elsePc + 1;
          } else {
            cf.pc = endPc + 1;
          }
        } else {
          if (++totalForks > opts.maxForks) {
            fail("symbolic branch budget exceeded");
            return;
          }
          Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
          Value c1 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                           cond.materialize(b, loc), zero);
          Block *tBlk = newFn.addBlock();
          Block *fBlk = newFn.addBlock();
          cf::CondBranchOp::create(b, loc, c1, tBlk, ValueRange{}, fBlk, ValueRange{});

          EvalState fSt = st;
          // True branch
          st.frames.back().labels.push_back(
              Label{false, endPc, endPc, st.frames.back().vstack.size() - np, nr});
          st.frames.back().pc = cf.pc + 1;
          // False branch
          if (elsePc != UINT32_MAX) {
            fSt.frames.back().labels.push_back(
                Label{false, endPc, endPc, fSt.frames.back().vstack.size() - np, nr});
            fSt.frames.back().pc = elsePc + 1;
          } else {
            fSt.frames.back().pc = endPc + 1;
          }
          runPath(std::move(st), tBlk);
          if (!aborted)
            runPath(std::move(fSt), fBlk);
          return;
        }
        break;
      }
      case op::Else: {
        uint32_t endPc = cm.targets[cf.pc].endPc;
        if (!cf.labels.empty()) cf.labels.pop_back();
        cf.pc = endPc + 1;
        break;
      }
      case op::End: {
        if (!cf.labels.empty()) cf.labels.pop_back();
        cf.pc++;
        break;
      }
      case op::Br: {
        uint32_t depth = static_cast<uint32_t>(ins.imm);
        if (depth < cf.labels.size() && cf.labels[cf.labels.size() - 1 - depth].isLoop)
          st.lastCondVip.reset();
        if (!doBranch(cf, depth)) return;
        break;
      }
      case op::BrIf: {
        SymVal cond = pop();
        if (aborted) return;
        uint32_t depth = static_cast<uint32_t>(ins.imm);
        if (cond.concrete) {
          if (cond.dataOrigin && cf.hasLoop() && st.lastCondVip != cond.dataOrigin) {
            st.lastCondVip = cond.dataOrigin;
            uint32_t tgtPc = cf.pc + 1;
            if (cond.u32() != 0 && depth < cf.labels.size()) {
              const Label &lbl = cf.labels[cf.labels.size() - 1 - depth];
              tgtPc = lbl.isLoop ? lbl.targetPc + 1 : lbl.endPc + 1;
            }
            uint64_t handlerOff = tgtPc < fb->insns.size() ? fb->insns[tgtPc].offset : ins.offset;
            recordVmDispatch(b, st, cf.funcIdx, *cond.dataOrigin,
                             st.readByte(*cond.dataOrigin), handlerOff, ins.offset);
          }
          if (cond.u32() != 0) {
            if (depth < cf.labels.size() && cf.labels[cf.labels.size() - 1 - depth].isLoop)
              st.lastCondVip.reset();
            if (!doBranch(cf, depth)) return;
          } else {
            cf.pc++;
          }
        } else {
          if (++totalForks > opts.maxForks) {
            fail("symbolic branch budget exceeded");
            return;
          }
          Value zero = arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
          Value c1 = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ne,
                                           cond.materialize(b, loc), zero);
          Block *tBlk = newFn.addBlock();
          Block *fBlk = newFn.addBlock();
          cf::CondBranchOp::create(b, loc, c1, tBlk, ValueRange{}, fBlk, ValueRange{});

          uint32_t nextPc = cf.pc + 1;
          EvalState fSt = st;
          // Taken branch
          if (depth < st.frames.back().labels.size() &&
              st.frames.back().labels[st.frames.back().labels.size() - 1 - depth].isLoop)
            st.lastCondVip.reset();
          if (!doBranch(st.frames.back(), depth)) return;
          // Fallthrough branch
          fSt.frames.back().pc = nextPc;
          runPath(std::move(st), tBlk);
          if (!aborted)
            runPath(std::move(fSt), fBlk);
          return;
        }
        break;
      }
      case op::BrTable: {
        SymVal idx = pop();
        if (aborted) return;
        if (!idx.concrete) {
          fail("symbolic br_table selector");
          return;
        }
        uint32_t sel = idx.u32();
        const BrTableData &bt = fb->brTables[static_cast<size_t>(ins.imm)];
        uint32_t depth = sel < bt.targets.size() ? bt.targets[sel] : bt.defaultTarget;
        if (idx.dataOrigin) {
          uint64_t handlerOff = ins.offset;
          if (depth < cf.labels.size()) {
            const Label &lbl = cf.labels[cf.labels.size() - 1 - depth];
            uint32_t tpc = lbl.isLoop ? lbl.targetPc + 1 : lbl.endPc + 1;
            if (tpc < fb->insns.size()) handlerOff = fb->insns[tpc].offset;
          }
          recordVmDispatch(b, st, cf.funcIdx, *idx.dataOrigin, sel, handlerOff, ins.offset);
          st.lastCondVip = idx.dataOrigin;
        }
        if (depth < cf.labels.size() && cf.labels[cf.labels.size() - 1 - depth].isLoop)
          st.lastCondVip.reset();
        if (!doBranch(cf, depth)) return;
        break;
      }
      case op::Return: {
        cf.pc = static_cast<uint32_t>(fb->insns.size());
        break;
      }
      case op::Call:
      case op::ReturnCall: {
        bool isTail = (ins.opcode == op::ReturnCall);
        uint32_t callee = static_cast<uint32_t>(ins.imm);
        const FuncType *ft = mod.funcType(callee);
        if (!ft) { fail("invalid callee"); return; }
        std::vector<SymVal> args(ft->params.size());
        for (size_t i = ft->params.size(); i-- > 0;) args[i] = pop();
        if (aborted) return;
        if (isTail)
          st.frames.pop_back();
        else
          cf.pc++;
        if (!pushCallFrame(st, callee, args)) return;
        break;
      }
      case op::CallIndirect:
      case op::ReturnCallIndirect: {
        bool isTail = (ins.opcode == op::ReturnCallIndirect);
        SymVal tidxVal = pop();
        if (aborted) return;
        if (!tidxVal.concrete) {
          fail("symbolic call_indirect index");
          return;
        }
        uint32_t tblIdx = static_cast<uint32_t>(ins.imm2);
        uint32_t elemIdx = tidxVal.u32();
        if (tblIdx >= tables.size() || elemIdx >= tables[tblIdx].size() ||
            !tables[tblIdx][elemIdx].has_value()) {
          fail("call_indirect out of bounds or null");
          return;
        }
        uint32_t callee = *tables[tblIdx][elemIdx];
        const FuncType *ft = mod.funcType(callee);
        if (!ft) { fail("invalid indirect callee"); return; }
        if (tidxVal.dataOrigin) {
          recordVmDispatch(b, st, cf.funcIdx, *tidxVal.dataOrigin, elemIdx,
                           callee, ins.offset);
          st.lastCondVip = tidxVal.dataOrigin;
        }
        std::vector<SymVal> args(ft->params.size());
        for (size_t i = ft->params.size(); i-- > 0;) args[i] = pop();
        if (aborted) return;
        if (isTail)
          st.frames.pop_back();
        else
          cf.pc++;
        if (!pushCallFrame(st, callee, args)) return;
        break;
      }

      // Locals & globals
      case op::LocalGet: {
        uint32_t lidx = static_cast<uint32_t>(ins.imm);
        if (lidx >= cf.locals.size()) { fail("bad local.get"); return; }
        push(cf.locals[lidx]);
        cf.pc++;
        break;
      }
      case op::LocalSet: {
        uint32_t lidx = static_cast<uint32_t>(ins.imm);
        if (lidx >= cf.locals.size()) { fail("bad local.set"); return; }
        cf.locals[lidx] = pop();
        cf.pc++;
        break;
      }
      case op::LocalTee: {
        uint32_t lidx = static_cast<uint32_t>(ins.imm);
        if (lidx >= cf.locals.size() || cf.vstack.empty()) { fail("bad local.tee"); return; }
        cf.locals[lidx] = cf.vstack.back();
        cf.pc++;
        break;
      }
      case op::GlobalGet: {
        uint32_t gidx = static_cast<uint32_t>(ins.imm);
        if (gidx >= st.globals.size()) { fail("bad global.get"); return; }
        push(st.globals[gidx]);
        cf.pc++;
        break;
      }
      case op::GlobalSet: {
        uint32_t gidx = static_cast<uint32_t>(ins.imm);
        if (gidx >= st.globals.size()) { fail("bad global.set"); return; }
        st.globals[gidx] = pop();
        cf.pc++;
        break;
      }

      // Constants
      case op::I32Const:
        push(SymVal::makeI32(static_cast<uint32_t>(ins.imm)));
        cf.pc++;
        break;
      case op::I64Const:
        push(SymVal::makeI64(static_cast<uint64_t>(ins.imm)));
        cf.pc++;
        break;
      case op::F32Const: {
        SymVal v;
        v.type = ValType::F32;
        v.concrete = true;
        v.raw = static_cast<uint32_t>(ins.imm);
        push(v);
        cf.pc++;
        break;
      }
      case op::F64Const: {
        SymVal v;
        v.type = ValType::F64;
        v.concrete = true;
        v.raw = static_cast<uint64_t>(ins.imm);
        push(v);
        cf.pc++;
        break;
      }

      // Memory loads
      case op::I32Load: case op::I64Load: case op::F32Load: case op::F64Load:
      case op::I32Load8S: case op::I32Load8U: case op::I32Load16S: case op::I32Load16U:
      case op::I64Load8S: case op::I64Load8U: case op::I64Load16S: case op::I64Load16U:
      case op::I64Load32S: case op::I64Load32U: {
        SymVal base = pop();
        if (aborted) return;
        if (!base.concrete) {
          fail("symbolic memory load address");
          return;
        }
        uint64_t addr = static_cast<uint64_t>(base.u32()) + static_cast<uint64_t>(ins.imm);
        uint32_t width = 4;
        bool isSigned = false;
        ValType resTy = ValType::I32;
        switch (ins.opcode) {
        case op::I32Load:    width = 4; resTy = ValType::I32; break;
        case op::I64Load:    width = 8; resTy = ValType::I64; break;
        case op::F32Load:    width = 4; resTy = ValType::F32; break;
        case op::F64Load:    width = 8; resTy = ValType::F64; break;
        case op::I32Load8S:  width = 1; isSigned = true;  resTy = ValType::I32; break;
        case op::I32Load8U:  width = 1; isSigned = false; resTy = ValType::I32; break;
        case op::I32Load16S: width = 2; isSigned = true;  resTy = ValType::I32; break;
        case op::I32Load16U: width = 2; isSigned = false; resTy = ValType::I32; break;
        case op::I64Load8S:  width = 1; isSigned = true;  resTy = ValType::I64; break;
        case op::I64Load8U:  width = 1; isSigned = false; resTy = ValType::I64; break;
        case op::I64Load16S: width = 2; isSigned = true;  resTy = ValType::I64; break;
        case op::I64Load16U: width = 2; isSigned = false; resTy = ValType::I64; break;
        case op::I64Load32S: width = 4; isSigned = true;  resTy = ValType::I64; break;
        case op::I64Load32U: width = 4; isSigned = false; resTy = ValType::I64; break;
        default: break;
        }
        if (auto it = st.symMem.find(addr); it != st.symMem.end() && it->second.width == width) {
          Value v = it->second.val;
          Type targetTy = mlirTypeOf(b, resTy);
          if (v.getType() != targetTy) {
            if (isa<IntegerType>(v.getType()) && isa<IntegerType>(targetTy)) {
              unsigned sw = cast<IntegerType>(v.getType()).getWidth();
              unsigned dw = cast<IntegerType>(targetTy).getWidth();
              if (dw > sw)
                v = isSigned ? Value(arith::ExtSIOp::create(b, loc, targetTy, v))
                             : Value(arith::ExtUIOp::create(b, loc, targetTy, v));
              else
                v = arith::TruncIOp::create(b, loc, targetTy, v);
            } else {
              v = arith::BitcastOp::create(b, loc, targetTy, v);
            }
          }
          push(SymVal::makeSym(resTy, v));
        } else if (st.hasSymOverlap(addr, width)) {
          fail("partial symbolic memory load overlap");
          return;
        } else {
          uint64_t val = 0;
          for (uint32_t i = 0; i < width; ++i)
            val |= static_cast<uint64_t>(st.readByte(addr + i)) << (8u * i);
          if (isSigned) {
            if (width == 1) val = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(val)));
            else if (width == 2) val = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(val)));
            else if (width == 4) val = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(val)));
          }
          std::optional<uint64_t> orig;
          if (isInitDataAddr(addr, st))
            orig = addr;
          if (resTy == ValType::I32)
            push(SymVal::makeI32(static_cast<uint32_t>(val), orig));
          else if (resTy == ValType::I64)
            push(SymVal::makeI64(val, orig));
          else {
            SymVal sv;
            sv.type = resTy;
            sv.concrete = true;
            sv.raw = (resTy == ValType::F32) ? static_cast<uint32_t>(val) : val;
            push(sv);
          }
        }
        cf.pc++;
        break;
      }

      // Memory stores
      case op::I32Store: case op::I64Store: case op::F32Store: case op::F64Store:
      case op::I32Store8: case op::I32Store16:
      case op::I64Store8: case op::I64Store16: case op::I64Store32: {
        SymVal val = pop();
        SymVal base = pop();
        if (aborted) return;
        if (!base.concrete) {
          fail("symbolic memory store address");
          return;
        }
        uint64_t addr = static_cast<uint64_t>(base.u32()) + static_cast<uint64_t>(ins.imm);
        uint32_t width = 4;
        switch (ins.opcode) {
        case op::I32Store: case op::F32Store: case op::I64Store32: width = 4; break;
        case op::I64Store: case op::F64Store: width = 8; break;
        case op::I32Store8: case op::I64Store8: width = 1; break;
        case op::I32Store16: case op::I64Store16: width = 2; break;
        default: break;
        }
        st.clearSymOverlap(addr, width);
        for (uint32_t i = 0; i < width; ++i) st.dirtyAddrs.insert(addr + i);
        if (val.concrete) {
          uint64_t raw = val.raw;
          for (uint32_t i = 0; i < width; ++i)
            st.writeByte(addr + i, static_cast<uint8_t>((raw >> (8u * i)) & 0xffu));
        } else {
          Value sv = val.val;
          if (isa<IntegerType>(sv.getType()) &&
              cast<IntegerType>(sv.getType()).getWidth() > width * 8) {
            sv = arith::TruncIOp::create(b, loc, b.getIntegerType(width * 8), sv);
          }
          st.symMem[addr] = SymSlot{width, val.type, sv};
        }
        cf.pc++;
        break;
      }

      case op::MemorySize:
        push(SymVal::makeI32(st.memPages));
        cf.pc++;
        break;
      case op::MemoryGrow: {
        SymVal delta = pop();
        if (!delta.concrete) { fail("symbolic memory.grow"); return; }
        uint32_t old = st.memPages;
        if (old + delta.u32() <= 256) {
          st.memPages += delta.u32();
          push(SymVal::makeI32(old));
        } else {
          push(SymVal::makeI32(UINT32_MAX));
        }
        cf.pc++;
        break;
      }
      case op::MemoryFill: {
        SymVal len = pop(), byte = pop(), dst = pop();
        if (!len.concrete || !byte.concrete || !dst.concrete || len.u32() > 65536) {
          fail("symbolic or oversized memory.fill");
          return;
        }
        st.clearSymOverlap(dst.u32(), len.u32());
        for (uint32_t i = 0; i < len.u32(); ++i) {
          st.writeByte(dst.u32() + i, static_cast<uint8_t>(byte.u32()));
          st.dirtyAddrs.insert(dst.u32() + i);
        }
        cf.pc++;
        break;
      }
      case op::MemoryCopy: {
        SymVal len = pop(), src = pop(), dst = pop();
        if (!len.concrete || !src.concrete || !dst.concrete || len.u32() > 65536) {
          fail("symbolic or oversized memory.copy");
          return;
        }
        if (st.hasSymOverlap(src.u32(), len.u32())) {
          fail("symbolic memory.copy");
          return;
        }
        std::vector<uint8_t> tmp(len.u32());
        for (uint32_t i = 0; i < len.u32(); ++i) tmp[i] = st.readByte(src.u32() + i);
        st.clearSymOverlap(dst.u32(), len.u32());
        for (uint32_t i = 0; i < len.u32(); ++i) {
          st.writeByte(dst.u32() + i, tmp[i]);
          st.dirtyAddrs.insert(dst.u32() + i);
        }
        cf.pc++;
        break;
      }

      // i32 comparisons
      case op::I32Eqz: {
        SymVal a = pop();
        push(evalIntCmp(b, arith::CmpIPredicate::eq, a, SymVal::makeI32(0), false));
        cf.pc++;
        break;
      }
      case op::I32Eq:  { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::eq,  a, c, false)); cf.pc++; break; }
      case op::I32Ne:  { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::ne,  a, c, false)); cf.pc++; break; }
      case op::I32LtS: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::slt, a, c, false)); cf.pc++; break; }
      case op::I32LtU: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::ult, a, c, false)); cf.pc++; break; }
      case op::I32GtS: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::sgt, a, c, false)); cf.pc++; break; }
      case op::I32GtU: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::ugt, a, c, false)); cf.pc++; break; }
      case op::I32LeS: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::sle, a, c, false)); cf.pc++; break; }
      case op::I32LeU: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::ule, a, c, false)); cf.pc++; break; }
      case op::I32GeS: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::sge, a, c, false)); cf.pc++; break; }
      case op::I32GeU: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::uge, a, c, false)); cf.pc++; break; }

      // i64 comparisons
      case op::I64Eqz: {
        SymVal a = pop();
        push(evalIntCmp(b, arith::CmpIPredicate::eq, a, SymVal::makeI64(0), true));
        cf.pc++;
        break;
      }
      case op::I64Eq:  { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::eq,  a, c, true)); cf.pc++; break; }
      case op::I64Ne:  { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::ne,  a, c, true)); cf.pc++; break; }
      case op::I64LtS: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::slt, a, c, true)); cf.pc++; break; }
      case op::I64LtU: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::ult, a, c, true)); cf.pc++; break; }
      case op::I64GtS: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::sgt, a, c, true)); cf.pc++; break; }
      case op::I64GtU: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::ugt, a, c, true)); cf.pc++; break; }
      case op::I64LeS: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::sle, a, c, true)); cf.pc++; break; }
      case op::I64LeU: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::ule, a, c, true)); cf.pc++; break; }
      case op::I64GeS: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::sge, a, c, true)); cf.pc++; break; }
      case op::I64GeU: { SymVal c = pop(), a = pop(); push(evalIntCmp(b, arith::CmpIPredicate::uge, a, c, true)); cf.pc++; break; }

      // i32 / i64 unary
      case op::I32Clz: {
        SymVal a = pop();
        push(a.concrete ? SymVal::makeI32(clz32(a.u32()), a.dataOrigin)
                        : SymVal::makeSym(ValType::I32, math::CountLeadingZerosOp::create(b, loc, a.val)));
        cf.pc++;
        break;
      }
      case op::I32Ctz: {
        SymVal a = pop();
        push(a.concrete ? SymVal::makeI32(ctz32(a.u32()), a.dataOrigin)
                        : SymVal::makeSym(ValType::I32, math::CountTrailingZerosOp::create(b, loc, a.val)));
        cf.pc++;
        break;
      }
      case op::I32Popcnt: {
        SymVal a = pop();
        push(a.concrete ? SymVal::makeI32(pop32(a.u32()), a.dataOrigin)
                        : SymVal::makeSym(ValType::I32, math::CtPopOp::create(b, loc, a.val)));
        cf.pc++;
        break;
      }
      case op::I64Clz: {
        SymVal a = pop();
        push(a.concrete ? SymVal::makeI64(clz64(a.u64()), a.dataOrigin)
                        : SymVal::makeSym(ValType::I64, math::CountLeadingZerosOp::create(b, loc, a.val)));
        cf.pc++;
        break;
      }
      case op::I64Ctz: {
        SymVal a = pop();
        push(a.concrete ? SymVal::makeI64(ctz64(a.u64()), a.dataOrigin)
                        : SymVal::makeSym(ValType::I64, math::CountTrailingZerosOp::create(b, loc, a.val)));
        cf.pc++;
        break;
      }
      case op::I64Popcnt: {
        SymVal a = pop();
        push(a.concrete ? SymVal::makeI64(pop64(a.u64()), a.dataOrigin)
                        : SymVal::makeSym(ValType::I64, math::CtPopOp::create(b, loc, a.val)));
        cf.pc++;
        break;
      }

      // i32 binary
      case op::I32Add: case op::I32Sub: case op::I32Mul:
      case op::I32DivS: case op::I32DivU: case op::I32RemS: case op::I32RemU:
      case op::I32And: case op::I32Or: case op::I32Xor:
      case op::I32Shl: case op::I32ShrS: case op::I32ShrU:
      case op::I32Rotl: case op::I32Rotr: {
        SymVal c = pop(), a = pop();
        if (aborted) return;
        push(evalIntBinop(b, ins.opcode, a, c, false));
        cf.pc++;
        break;
      }

      // i64 binary
      case op::I64Add: case op::I64Sub: case op::I64Mul:
      case op::I64DivS: case op::I64DivU: case op::I64RemS: case op::I64RemU:
      case op::I64And: case op::I64Or: case op::I64Xor:
      case op::I64Shl: case op::I64ShrS: case op::I64ShrU:
      case op::I64Rotl: case op::I64Rotr: {
        SymVal c = pop(), a = pop();
        if (aborted) return;
        push(evalIntBinop(b, ins.opcode, a, c, true));
        cf.pc++;
        break;
      }

      // Conversions & sign-extensions
      case op::I32WrapI64: {
        SymVal a = pop();
        push(a.concrete ? SymVal::makeI32(static_cast<uint32_t>(a.u64()), a.dataOrigin)
                        : SymVal::makeSym(ValType::I32, arith::TruncIOp::create(b, loc, b.getI32Type(), a.val)));
        cf.pc++;
        break;
      }
      case op::I64ExtendI32S: {
        SymVal a = pop();
        push(a.concrete ? SymVal::makeI64(static_cast<uint64_t>(static_cast<int64_t>(a.s32())), a.dataOrigin)
                        : SymVal::makeSym(ValType::I64, arith::ExtSIOp::create(b, loc, b.getI64Type(), a.val)));
        cf.pc++;
        break;
      }
      case op::I64ExtendI32U: {
        SymVal a = pop();
        push(a.concrete ? SymVal::makeI64(static_cast<uint64_t>(a.u32()), a.dataOrigin)
                        : SymVal::makeSym(ValType::I64, arith::ExtUIOp::create(b, loc, b.getI64Type(), a.val)));
        cf.pc++;
        break;
      }
      case op::I32Extend8S: {
        SymVal a = pop();
        if (a.concrete) push(SymVal::makeI32(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int8_t>(a.u32()))), a.dataOrigin));
        else {
          Value t = arith::TruncIOp::create(b, loc, b.getI8Type(), a.val);
          push(SymVal::makeSym(ValType::I32, arith::ExtSIOp::create(b, loc, b.getI32Type(), t)));
        }
        cf.pc++;
        break;
      }
      case op::I32Extend16S: {
        SymVal a = pop();
        if (a.concrete) push(SymVal::makeI32(static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a.u32()))), a.dataOrigin));
        else {
          Value t = arith::TruncIOp::create(b, loc, b.getI16Type(), a.val);
          push(SymVal::makeSym(ValType::I32, arith::ExtSIOp::create(b, loc, b.getI32Type(), t)));
        }
        cf.pc++;
        break;
      }
      case op::I64Extend8S: {
        SymVal a = pop();
        if (a.concrete) push(SymVal::makeI64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(a.u64()))), a.dataOrigin));
        else {
          Value t = arith::TruncIOp::create(b, loc, b.getI8Type(), a.val);
          push(SymVal::makeSym(ValType::I64, arith::ExtSIOp::create(b, loc, b.getI64Type(), t)));
        }
        cf.pc++;
        break;
      }
      case op::I64Extend16S: {
        SymVal a = pop();
        if (a.concrete) push(SymVal::makeI64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(a.u64()))), a.dataOrigin));
        else {
          Value t = arith::TruncIOp::create(b, loc, b.getI16Type(), a.val);
          push(SymVal::makeSym(ValType::I64, arith::ExtSIOp::create(b, loc, b.getI64Type(), t)));
        }
        cf.pc++;
        break;
      }
      case op::I64Extend32S: {
        SymVal a = pop();
        if (a.concrete) push(SymVal::makeI64(static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(a.u64()))), a.dataOrigin));
        else {
          Value t = arith::TruncIOp::create(b, loc, b.getI32Type(), a.val);
          push(SymVal::makeSym(ValType::I64, arith::ExtSIOp::create(b, loc, b.getI64Type(), t)));
        }
        cf.pc++;
        break;
      }

      default:
        fail(llvm::formatv("unsupported opcode 0x{0:x} in VM partial evaluator", ins.opcode).str());
        return;
      }
    }
  }
};

} // namespace

VMDevirtResult kraftwerk::wasm::devirtualizeWasmFunction(
    const Module &mod, uint32_t funcIdx, ModuleOp mlirMod,
    const VMDevirtOptions &opts) {
  VMDevirtResult res;
  const FuncBody *fb = mod.funcBody(funcIdx);
  const FuncType *ft = mod.funcType(funcIdx);
  if (!fb || !ft) {
    res.note = "cannot devirtualize imported or invalid function";
    return res;
  }

  // Find target func.func in mlirMod by wasm.func_idx attribute.
  func::FuncOp targetFn;
  for (auto f : mlirMod.getOps<func::FuncOp>()) {
    if (auto attr = f->getAttrOfType<IntegerAttr>("wasm.func_idx")) {
      if (static_cast<uint32_t>(attr.getInt()) == funcIdx) {
        targetFn = f;
        break;
      }
    }
  }
  if (!targetFn || targetFn.isDeclaration()) {
    res.note = "target function not found in MLIR module";
    return res;
  }

  // Only integer/float scalar signatures are supported for symbolic partial eval.
  for (ValType t : ft->params) {
    if (t != ValType::I32 && t != ValType::I64 && t != ValType::F32 && t != ValType::F64) {
      res.note = "unsupported parameter type for VM devirtualization";
      return res;
    }
  }
  for (ValType t : ft->results) {
    if (t != ValType::I32 && t != ValType::I64 && t != ValType::F32 && t != ValType::F64) {
      res.note = "unsupported result type for VM devirtualization";
      return res;
    }
  }

  // Build candidate function in an isolated scratch module so failures leave
  // mlirMod completely untouched.
  MLIRContext *ctx = mlirMod.getContext();
  registerWasmDialects(*ctx);
  OwningOpRef<ModuleOp> scratch = ModuleOp::create(UnknownLoc::get(ctx));
  OpBuilder sb = OpBuilder::atBlockEnd(scratch->getBody());
  auto newFn = func::FuncOp::create(sb, targetFn.getLoc(), targetFn.getSymName(),
                                    targetFn.getFunctionType());
  Block *entry = newFn.addEntryBlock();
  Value memArg = entry->getArgument(0);

  Devirtualizer devirt(mod, funcIdx, opts, newFn, memArg, targetFn.getLoc());

  // Initialize concrete EvalState: memory, globals, data segments.
  EvalState init;
  if (!mod.memories.empty())
    init.memPages = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(mod.memories[0].limits.min, 256)));
  if (opts.memorySnapshot) {
    for (const auto &[pidx, bytes] : *opts.memorySnapshot) {
      auto &pg = init.pages[pidx];
      pg.fill(0);
      size_t n = std::min<size_t>(bytes.size(), kPageSize);
      std::memcpy(pg.data(), bytes.data(), n);
      devirt.initDataRanges.push_back(
          {static_cast<uint64_t>(pidx) * kPageSize,
           static_cast<uint64_t>(pidx) * kPageSize + n});
    }
  } else {
    for (const DataSegment &ds : mod.dataSegments) {
      if (ds.passive || ds.memIdx != 0 || ds.bytes.empty()) continue;
      auto base = mod.evalConstU64(ds.offset);
      if (!base) continue;
      for (size_t i = 0; i < ds.bytes.size(); ++i)
        init.writeByte(*base + i, ds.bytes[i]);
      devirt.initDataRanges.push_back({*base, *base + ds.bytes.size()});
    }
  }

  // Globals
  for (uint32_t idx : mod.importGlobalIndices)
    init.globals.push_back(SymVal::makeZero(mod.imports[idx].globalType));
  for (const Global &g : mod.globals) {
    SymVal gv = SymVal::makeZero(g.type);
    if (g.type == ValType::I32 || g.type == ValType::I64) {
      if (auto c = mod.evalConstU64(g.init))
        gv.raw = g.type == ValType::I32 ? static_cast<uint32_t>(*c) : *c;
    } else if (!g.init.empty() && g.init[0].opcode == op::F32Const) {
      gv.raw = static_cast<uint32_t>(g.init[0].imm);
    } else if (!g.init.empty() && g.init[0].opcode == op::F64Const) {
      gv.raw = static_cast<uint64_t>(g.init[0].imm);
    }
    init.globals.push_back(gv);
  }

  // Root call frame with symbolic function parameters.
  std::vector<SymVal> rootArgs;
  for (size_t i = 0; i < ft->params.size(); ++i)
    rootArgs.push_back(SymVal::makeSym(ft->params[i], entry->getArgument(i + 1)));
  if (!devirt.pushCallFrame(init, funcIdx, rootArgs)) {
    res.note = devirt.abortReason;
    return res;
  }

  devirt.runPath(std::move(init), entry);
  if (devirt.aborted) {
    res.note = devirt.abortReason;
    return res;
  }
  if (!devirt.anyEnteredVm || devirt.totalVmInsns < opts.minVmInsns) {
    res.note = "no VM dispatch loop executed";
    return res;
  }

  if (failed(verify(*scratch))) {
    res.note = "devirtualized MLIR failed verification";
    return res;
  }

  // Canonicalize + CSE (vm.enter / vm.insn / vm.exit stay intact because they
  // have no Pure/NoMemoryEffect trait).
  PassManager pm(ctx);
  pm.addPass(createCanonicalizerPass());
  pm.addPass(createCSEPass());
  (void)pm.run(*scratch);

  if (failed(verify(*scratch))) {
    res.note = "devirtualized MLIR failed post-canonicalize verification";
    return res;
  }

  // Commit: replace targetFn body with newFn body (takeBody drops references
  // across multi-block regions cleanly before erasing old blocks).
  targetFn.getBody().takeBody(newFn.getBody());

  res.devirtualized = true;
  res.vmInsns = devirt.totalVmInsns;
  res.interpreterFunc = devirt.vmInterpFunc;
  res.bytecodeAddr = devirt.vmBytecodeAddr;
  res.branches = devirt.totalForks;
  res.note = llvm::formatv("devirtualized {0} VM insns (interp func #{1}, bytecode @ 0x{2:x}, {3} symbolic branches)",
                           res.vmInsns, res.interpreterFunc, res.bytecodeAddr, res.branches).str();
  return res;
}
