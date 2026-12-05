//===- Module.cpp - WebAssembly module helpers ----------------------------===//

#include "kraftwerk/Wasm/Module.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>
#include <cctype>

using namespace kraftwerk::wasm;

std::string FuncType::format() const {
  std::string out = "(";
  for (size_t i = 0; i < params.size(); ++i) {
    if (i)
      out += ", ";
    out += valTypeName(params[i]);
  }
  out += ") -> ";
  if (results.empty()) {
    out += "void";
  } else if (results.size() == 1) {
    out += valTypeName(results[0]);
  } else {
    out += "(";
    for (size_t i = 0; i < results.size(); ++i) {
      if (i)
        out += ", ";
      out += valTypeName(results[i]);
    }
    out += ")";
  }
  return out;
}

const Import *Module::importedFunc(uint32_t funcIdx) const {
  if (funcIdx >= importFuncIndices.size())
    return nullptr;
  return &imports[importFuncIndices[funcIdx]];
}

const FuncBody *Module::funcBody(uint32_t funcIdx) const {
  if (funcIdx < importedFuncCount)
    return nullptr;
  uint32_t defIdx = funcIdx - importedFuncCount;
  if (defIdx >= functions.size())
    return nullptr;
  return &functions[defIdx];
}

const FuncType *Module::funcType(uint32_t funcIdx) const {
  uint32_t tidx = UINT32_MAX;
  if (funcIdx < importedFuncCount) {
    if (const Import *imp = importedFunc(funcIdx))
      tidx = imp->typeIdx;
  } else {
    uint32_t defIdx = funcIdx - importedFuncCount;
    if (defIdx < funcTypeIndices.size())
      tidx = funcTypeIndices[defIdx];
  }
  if (tidx >= types.size())
    return nullptr;
  return &types[tidx];
}

std::optional<ValType> Module::globalValType(uint32_t globalIdx) const {
  if (globalIdx < importedGlobalCount) {
    if (globalIdx < importGlobalIndices.size())
      return imports[importGlobalIndices[globalIdx]].globalType;
    return std::nullopt;
  }
  uint32_t defIdx = globalIdx - importedGlobalCount;
  if (defIdx < globals.size())
    return globals[defIdx].type;
  return std::nullopt;
}

bool Module::isGlobalMutable(uint32_t globalIdx) const {
  if (globalIdx < importedGlobalCount) {
    if (globalIdx < importGlobalIndices.size())
      return imports[importGlobalIndices[globalIdx]].globalMutable;
    return true;
  }
  uint32_t defIdx = globalIdx - importedGlobalCount;
  if (defIdx < globals.size())
    return globals[defIdx].isMutable;
  return true;
}

std::string Module::funcDisplayName(uint32_t funcIdx) const {
  auto expIt = exportFuncNames.find(funcIdx);
  if (expIt != exportFuncNames.end() && !expIt->second.empty())
    return expIt->second;
  auto nameIt = names.funcNames.find(funcIdx);
  if (nameIt != names.funcNames.end() && !nameIt->second.empty())
    return nameIt->second;
  if (const Import *imp = importedFunc(funcIdx))
    return imp->module + "." + imp->name;
  return "func_" + std::to_string(funcIdx);
}

std::string Module::globalDisplayName(uint32_t globalIdx) const {
  auto expIt = exportGlobalNames.find(globalIdx);
  if (expIt != exportGlobalNames.end() && !expIt->second.empty())
    return expIt->second;
  auto nameIt = names.globalNames.find(globalIdx);
  if (nameIt != names.globalNames.end() && !nameIt->second.empty())
    return nameIt->second;
  if (globalIdx < importedGlobalCount && globalIdx < importGlobalIndices.size()) {
    const Import &imp = imports[importGlobalIndices[globalIdx]];
    return imp.module + "." + imp.name;
  }
  return "global_" + std::to_string(globalIdx);
}

std::string Module::localDisplayName(uint32_t funcIdx, uint32_t localIdx) const {
  auto fit = names.localNames.find(funcIdx);
  if (fit != names.localNames.end()) {
    auto lit = fit->second.find(localIdx);
    if (lit != fit->second.end() && !lit->second.empty())
      return lit->second;
  }
  const FuncType *ft = funcType(funcIdx);
  if (ft && localIdx < ft->params.size())
    return "p" + std::to_string(localIdx);
  return "l" + std::to_string(localIdx);
}

std::optional<uint32_t> Module::findFunc(llvm::StringRef query) const {
  if (query.empty())
    return std::nullopt;
  // Exact numeric index ("5", "0x5", "func_5")
  llvm::StringRef num = query;
  if (num.starts_with("func_"))
    num = num.drop_front(5);
  uint32_t idx = 0;
  if (!num.getAsInteger(0, idx) && idx < totalFuncCount())
    return idx;
  // Export name
  for (const Export &e : exports) {
    if (e.kind == ExternKind::Func && e.name == query)
      return e.index;
  }
  // Name section
  for (const auto &[fidx, fname] : names.funcNames) {
    if (fname == query)
      return fidx;
  }
  // Display name (including imports)
  for (uint32_t i = 0; i < totalFuncCount(); ++i) {
    if (funcDisplayName(i) == query)
      return i;
  }
  return std::nullopt;
}

std::optional<uint64_t> Module::evalConstU64(llvm::ArrayRef<Insn> expr) const {
  std::vector<uint64_t> stack;
  for (const Insn &ins : expr) {
    switch (ins.opcode) {
    case op::I32Const:
      stack.push_back(static_cast<uint32_t>(ins.imm));
      break;
    case op::I64Const:
      stack.push_back(static_cast<uint64_t>(ins.imm));
      break;
    case op::GlobalGet: {
      uint32_t gidx = static_cast<uint32_t>(ins.imm);
      if (gidx < importedGlobalCount)
        return std::nullopt;
      uint32_t defIdx = gidx - importedGlobalCount;
      if (defIdx >= globals.size() || globals[defIdx].isMutable)
        return std::nullopt;
      auto val = evalConstU64(globals[defIdx].init);
      if (!val)
        return std::nullopt;
      stack.push_back(*val);
      break;
    }
    case op::I32Add:
      if (stack.size() < 2) return std::nullopt;
      { uint32_t b = stack.back(); stack.pop_back(); uint32_t a = stack.back(); stack.pop_back(); stack.push_back(uint32_t(a + b)); }
      break;
    case op::I32Sub:
      if (stack.size() < 2) return std::nullopt;
      { uint32_t b = stack.back(); stack.pop_back(); uint32_t a = stack.back(); stack.pop_back(); stack.push_back(uint32_t(a - b)); }
      break;
    case op::I32Mul:
      if (stack.size() < 2) return std::nullopt;
      { uint32_t b = stack.back(); stack.pop_back(); uint32_t a = stack.back(); stack.pop_back(); stack.push_back(uint32_t(a * b)); }
      break;
    case op::I64Add:
      if (stack.size() < 2) return std::nullopt;
      { uint64_t b = stack.back(); stack.pop_back(); uint64_t a = stack.back(); stack.pop_back(); stack.push_back(a + b); }
      break;
    case op::I64Sub:
      if (stack.size() < 2) return std::nullopt;
      { uint64_t b = stack.back(); stack.pop_back(); uint64_t a = stack.back(); stack.pop_back(); stack.push_back(a - b); }
      break;
    case op::I64Mul:
      if (stack.size() < 2) return std::nullopt;
      { uint64_t b = stack.back(); stack.pop_back(); uint64_t a = stack.back(); stack.pop_back(); stack.push_back(a * b); }
      break;
    case op::End:
      break;
    default:
      return std::nullopt;
    }
  }
  if (stack.size() != 1)
    return std::nullopt;
  return stack[0];
}

std::optional<std::vector<uint8_t>>
Module::readDataBytes(uint64_t addr, size_t len, uint32_t memIdx) const {
  if (len == 0)
    return std::vector<uint8_t>{};
  std::vector<uint8_t> out(len, 0);
  std::vector<bool> covered(len, false);
  // Active segments overwrite in declaration order.
  for (const DataSegment &seg : dataSegments) {
    if (seg.passive || seg.memIdx != memIdx || seg.bytes.empty())
      continue;
    auto base = evalConstU64(seg.offset);
    if (!base)
      continue;
    uint64_t segStart = *base;
    uint64_t segEnd = segStart + seg.bytes.size();
    if (segEnd < segStart)
      continue;
    uint64_t reqEnd = addr + len;
    if (reqEnd < addr)
      return std::nullopt;
    uint64_t lo = std::max(addr, segStart);
    uint64_t hi = std::min(reqEnd, segEnd);
    if (lo < hi) {
      for (uint64_t p = lo; p < hi; ++p) {
        out[p - addr] = seg.bytes[p - segStart];
        covered[p - addr] = true;
      }
    }
  }
  for (bool c : covered)
    if (!c)
      return std::nullopt;
  return out;
}

std::optional<uint32_t> Module::tableFuncAt(uint32_t tableIdx,
                                            uint32_t elemIdx) const {
  std::optional<uint32_t> result;
  for (const ElemSegment &el : elements) {
    if (el.mode != ElemSegment::Mode::Active || el.tableIdx != tableIdx)
      continue;
    auto base = evalConstU64(el.offset);
    if (!base)
      continue;
    if (elemIdx >= *base && elemIdx - *base < el.funcIndices.size())
      result = el.funcIndices[elemIdx - *base];
  }
  return result;
}

bool Module::isTableImmutable(uint32_t tableIdx) const {
  if (tableIdx < importedTableCount)
    return false;
  for (const Export &e : exports)
    if (e.kind == ExternKind::Table && e.index == tableIdx)
      return false;
  for (const FuncBody &fn : functions) {
    for (const Insn &ins : fn.insns) {
      if ((ins.opcode == op::TableSet || ins.opcode == op::TableFill ||
           ins.opcode == op::TableGrow) &&
          static_cast<uint32_t>(ins.imm) == tableIdx)
        return false;
      if ((ins.opcode == op::TableInit && static_cast<uint32_t>(ins.imm2) == tableIdx) ||
          (ins.opcode == op::TableCopy && static_cast<uint32_t>(ins.imm) == tableIdx))
        return false;
    }
  }
  return true;
}

std::vector<DataString> Module::extractStrings(unsigned minLen) const {
  std::vector<DataString> out;
  for (uint32_t si = 0; si < dataSegments.size(); ++si) {
    const DataSegment &seg = dataSegments[si];
    if (seg.passive)
      continue;
    auto base = evalConstU64(seg.offset);
    if (!base)
      continue;
    size_t i = 0;
    while (i < seg.bytes.size()) {
      size_t start = i;
      while (i < seg.bytes.size() &&
             (seg.bytes[i] >= 0x20 && seg.bytes[i] < 0x7F))
        ++i;
      if (i - start >= minLen) {
        std::string s(reinterpret_cast<const char *>(seg.bytes.data() + start),
                      i - start);
        out.push_back({*base + start, si, std::move(s)});
      }
      if (i == start)
        ++i;
    }
  }
  return out;
}

std::optional<uint32_t> Module::findStackPointerGlobal() const {
  // 1. Explicit name (`__stack_pointer` in name section or export).
  for (uint32_t g = 0; g < totalGlobalCount(); ++g) {
    if (!isGlobalMutable(g))
      continue;
    auto vt = globalValType(g);
    if (!vt || (*vt != ValType::I32 && *vt != ValType::I64))
      continue;
    std::string nm = globalDisplayName(g);
    if (nm == "__stack_pointer" || nm == "$__stack_pointer")
      return g;
  }
  // 2. Pattern heuristic: mutable i32 global decremented at function entry
  // (`global.get g; i32.const K; i32.sub; local.tee _; global.set g`).
  std::map<uint32_t, unsigned> votes;
  for (const FuncBody &fn : functions) {
    for (size_t i = 0; i + 4 < fn.insns.size() && i < 16; ++i) {
      if (fn.insns[i].opcode == op::GlobalGet &&
          fn.insns[i + 1].opcode == op::I32Const &&
          fn.insns[i + 2].opcode == op::I32Sub &&
          (fn.insns[i + 3].opcode == op::LocalTee ||
           fn.insns[i + 3].opcode == op::LocalSet)) {
        uint32_t g = static_cast<uint32_t>(fn.insns[i].imm);
        if (isGlobalMutable(g)) {
          for (size_t j = i + 3; j < std::min(fn.insns.size(), i + 8); ++j) {
            if (fn.insns[j].opcode == op::GlobalSet &&
                static_cast<uint32_t>(fn.insns[j].imm) == g) {
              votes[g]++;
              break;
            }
          }
        }
      }
    }
  }
  uint32_t best = 0;
  unsigned bestCount = 0;
  for (const auto &[g, cnt] : votes) {
    if (cnt > bestCount) {
      best = g;
      bestCount = cnt;
    }
  }
  if (bestCount > 0)
    return best;
  // 3. Fallback: mutable i32 global 0 initialized to >= 4096.
  if (importedGlobalCount == 0 && !globals.empty() && globals[0].isMutable &&
      globals[0].type == ValType::I32) {
    if (auto init = evalConstU64(globals[0].init); init && *init >= 4096)
      return 0;
  }
  return std::nullopt;
}
