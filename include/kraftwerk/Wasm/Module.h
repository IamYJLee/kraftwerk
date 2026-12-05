//===- Module.h - WebAssembly binary module representation -------*- C++ -*-===//
//
// Owns the decoded representation of a WebAssembly binary module (Core 2.0 +
// sign-ext, non-trapping f2i, bulk-memory, multi-value, reference-types,
// tail-calls, and fixed-width SIMD). See docs/wasm-design.md.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_WASM_MODULE_H
#define KRAFTWERK_WASM_MODULE_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace kraftwerk::wasm {

enum class ValType : uint8_t {
  I32 = 0x7F,
  I64 = 0x7E,
  F32 = 0x7D,
  F64 = 0x7C,
  V128 = 0x7B,
  FuncRef = 0x70,
  ExternRef = 0x6F,
  Empty = 0x40, // void block type
};

inline const char *valTypeName(ValType t) {
  switch (t) {
  case ValType::I32:
    return "i32";
  case ValType::I64:
    return "i64";
  case ValType::F32:
    return "f32";
  case ValType::F64:
    return "f64";
  case ValType::V128:
    return "v128";
  case ValType::FuncRef:
    return "funcref";
  case ValType::ExternRef:
    return "externref";
  case ValType::Empty:
    return "void";
  }
  return "unknown";
}

/// Decoded opcode encoding:
///   0x0000..0x00FF : single-byte core opcodes
///   0xFC00..0xFCFF : 0xFC prefix (saturating truncs, bulk memory, table ops)
///   0xFD00..0xFDFF : 0xFD prefix (fixed-width SIMD, sub-opcodes 0..255)
namespace op {
constexpr uint16_t Unreachable = 0x00;
constexpr uint16_t Nop = 0x01;
constexpr uint16_t Block = 0x02;
constexpr uint16_t Loop = 0x03;
constexpr uint16_t If = 0x04;
constexpr uint16_t Else = 0x05;
constexpr uint16_t End = 0x0B;
constexpr uint16_t Br = 0x0C;
constexpr uint16_t BrIf = 0x0D;
constexpr uint16_t BrTable = 0x0E;
constexpr uint16_t Return = 0x0F;
constexpr uint16_t Call = 0x10;
constexpr uint16_t CallIndirect = 0x11;
constexpr uint16_t ReturnCall = 0x12;
constexpr uint16_t ReturnCallIndirect = 0x13;
constexpr uint16_t Drop = 0x1A;
constexpr uint16_t Select = 0x1B;
constexpr uint16_t SelectT = 0x1C;
constexpr uint16_t LocalGet = 0x20;
constexpr uint16_t LocalSet = 0x21;
constexpr uint16_t LocalTee = 0x22;
constexpr uint16_t GlobalGet = 0x23;
constexpr uint16_t GlobalSet = 0x24;
constexpr uint16_t TableGet = 0x25;
constexpr uint16_t TableSet = 0x26;

constexpr uint16_t I32Load = 0x28;
constexpr uint16_t I64Load = 0x29;
constexpr uint16_t F32Load = 0x2A;
constexpr uint16_t F64Load = 0x2B;
constexpr uint16_t I32Load8S = 0x2C;
constexpr uint16_t I32Load8U = 0x2D;
constexpr uint16_t I32Load16S = 0x2E;
constexpr uint16_t I32Load16U = 0x2F;
constexpr uint16_t I64Load8S = 0x30;
constexpr uint16_t I64Load8U = 0x31;
constexpr uint16_t I64Load16S = 0x32;
constexpr uint16_t I64Load16U = 0x33;
constexpr uint16_t I64Load32S = 0x34;
constexpr uint16_t I64Load32U = 0x35;
constexpr uint16_t I32Store = 0x36;
constexpr uint16_t I64Store = 0x37;
constexpr uint16_t F32Store = 0x38;
constexpr uint16_t F64Store = 0x39;
constexpr uint16_t I32Store8 = 0x3A;
constexpr uint16_t I32Store16 = 0x3B;
constexpr uint16_t I64Store8 = 0x3C;
constexpr uint16_t I64Store16 = 0x3D;
constexpr uint16_t I64Store32 = 0x3E;
constexpr uint16_t MemorySize = 0x3F;
constexpr uint16_t MemoryGrow = 0x40;

constexpr uint16_t I32Const = 0x41;
constexpr uint16_t I64Const = 0x42;
constexpr uint16_t F32Const = 0x43;
constexpr uint16_t F64Const = 0x44;

constexpr uint16_t I32Eqz = 0x45;
constexpr uint16_t I32Eq = 0x46;
constexpr uint16_t I32Ne = 0x47;
constexpr uint16_t I32LtS = 0x48;
constexpr uint16_t I32LtU = 0x49;
constexpr uint16_t I32GtS = 0x4A;
constexpr uint16_t I32GtU = 0x4B;
constexpr uint16_t I32LeS = 0x4C;
constexpr uint16_t I32LeU = 0x4D;
constexpr uint16_t I32GeS = 0x4E;
constexpr uint16_t I32GeU = 0x4F;

constexpr uint16_t I64Eqz = 0x50;
constexpr uint16_t I64Eq = 0x51;
constexpr uint16_t I64Ne = 0x52;
constexpr uint16_t I64LtS = 0x53;
constexpr uint16_t I64LtU = 0x54;
constexpr uint16_t I64GtS = 0x55;
constexpr uint16_t I64GtU = 0x56;
constexpr uint16_t I64LeS = 0x57;
constexpr uint16_t I64LeU = 0x58;
constexpr uint16_t I64GeS = 0x59;
constexpr uint16_t I64GeU = 0x5A;

constexpr uint16_t F32Eq = 0x5B;
constexpr uint16_t F32Ne = 0x5C;
constexpr uint16_t F32Lt = 0x5D;
constexpr uint16_t F32Gt = 0x5E;
constexpr uint16_t F32Le = 0x5F;
constexpr uint16_t F32Ge = 0x60;

constexpr uint16_t F64Eq = 0x61;
constexpr uint16_t F64Ne = 0x62;
constexpr uint16_t F64Lt = 0x63;
constexpr uint16_t F64Gt = 0x64;
constexpr uint16_t F64Le = 0x65;
constexpr uint16_t F64Ge = 0x66;

constexpr uint16_t I32Clz = 0x67;
constexpr uint16_t I32Ctz = 0x68;
constexpr uint16_t I32Popcnt = 0x69;
constexpr uint16_t I32Add = 0x6A;
constexpr uint16_t I32Sub = 0x6B;
constexpr uint16_t I32Mul = 0x6C;
constexpr uint16_t I32DivS = 0x6D;
constexpr uint16_t I32DivU = 0x6E;
constexpr uint16_t I32RemS = 0x6F;
constexpr uint16_t I32RemU = 0x70;
constexpr uint16_t I32And = 0x71;
constexpr uint16_t I32Or = 0x72;
constexpr uint16_t I32Xor = 0x73;
constexpr uint16_t I32Shl = 0x74;
constexpr uint16_t I32ShrS = 0x75;
constexpr uint16_t I32ShrU = 0x76;
constexpr uint16_t I32Rotl = 0x77;
constexpr uint16_t I32Rotr = 0x78;

constexpr uint16_t I64Clz = 0x79;
constexpr uint16_t I64Ctz = 0x7A;
constexpr uint16_t I64Popcnt = 0x7B;
constexpr uint16_t I64Add = 0x7C;
constexpr uint16_t I64Sub = 0x7D;
constexpr uint16_t I64Mul = 0x7E;
constexpr uint16_t I64DivS = 0x7F;
constexpr uint16_t I64DivU = 0x80;
constexpr uint16_t I64RemS = 0x81;
constexpr uint16_t I64RemU = 0x82;
constexpr uint16_t I64And = 0x83;
constexpr uint16_t I64Or = 0x84;
constexpr uint16_t I64Xor = 0x85;
constexpr uint16_t I64Shl = 0x86;
constexpr uint16_t I64ShrS = 0x87;
constexpr uint16_t I64ShrU = 0x88;
constexpr uint16_t I64Rotl = 0x89;
constexpr uint16_t I64Rotr = 0x8A;

constexpr uint16_t F32Abs = 0x8B;
constexpr uint16_t F32Neg = 0x8C;
constexpr uint16_t F32Ceil = 0x8D;
constexpr uint16_t F32Floor = 0x8E;
constexpr uint16_t F32Trunc = 0x8F;
constexpr uint16_t F32Nearest = 0x90;
constexpr uint16_t F32Sqrt = 0x91;
constexpr uint16_t F32Add = 0x92;
constexpr uint16_t F32Sub = 0x93;
constexpr uint16_t F32Mul = 0x94;
constexpr uint16_t F32Div = 0x95;
constexpr uint16_t F32Min = 0x96;
constexpr uint16_t F32Max = 0x97;
constexpr uint16_t F32Copysign = 0x98;

constexpr uint16_t F64Abs = 0x99;
constexpr uint16_t F64Neg = 0x9A;
constexpr uint16_t F64Ceil = 0x9B;
constexpr uint16_t F64Floor = 0x9C;
constexpr uint16_t F64Trunc = 0x9D;
constexpr uint16_t F64Nearest = 0x9E;
constexpr uint16_t F64Sqrt = 0x9F;
constexpr uint16_t F64Add = 0xA0;
constexpr uint16_t F64Sub = 0xA1;
constexpr uint16_t F64Mul = 0xA2;
constexpr uint16_t F64Div = 0xA3;
constexpr uint16_t F64Min = 0xA4;
constexpr uint16_t F64Max = 0xA5;
constexpr uint16_t F64Copysign = 0xA6;

constexpr uint16_t I32WrapI64 = 0xA7;
constexpr uint16_t I32TruncF32S = 0xA8;
constexpr uint16_t I32TruncF32U = 0xA9;
constexpr uint16_t I32TruncF64S = 0xAA;
constexpr uint16_t I32TruncF64U = 0xAB;
constexpr uint16_t I64ExtendI32S = 0xAC;
constexpr uint16_t I64ExtendI32U = 0xAD;
constexpr uint16_t I64TruncF32S = 0xAE;
constexpr uint16_t I64TruncF32U = 0xAF;
constexpr uint16_t I64TruncF64S = 0xB0;
constexpr uint16_t I64TruncF64U = 0xB1;
constexpr uint16_t F32ConvertI32S = 0xB2;
constexpr uint16_t F32ConvertI32U = 0xB3;
constexpr uint16_t F32ConvertI64S = 0xB4;
constexpr uint16_t F32ConvertI64U = 0xB5;
constexpr uint16_t F32DemoteF64 = 0xB6;
constexpr uint16_t F64ConvertI32S = 0xB7;
constexpr uint16_t F64ConvertI32U = 0xB8;
constexpr uint16_t F64ConvertI64S = 0xB9;
constexpr uint16_t F64ConvertI64U = 0xBA;
constexpr uint16_t F64PromoteF32 = 0xBB;
constexpr uint16_t I32ReinterpretF32 = 0xBC;
constexpr uint16_t I64ReinterpretF64 = 0xBD;
constexpr uint16_t F32ReinterpretI32 = 0xBE;
constexpr uint16_t F64ReinterpretI64 = 0xBF;

constexpr uint16_t I32Extend8S = 0xC0;
constexpr uint16_t I32Extend16S = 0xC1;
constexpr uint16_t I64Extend8S = 0xC2;
constexpr uint16_t I64Extend16S = 0xC3;
constexpr uint16_t I64Extend32S = 0xC4;

constexpr uint16_t RefNull = 0xD0;
constexpr uint16_t RefIsNull = 0xD1;
constexpr uint16_t RefFunc = 0xD2;

// 0xFC prefix
constexpr uint16_t PrefixFC = 0xFC00;
constexpr uint16_t I32TruncSatF32S = 0xFC00;
constexpr uint16_t I32TruncSatF32U = 0xFC01;
constexpr uint16_t I32TruncSatF64S = 0xFC02;
constexpr uint16_t I32TruncSatF64U = 0xFC03;
constexpr uint16_t I64TruncSatF32S = 0xFC04;
constexpr uint16_t I64TruncSatF32U = 0xFC05;
constexpr uint16_t I64TruncSatF64S = 0xFC06;
constexpr uint16_t I64TruncSatF64U = 0xFC07;
constexpr uint16_t MemoryInit = 0xFC08;
constexpr uint16_t DataDrop = 0xFC09;
constexpr uint16_t MemoryCopy = 0xFC0A;
constexpr uint16_t MemoryFill = 0xFC0B;
constexpr uint16_t TableInit = 0xFC0C;
constexpr uint16_t ElemDrop = 0xFC0D;
constexpr uint16_t TableCopy = 0xFC0E;
constexpr uint16_t TableGrow = 0xFC0F;
constexpr uint16_t TableSize = 0xFC10;
constexpr uint16_t TableFill = 0xFC11;

// 0xFD prefix (fixed-width SIMD)
constexpr uint16_t PrefixFD = 0xFD00;
constexpr uint16_t V128Load = 0xFD00;
constexpr uint16_t V128Store = 0xFD0B;
constexpr uint16_t V128Const = 0xFD0C;
constexpr uint16_t I8x16Shuffle = 0xFD0D;
constexpr uint16_t I8x16Splat = 0xFD0F;
constexpr uint16_t I16x8Splat = 0xFD10;
constexpr uint16_t I32x4Splat = 0xFD11;
constexpr uint16_t I64x2Splat = 0xFD12;
constexpr uint16_t F32x4Splat = 0xFD13;
constexpr uint16_t F64x2Splat = 0xFD14;
constexpr uint16_t V128Not = 0xFD4D;
constexpr uint16_t V128And = 0xFD4E;
constexpr uint16_t V128AndNot = 0xFD4F;
constexpr uint16_t V128Or = 0xFD50;
constexpr uint16_t V128Xor = 0xFD51;
constexpr uint16_t V128Bitselect = 0xFD52;
constexpr uint16_t V128AnyTrue = 0xFD53;
constexpr uint16_t I32x4Add = 0xFDAE;
constexpr uint16_t I32x4Sub = 0xFDB1;
constexpr uint16_t I32x4Mul = 0xFDB5;
constexpr uint16_t F32x4Add = 0xFDE4;
constexpr uint16_t F32x4Sub = 0xFDE5;
constexpr uint16_t F32x4Mul = 0xFDE6;
constexpr uint16_t F32x4Div = 0xFDE7;
} // namespace op

struct FuncType {
  std::vector<ValType> params;
  std::vector<ValType> results;

  bool operator==(const FuncType &o) const {
    return params == o.params && results == o.results;
  }
  std::string format() const;
};

struct Limits {
  uint64_t min = 0;
  uint64_t max = 0;
  bool hasMax = false;
  bool memory64 = false;
};

enum class ExternKind : uint8_t {
  Func = 0,
  Table = 1,
  Memory = 2,
  Global = 3,
};

struct Import {
  std::string module;
  std::string name;
  ExternKind kind = ExternKind::Func;
  uint32_t typeIdx = 0;                 // Func
  ValType elemType = ValType::FuncRef;  // Table
  ValType globalType = ValType::I32;    // Global
  bool globalMutable = false;           // Global
  Limits limits;                        // Table, Memory
};

struct Export {
  std::string name;
  ExternKind kind = ExternKind::Func;
  uint32_t index = 0;
};

struct Table {
  ValType elemType = ValType::FuncRef;
  Limits limits;
};

struct Memory {
  Limits limits;
};

struct BrTableData {
  std::vector<uint32_t> targets;
  uint32_t defaultTarget = 0;
};

/// A single decoded WebAssembly instruction.
/// Immediates:
///   - block/loop/if: imm = s33 blocktype (-64 = void, negative = ValType byte, >=0 = typeIdx)
///   - br/br_if/local.*/global.*/call/ref.func/table.get/set: imm = index/depth
///   - br_table: imm = index into FuncBody::brTables
///   - call_indirect/return_call_indirect: imm = typeIdx, imm2 = tableIdx
///   - load/store: imm = memarg offset, imm2 = (memIdx << 32) | alignLog2
///   - v128.load*_lane / store*_lane: imm = offset, imm2 = (lane << 48) | (memIdx << 32) | alignLog2
///   - i32.const/i64.const: imm = signed value
///   - f32.const/f64.const: imm = raw IEEE-754 bits (uint32/uint64)
///   - v128.const / i8x16.shuffle: imm = index into FuncBody::v128Imms
///   - extract_lane / replace_lane: imm = lane index
///   - memory.copy / table.copy / memory.init / table.init: imm = arg0, imm2 = arg1
///   - select_t: imm = ValType byte (first result type)
struct Insn {
  uint32_t offset = 0;
  uint32_t size = 0;
  uint16_t opcode = 0;
  uint16_t flags = 0;
  int64_t imm = 0;
  uint64_t imm2 = 0;

  uint32_t memAlign() const { return static_cast<uint32_t>(imm2 & 0xFFFFFFFFu); }
  uint32_t memIdx() const { return static_cast<uint32_t>((imm2 >> 32) & 0xFFFFu); }
  uint8_t laneIdx() const { return static_cast<uint8_t>((imm2 >> 48) & 0xFFu); }
};

struct Global {
  ValType type = ValType::I32;
  bool isMutable = false;
  std::vector<Insn> init;
  std::vector<std::array<uint8_t, 16>> v128Imms;
};

struct ElemSegment {
  enum class Mode : uint8_t { Active, Passive, Declarative };
  Mode mode = Mode::Active;
  uint32_t tableIdx = 0;
  ValType elemType = ValType::FuncRef;
  std::vector<Insn> offset;
  /// Function indices (std::nullopt = ref.null).
  std::vector<std::optional<uint32_t>> funcIndices;
};

struct DataSegment {
  bool passive = false;
  uint32_t memIdx = 0;
  uint32_t fileOffset = 0;
  std::vector<Insn> offset;
  std::vector<uint8_t> bytes;
};

struct FuncBody {
  uint32_t funcIdx = 0; // global function index (imports come first)
  uint32_t typeIdx = 0;
  uint32_t fileOffset = 0;
  uint32_t byteSize = 0;
  std::vector<ValType> locals; // non-parameter locals, expanded
  std::vector<Insn> insns;
  std::vector<BrTableData> brTables;
  std::vector<std::array<uint8_t, 16>> v128Imms;
};

struct CustomSection {
  std::string name;
  uint32_t fileOffset = 0;
  std::vector<uint8_t> bytes;
};

struct NameSection {
  std::string moduleName;
  std::map<uint32_t, std::string> funcNames;
  std::map<uint32_t, std::map<uint32_t, std::string>> localNames;
  std::map<uint32_t, std::string> globalNames;
  std::map<uint32_t, std::string> dataNames;
  std::map<uint32_t, std::string> tableNames;
  std::map<uint32_t, std::string> memNames;
};

struct DataString {
  uint64_t addr = 0;
  uint32_t segIdx = 0;
  std::string value;
};

struct Module {
  uint32_t version = 1;
  uint32_t fileSize = 0;

  std::vector<FuncType> types;
  std::vector<Import> imports;
  std::vector<uint32_t> funcTypeIndices; // defined functions only
  std::vector<Table> tables;             // defined tables
  std::vector<Memory> memories;          // defined memories
  std::vector<Global> globals;           // defined globals
  std::vector<Export> exports;
  std::optional<uint32_t> startFunc;
  std::vector<ElemSegment> elements;
  std::vector<FuncBody> functions;       // defined functions, parallel to funcTypeIndices
  std::vector<DataSegment> dataSegments;
  std::optional<uint32_t> dataCount;
  std::vector<CustomSection> customSections;
  NameSection names;
  std::vector<std::string> warnings;

  // Derived indexes built at decode time
  uint32_t importedFuncCount = 0;
  uint32_t importedTableCount = 0;
  uint32_t importedMemoryCount = 0;
  uint32_t importedGlobalCount = 0;

  std::vector<uint32_t> importFuncIndices;   // indices into `imports`
  std::vector<uint32_t> importGlobalIndices; // indices into `imports`
  std::vector<uint32_t> importTableIndices;  // indices into `imports`
  std::vector<uint32_t> importMemoryIndices; // indices into `imports`
  std::map<uint32_t, std::string> exportFuncNames;
  std::map<uint32_t, std::string> exportGlobalNames;

  uint32_t totalFuncCount() const {
    return importedFuncCount + static_cast<uint32_t>(functions.size());
  }
  uint32_t totalGlobalCount() const {
    return importedGlobalCount + static_cast<uint32_t>(globals.size());
  }
  uint32_t totalTableCount() const {
    return importedTableCount + static_cast<uint32_t>(tables.size());
  }
  uint32_t totalMemoryCount() const {
    return importedMemoryCount + static_cast<uint32_t>(memories.size());
  }

  bool isImportedFunc(uint32_t funcIdx) const {
    return funcIdx < importedFuncCount;
  }
  const Import *importedFunc(uint32_t funcIdx) const;
  const FuncBody *funcBody(uint32_t funcIdx) const;
  const FuncType *funcType(uint32_t funcIdx) const;
  std::optional<ValType> globalValType(uint32_t globalIdx) const;
  bool isGlobalMutable(uint32_t globalIdx) const;

  /// Human-readable display name: export name > name section > import > func_N.
  std::string funcDisplayName(uint32_t funcIdx) const;
  std::string globalDisplayName(uint32_t globalIdx) const;
  std::string localDisplayName(uint32_t funcIdx, uint32_t localIdx) const;

  /// Resolves a function by decimal/hex index, display name, export name, or
  /// name-section symbol.
  std::optional<uint32_t> findFunc(llvm::StringRef query) const;

  /// Evaluates a constant init expression (i32/i64 const, immutable global.get,
  /// extended const add/sub/mul) to a 64-bit integer.
  std::optional<uint64_t> evalConstU64(llvm::ArrayRef<Insn> expr) const;

  /// Reads bytes from active data segments at linear address `addr` in memory
  /// `memIdx`. Returns std::nullopt if any byte is not covered by an active
  /// segment.
  std::optional<std::vector<uint8_t>> readDataBytes(uint64_t addr, size_t len,
                                                    uint32_t memIdx = 0) const;

  /// Resolves static table entry `elemIdx` in `tableIdx` from active element
  /// segments (only when the table has no runtime mutations if checked by
  /// caller).
  std::optional<uint32_t> tableFuncAt(uint32_t tableIdx, uint32_t elemIdx) const;

  /// Returns true if any function contains a `table.set`, `table.init`, or
  /// `table.fill` targeting `tableIdx` (or if the table is imported/exported).
  bool isTableImmutable(uint32_t tableIdx) const;

  /// Printable ASCII strings (>= minLen) found in active data segments.
  std::vector<DataString> extractStrings(unsigned minLen = 4) const;

  /// Heuristic detection of the LLVM/Emscripten `__stack_pointer` global.
  std::optional<uint32_t> findStackPointerGlobal() const;
};

} // namespace kraftwerk::wasm

#endif
