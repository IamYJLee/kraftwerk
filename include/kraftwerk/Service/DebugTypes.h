//===- DebugTypes.h - Struct layouts from debug info -------------*- C++ -*-===//
//
// Where a field a parameter points to lives: `b->len`, `b->hdr.len`,
// `b->hdr->len`, from the binary's DWARF (or a local separate debug file
// under /usr/lib/debug/.build-id). Used by the CVE matcher for guards on
// struct fields (lib/Service/CVE.cpp).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_DEBUGTYPES_H
#define KRAFTWERK_SERVICE_DEBUGTYPES_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace kraftwerk::service {

/// One step of an access path: "->name" (through a pointer: a new load) or
/// ".name" (a member of the same object).
struct PathStep {
  bool arrow = true;
  std::string name;
};

/// A field reached from a pointer parameter: the loads it takes, each at
/// the previous load's value (the first at the parameter) plus `offsets[i]`,
/// the last one the field itself; its size and signedness.
struct FieldLayout {
  std::vector<uint64_t> offsets;
  unsigned bytes = 0;      // the field's type size (a bitfield: its declared type)
  bool isSigned = false;
  unsigned bitOffset = 0;  // a bitfield: its first bit within offsets.back()
  unsigned bits = 0;       // a bitfield: its width; 0: a whole field
  uint64_t totalBytes = 0; // sizeof the member (arrays: all elements)
  std::string type;   // the field's type name
  std::string source; // "DWARF", "DWARF (debug file PATH)"
  std::string assumed; // the #if choices a computed layout assumes ("" for DWARF)
};

/// Resolves `steps` from parameter `paramIndex` of `function` (its DWARF
/// subprogram; else the struct named by `paramType`, "struct foo *" or a
/// typedef). nullopt with `why` set when there is no debug info, no such
/// field, a bitfield, ...
std::optional<FieldLayout> fieldLayout(llvm::StringRef binaryPath, llvm::StringRef function,
                                       unsigned paramIndex, llvm::StringRef paramType,
                                       llvm::ArrayRef<PathStep> steps, std::string &why);

} // namespace kraftwerk::service

#endif
