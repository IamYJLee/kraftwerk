//===- DebugTypes.cpp - Struct layouts from debug info ---------------------===//

#include "kraftwerk/Service/DebugTypes.h"

#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/DebugInfo/DWARF/DWARFContext.h"
#include "llvm/DebugInfo/DWARF/DWARFDie.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::service;

namespace {
/// The type behind typedefs and qualifiers.
DWARFDie strip(DWARFDie t) {
  for (unsigned i = 0; t && i < 32; ++i) {
    dwarf::Tag tag = t.getTag();
    if (tag != dwarf::DW_TAG_typedef && tag != dwarf::DW_TAG_const_type &&
        tag != dwarf::DW_TAG_volatile_type && tag != dwarf::DW_TAG_restrict_type &&
        tag != dwarf::DW_TAG_atomic_type)
      break;
    t = t.getAttributeValueAsReferencedDie(dwarf::DW_AT_type);
  }
  return t;
}

bool isRecord(DWARFDie t) {
  return t && (t.getTag() == dwarf::DW_TAG_structure_type || t.getTag() == dwarf::DW_TAG_union_type ||
               t.getTag() == dwarf::DW_TAG_class_type);
}

/// A declaration-only struct ("struct foo;") resolved to its definition.
DWARFDie definition(DWARFContext &ctx, DWARFDie t) {
  if (!isRecord(t) || !t.find(dwarf::DW_AT_declaration))
    return t;
  const char *name = t.getShortName();
  if (!name)
    return t;
  for (const auto &cu : ctx.compile_units())
    for (const DWARFDebugInfoEntry &e : cu->dies()) {
      DWARFDie d(cu.get(), &e);
      if (d.getTag() == t.getTag() && !d.find(dwarf::DW_AT_declaration) && d.getShortName() &&
          StringRef(d.getShortName()) == name)
        return d;
    }
  return t;
}

std::unique_ptr<MemoryBuffer> debugFileFor(const object::ObjectFile &obj, std::string &where) {
  // A separate debug file by build id (local only).
  auto *elf = dyn_cast<object::ELFObjectFileBase>(&obj);
  if (!elf)
    return nullptr;
  for (const object::SectionRef &sec : obj.sections()) {
    auto name = sec.getName();
    if (!name || *name != ".note.gnu.build-id")
      continue;
    auto data = sec.getContents();
    if (!data || data->size() < 16)
      continue;
    // namesz, descsz, type, "GNU\0", desc
    uint32_t namesz = support::endian::read32le(data->data());
    uint32_t descsz = support::endian::read32le(data->data() + 4);
    size_t off = 12 + ((namesz + 3) & ~3u);
    if (off + descsz > data->size() || descsz < 2)
      continue;
    std::string hex = toHex(StringRef(data->data() + off, descsz), /*LowerCase=*/true);
    std::string path = "/usr/lib/debug/.build-id/" + hex.substr(0, 2) + "/" + hex.substr(2) + ".debug";
    if (auto buf = MemoryBuffer::getFile(path)) {
      where = path;
      return std::move(*buf);
    }
  }
  return nullptr;
}
} // namespace

std::optional<FieldLayout> service::fieldLayout(StringRef binaryPath, StringRef function,
                                                unsigned paramIndex, StringRef paramType,
                                                ArrayRef<PathStep> steps, std::string &why) {
  auto buf = MemoryBuffer::getFile(binaryPath, false, false);
  if (!buf) {
    why = "cannot read the binary";
    return std::nullopt;
  }
  auto obj = object::ObjectFile::createObjectFile((*buf)->getMemBufferRef());
  if (!obj) {
    consumeError(obj.takeError());
    why = "not an object file";
    return std::nullopt;
  }
  std::unique_ptr<MemoryBuffer> debugBuf;
  std::unique_ptr<object::ObjectFile> debugObj;
  const object::ObjectFile *src = obj->get();
  std::string where = "DWARF";
  bool hasDebug = false;
  for (const object::SectionRef &sec : src->sections())
    if (auto n = sec.getName(); n && (*n == ".debug_info" || *n == "__debug_info"))
      hasDebug = true;
  if (!hasDebug) {
    std::string file;
    debugBuf = debugFileFor(*src, file);
    if (debugBuf) {
      auto d = object::ObjectFile::createObjectFile(debugBuf->getMemBufferRef());
      if (d) {
        debugObj = std::move(*d);
        src = debugObj.get();
        where = "DWARF (debug file " + file + ")";
        hasDebug = true;
      } else {
        consumeError(d.takeError());
      }
    }
  }
  if (!hasDebug) {
    why = "no debug info (no DWARF in the binary or a local debug file)";
    return std::nullopt;
  }
  std::unique_ptr<DWARFContext> ctx = DWARFContext::create(*src);

  // The parameter's type: from the function's subprogram, else by name.
  DWARFDie type;
  for (const auto &cu : ctx->compile_units()) {
    for (const DWARFDebugInfoEntry &e : cu->dies()) {
      DWARFDie d(cu.get(), &e);
      if (d.getTag() != dwarf::DW_TAG_subprogram || !d.getShortName() ||
          StringRef(d.getShortName()) != function || !d.hasChildren())
        continue;
      unsigned i = 0;
      for (DWARFDie c : d.children())
        if (c.getTag() == dwarf::DW_TAG_formal_parameter) {
          if (i++ == paramIndex) {
            type = c.getAttributeValueAsReferencedDie(dwarf::DW_AT_type);
            break;
          }
        }
      if (type)
        break;
    }
    if (type)
      break;
  }
  if (!type) {
    // "struct foo *" / "foo_t *": the struct or typedef of that name.
    StringRef t = paramType;
    t = t.trim().rtrim('*').trim();
    t.consume_front("const ");
    bool tagged = t.consume_front("struct ") || t.consume_front("union ");
    t = t.trim();
    for (const auto &cu : ctx->compile_units()) {
      for (const DWARFDebugInfoEntry &e : cu->dies()) {
        DWARFDie d(cu.get(), &e);
        bool kind = tagged ? isRecord(d) : d.getTag() == dwarf::DW_TAG_typedef || isRecord(d);
        if (kind && d.getShortName() && StringRef(d.getShortName()) == t) {
          type = d;
          break;
        }
      }
      if (type)
        break;
    }
    if (!type) {
      why = "no type for parameter " + std::to_string(paramIndex + 1) + " of " + function.str() +
            " in the debug info";
      return std::nullopt;
    }
    // A pointer was named; the record is what it points to.
    type = strip(type);
  } else {
    type = strip(type);
    if (type.getTag() != dwarf::DW_TAG_pointer_type) {
      why = "parameter " + std::to_string(paramIndex + 1) + " is not a pointer";
      return std::nullopt;
    }
    type = strip(type.getAttributeValueAsReferencedDie(dwarf::DW_AT_type));
  }

  FieldLayout out;
  out.source = where;
  uint64_t off = 0;
  for (size_t si = 0; si < steps.size(); ++si) {
    const PathStep &st = steps[si];
    if (st.arrow && si > 0) {
      // Through the pointer the previous member holds: a new load.
      if (type.getTag() != dwarf::DW_TAG_pointer_type) {
        why = "'->" + st.name + "' after a member that is not a pointer";
        return std::nullopt;
      }
      out.offsets.push_back(off);
      off = 0;
      type = strip(type.getAttributeValueAsReferencedDie(dwarf::DW_AT_type));
    }
    type = definition(*ctx, type);
    if (!isRecord(type)) {
      why = "'" + st.name + "' is not in a struct";
      return std::nullopt;
    }
    DWARFDie member;
    for (DWARFDie c : type.children())
      if (c.getTag() == dwarf::DW_TAG_member && c.getShortName() && StringRef(c.getShortName()) == st.name)
        member = c;
    if (!member) {
      why = "no member '" + st.name + "' in " +
            (type.getShortName() ? std::string(type.getShortName()) : std::string("the struct"));
      return std::nullopt;
    }
    if (auto bs = member.find(dwarf::DW_AT_bit_size)) {
      // A bitfield (only as the last step): its bit position from the
      // record's start (DW_AT_data_bit_offset, DWARF 4+).
      auto dbo = member.find(dwarf::DW_AT_data_bit_offset);
      if (si + 1 != steps.size() || !dbo) {
        why = "'" + st.name + "' is a bitfield in a form not handled";
        return std::nullopt;
      }
      uint64_t pos = dbo->getAsUnsignedConstant().value_or(0);
      out.bits = unsigned(bs->getAsUnsignedConstant().value_or(0));
      out.bitOffset = unsigned(pos % 8);
      off += pos / 8;
    } else if (auto loc = member.find(dwarf::DW_AT_data_member_location)) {
      if (auto k = loc->getAsUnsignedConstant())
        off += *k;
      else {
        why = "'" + st.name + "' has a computed location";
        return std::nullopt;
      }
    }
    type = strip(member.getAttributeValueAsReferencedDie(dwarf::DW_AT_type));
    if (si + 1 == steps.size()) {
      // sizeof the member: the type's size, arrays element size times count
      std::function<uint64_t(DWARFDie)> sizeOf = [&](DWARFDie t) -> uint64_t {
        t = strip(t);
        if (!t)
          return 0;
        if (auto sz = t.find(dwarf::DW_AT_byte_size))
          return sz->getAsUnsignedConstant().value_or(0);
        if (t.getTag() == dwarf::DW_TAG_pointer_type)
          return src->getBytesInAddress();
        if (t.getTag() == dwarf::DW_TAG_array_type) {
          uint64_t n = 1;
          for (DWARFDie sub : t.children())
            if (sub.getTag() == dwarf::DW_TAG_subrange_type) {
              if (auto c = sub.find(dwarf::DW_AT_count))
                n *= c->getAsUnsignedConstant().value_or(0);
              else if (auto ub = sub.find(dwarf::DW_AT_upper_bound))
                n *= ub->getAsUnsignedConstant().value_or(0) + 1;
            }
          return n * sizeOf(t.getAttributeValueAsReferencedDie(dwarf::DW_AT_type));
        }
        return 0;
      };
      out.totalBytes = sizeOf(type);
    }
  }
  out.offsets.push_back(off);
  // The field's size and signedness.
  DWARFDie base = type;
  if (base.getTag() == dwarf::DW_TAG_enumeration_type)
    if (DWARFDie u = base.getAttributeValueAsReferencedDie(dwarf::DW_AT_type))
      base = strip(u);
  if (base.getTag() == dwarf::DW_TAG_pointer_type) {
    out.bytes = src->getBytesInAddress();
    out.isSigned = false;
    out.type = "pointer";
  } else if (base.getTag() == dwarf::DW_TAG_base_type || base.getTag() == dwarf::DW_TAG_enumeration_type) {
    if (auto sz = base.find(dwarf::DW_AT_byte_size))
      out.bytes = unsigned(sz->getAsUnsignedConstant().value_or(0));
    unsigned enc = 0;
    if (auto e = base.find(dwarf::DW_AT_encoding))
      enc = unsigned(e->getAsUnsignedConstant().value_or(0));
    out.isSigned = enc == dwarf::DW_ATE_signed || enc == dwarf::DW_ATE_signed_char ||
                   base.getTag() == dwarf::DW_TAG_enumeration_type;
    out.type = base.getShortName() ? base.getShortName() : "";
  } else if (out.totalBytes) {
    // An array or struct member: only its size is usable (sizeof).
    out.type = base.getShortName() ? base.getShortName() : "aggregate";
    return out;
  } else {
    why = "the field is not a number or a pointer";
    return std::nullopt;
  }
  if (!out.bytes || out.bytes > 8) {
    why = "the field's size is not 1-8 bytes";
    return std::nullopt;
  }
  return out;
}
