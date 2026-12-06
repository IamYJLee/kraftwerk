#include "kraftwerk/Support/BinaryImage.h"

#include <set>

#include "llvm/Object/COFF.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Object/MachO.h"
#include "llvm/Object/MachOUniversal.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"

#include <functional>
#include "llvm/BinaryFormat/Magic.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Object/ObjectFile.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/MemoryBuffer.h"

#include <Zydis/Zydis.h>
#include <cstring>

#include <algorithm>

using namespace llvm;
using namespace llvm::object;

static std::string &preferredSliceName() {
  static std::string name;
  return name;
}
void kraftwerk::BinaryImage::setPreferredSlice(StringRef arch) {
  preferredSliceName() = arch.str();
}

namespace kraftwerk {

static void addSection(BinaryImage::Segment &seg, const SectionRef &sec) {
  seg.addr = sec.getAddress();
  seg.executable = sec.isText();
  seg.writable = sec.isData() || sec.isBSS();
  seg.bytes.assign(sec.getSize(), 0);
  if (!sec.isBSS() && !sec.isVirtual())
    if (auto contents = sec.getContents())
      std::copy(contents->begin(), contents->end(), seg.bytes.begin());
}

/// A copy of the PE file `in` with every data directory whose range does
/// not fit in SizeOfImage cleared, or null if nothing needed clearing.
static std::unique_ptr<MemoryBuffer> sanitizePE(const MemoryBuffer &in) {
  StringRef d = in.getBuffer();
  auto rd16 = [&](size_t o) { return support::endian::read16le(d.data() + o); };
  auto rd32 = [&](size_t o) { return support::endian::read32le(d.data() + o); };
  if (d.size() < 0x40 || !d.starts_with("MZ"))
    return nullptr;
  size_t pe = rd32(0x3c);
  if (pe + 24 + 112 > d.size() || d.substr(pe, 4) != StringRef("PE\0\0", 4))
    return nullptr;
  size_t opt = pe + 24;
  bool plus = rd16(opt) == COFF::PE32Header::PE32_PLUS;
  size_t numOff = opt + (plus ? 108 : 92);
  if (numOff + 4 > d.size())
    return nullptr;
  uint32_t sizeOfImage = rd32(opt + 56);
  uint32_t num = std::min<uint32_t>(rd32(numOff), 16);
  auto out = WritableMemoryBuffer::getNewUninitMemBuffer(d.size(),
                                                         in.getBufferIdentifier());
  std::memcpy(out->getBufferStart(), d.data(), d.size());
  bool changed = false;
  for (uint32_t i = 0; i < num; ++i) {
    size_t e = numOff + 4 + 8 * i;
    if (e + 8 > d.size())
      break;
    uint64_t rva = rd32(e), size = rd32(e + 4);
    // The security directory holds a file offset, not an RVA.
    if (i == COFF::CERTIFICATE_TABLE || rva + size <= sizeOfImage)
      continue;
    std::memset(out->getBufferStart() + e, 0, 8);
    changed = true;
  }
  if (!changed)
    return nullptr;
  return out;
}

/// PE function starts: exports and the x64 exception directory (.pdata).
/// Chained unwind entries describe split-off parts of a function (cold code,
/// funclets), not entries, and are skipped.
void BinaryImage::addPEFunctions(BinaryImage &img, const COFFObjectFile &coff) {
  uint64_t base = coff.getImageBase();
  img.peBase = base;
  for (const ExportDirectoryEntryRef &e : coff.export_directories()) {
    bool fwd = false;
    uint32_t rva = 0, ordinal = 0;
    StringRef name;
    Export ex;
    if (!errorToBool(e.getSymbolName(name)))
      ex.name = name.str();
    if (!errorToBool(e.getOrdinal(ordinal)))
      ex.ordinal = ordinal;
    if (!errorToBool(e.isForwarder(fwd)) && fwd) {
      StringRef to;
      if (!errorToBool(e.getForwardTo(to)))
        ex.forwarder = to.str();
      img.exportList.push_back(std::move(ex));
      continue;
    }
    if (errorToBool(e.getExportRVA(rva)) || rva == 0)
      continue;
    ex.addr = base + rva;
    img.exportList.push_back(std::move(ex));
    if (!errorToBool(e.getSymbolName(name)) && !name.empty() &&
        img.symbols.try_emplace(name, base + rva).second)
      img.byAddr.push_back({base + rva, name.str()});
    img.funcs.push_back(base + rva);
  }
  const data_directory *dir = coff.getDataDirectory(COFF::EXCEPTION_TABLE);
  if (!dir || dir->Size == 0 || coff.getMachine() != COFF::IMAGE_FILE_MACHINE_AMD64)
    return;
  img.peExceptionRVA = dir->RelativeVirtualAddress;
  img.peExceptionSize = dir->Size;
  img.addExceptionTableFunctions();
}

void BinaryImage::addExceptionTableFunctions() {
  if (!peBase || !peExceptionRVA || !peExceptionSize)
    return;
  auto read32 = [&](uint64_t addr) -> std::optional<uint32_t> {
    ArrayRef<uint8_t> b = bytesAt(addr);
    if (b.size() < 4)
      return std::nullopt;
    return support::endian::read32le(b.data());
  };
  bool added = false;
  for (uint32_t off = 0; off + 12 <= peExceptionSize; off += 12) {
    uint64_t ent = peBase + peExceptionRVA + off;
    auto begin = read32(ent), unwind = read32(ent + 8);
    if (!begin || !unwind || *begin == 0)
      continue;
    // UNWIND_INFO byte 0: version (3 bits), flags (5 bits).
    ArrayRef<uint8_t> ui = bytesAt(peBase + (*unwind & ~1u));
    if (!ui.empty() && ((ui[0] >> 3) & 0x4 /*UNW_FLAG_CHAININFO*/))
      continue;
    funcs.push_back(peBase + *begin);
    added = true;
  }
  if (added) {
    std::sort(funcs.begin(), funcs.end());
    funcs.erase(std::unique(funcs.begin(), funcs.end()), funcs.end());
  }
}

Expected<BinaryImage> BinaryImage::load(StringRef path) {
  auto buf = MemoryBuffer::getFile(path, /*IsText=*/false,
                                   /*RequiresNullTerminator=*/false);
  if (!buf)
    return errorCodeToError(buf.getError());
  std::unique_ptr<MemoryBuffer> data = std::move(*buf);
  // A universal (fat) Mach-O file: one slice, the preferred one (see
  // setPreferredSlice), said in a load note.
  std::string sliceNote;
  if (identify_magic(data->getBuffer()) == file_magic::macho_universal_binary) {
    auto fat = MachOUniversalBinary::create(data->getMemBufferRef());
    if (!fat)
      return fat.takeError();
    std::vector<std::string> archs;
    for (const auto &o : (*fat)->objects())
      archs.push_back(o.getArchFlagName());
    std::string pick;
    std::vector<std::string> order;
    if (!preferredSliceName().empty())
      order.push_back(preferredSliceName());
    for (const char *a : {"arm64", "arm64e", "x86_64"})
      order.push_back(a);
    for (const std::string &want : order)
      if (llvm::is_contained(archs, want)) {
        pick = want;
        break;
      }
    if (pick.empty() && !archs.empty())
      pick = archs.front();
    if (!preferredSliceName().empty() && pick != preferredSliceName())
      return createStringError("no slice '" + preferredSliceName() +
                               "' in this fat file (it has " +
                               llvm::join(archs, ", ") + ")");
    auto slice = (*fat)->getMachOObjectForArch(pick);
    if (!slice)
      return slice.takeError();
    // Copy the slice: the image outlives the fat buffer's view.
    MemoryBufferRef ref = (*slice)->getMemoryBufferRef();
    data = MemoryBuffer::getMemBufferCopy(ref.getBuffer(), path);
    sliceNote = "fat Mach-O with slices " + llvm::join(archs, ", ") +
                "; using " + pick + " (--slice=ARCH picks another)";
  }
  auto parsed = ObjectFile::createObjectFile(data->getMemBufferRef());
  if (!parsed) {
    // Some PE files carry data directories that point outside the image
    // (protectors do this on purpose), which LLVM rejects. Retry with those
    // directories cleared; the loader does not use them.
    std::unique_ptr<MemoryBuffer> fixed = sanitizePE(*data);
    if (!fixed)
      return parsed.takeError();
    consumeError(parsed.takeError());
    data = std::move(fixed);
    parsed = ObjectFile::createObjectFile(data->getMemBufferRef());
    if (!parsed)
      return parsed.takeError();
  }
  std::unique_ptr<ObjectFile> owning = std::move(*parsed);
  ObjectFile *obj = owning.get();

  BinaryImage img;
  switch (obj->getArch()) {
  case Triple::x86_64: img.archKind = Arch::X86_64; break;
  case Triple::aarch64: img.archKind = Arch::AArch64; break;
  case Triple::x86: img.archKind = Arch::X86_32; break;
  case Triple::arm:
  case Triple::thumb: img.archKind = Arch::ARM; break;
  default: img.archKind = Arch::Unknown; break;
  }
  img.peFormat = isa<COFFObjectFile>(obj);
  img.machoFormat = isa<MachOObjectFile>(obj);
  if (!sliceNote.empty())
    img.notes.push_back(sliceNote);
  if (img.archKind == Arch::ARM)
    if (auto *elf = dyn_cast<ELFObjectFileBase>(obj))
      img.hardFloat = elf->getPlatformFlags() & ELF::EF_ARM_ABI_FLOAT_HARD;

  // Sections give precise contents and are present in all three formats.
  // Only allocated sections with an address are mapped.
  for (const SectionRef &sec : obj->sections()) {
    uint64_t mappedSize = sec.getSize();
    if (auto *coff = dyn_cast<COFFObjectFile>(obj))
      if (const coff_section *cs = coff->getCOFFSection(sec))
        mappedSize = std::max<uint64_t>(mappedSize, cs->VirtualSize);
    if (sec.getAddress() == 0 || mappedSize == 0)
      continue;
    if (auto *elf = dyn_cast<ELFObjectFileBase>(obj)) {
      (void)elf;
      if (!(ELFSectionRef(sec).getFlags() & ELF::SHF_ALLOC))
        continue;
    }
    Segment seg;
    addSection(seg, sec);
    if (auto name = sec.getName())
      seg.name = name->str();
    else
      consumeError(name.takeError());
    if (isa<ELFObjectFileBase>(obj)) {
      uint64_t flags = ELFSectionRef(sec).getFlags();
      seg.executable = flags & ELF::SHF_EXECINSTR;
      seg.writable = flags & ELF::SHF_WRITE;
      // RELRO sections (filled once at load, then protected); not
      // .got.plt (lazy binding writes it).
      if (seg.name == ".got" || seg.name == ".data.rel.ro")
        img.relro.push_back({seg.addr, seg.addr + seg.bytes.size()});
    }
    if (auto *coff = dyn_cast<COFFObjectFile>(obj)) {
      // PE: map the whole virtual size (zero-filled past the raw data) and
      // take permissions from the memory flags; packers and protectors put
      // code in sections without IMAGE_SCN_CNT_CODE.
      const coff_section *cs = coff->getCOFFSection(sec);
      uint32_t ch = cs->Characteristics;
      seg.executable = ch & COFF::IMAGE_SCN_MEM_EXECUTE;
      seg.writable = ch & COFF::IMAGE_SCN_MEM_WRITE;
      if (cs->VirtualSize > seg.bytes.size())
        seg.bytes.resize(cs->VirtualSize, 0);
    }
    if (auto *mo = dyn_cast<MachOObjectFile>(obj)) {
      // Mach-O: LLVM marks __TEXT,__const as isData(), so take writability
      // from the enclosing segment's initprot (VM_PROT_WRITE = 2).
      seg.writable = false;
      for (const auto &lc : mo->load_commands()) {
        uint64_t vm = 0, vmsz = 0;
        uint32_t initprot = 0;
        if (lc.C.cmd == MachO::LC_SEGMENT_64) {
          auto sc = mo->getSegment64LoadCommand(lc);
          vm = sc.vmaddr; vmsz = sc.vmsize; initprot = sc.initprot;
        } else if (lc.C.cmd == MachO::LC_SEGMENT) {
          auto sc = mo->getSegmentLoadCommand(lc);
          vm = sc.vmaddr; vmsz = sc.vmsize; initprot = sc.initprot;
        } else {
          continue;
        }
        if (seg.addr >= vm && seg.addr < vm + vmsz) {
          seg.writable = (initprot & 2 /* VM_PROT_WRITE */) != 0;
          break;
        }
      }
    }
    img.segs.push_back(std::move(seg));
  }
  std::sort(img.segs.begin(), img.segs.end(),
            [](const Segment &a, const Segment &b) { return a.addr < b.addr; });

  auto addSymbol = [&](const SymbolRef &sym) {
    auto name = sym.getName();
    auto addr = sym.getAddress();
    auto type = sym.getType();
    if (!name || !addr || !type || name->empty() || *addr == 0) {
      consumeError(name.takeError());
      consumeError(addr.takeError());
      consumeError(type.takeError());
      return;
    }
    // Arm mapping symbols ($x code, $d data, $a/$t AArch32), maybe with a
    // ".N" suffix: they mark code/data boundaries, they are not names.
    {
      StringRef n = *name;
      if (n.size() >= 2 && n[0] == '$' && StringRef("xdat").contains(n[1]) &&
          (n.size() == 2 || n[2] == '.')) {
        if (img.archKind == Arch::ARM)
          img.mapping[*addr] = n[1];
        return;
      }
    }
    // Mach-O: C names carry a leading underscore (_main, __Z3foov); the
    // image uses the C-level name (main, _Z3foov), like ELF.
    StringRef cname = *name;
    if (img.machoFormat && cname.size() > 1 && cname[0] == '_')
      cname = cname.drop_front();
    if (img.symbols.try_emplace(cname, *addr).second)
      img.byAddr.push_back({*addr, cname.str()});
    if (*type == SymbolRef::ST_Function) {
      img.funcs.push_back(*addr);
      // ARM: Thumb functions (LLVM clears bit 0 of the address and reports
      // it as a flag).
      if (img.archKind == Arch::ARM) {
        auto fl = sym.getFlags();
        if (fl && (*fl & SymbolRef::SF_Thumb))
          img.thumbStarts.insert(*addr);
        else if (!fl)
          consumeError(fl.takeError());
      }
    }
  };
  for (const SymbolRef &sym : obj->symbols())
    addSymbol(sym);
  if (auto *elf = dyn_cast<ELFObjectFileBase>(obj))
    for (const SymbolRef &sym : elf->getDynamicSymbolIterators()) {
      addSymbol(sym);
      // Defined global dynamic symbols are the exports.
      Expected<uint32_t> flags = sym.getFlags();
      auto name = sym.getName();
      auto addr = sym.getAddress();
      if (flags && name && addr && *addr && !name->empty() &&
          !(*flags & SymbolRef::SF_Undefined) &&
          (*flags & SymbolRef::SF_Global))
        img.exportList.push_back({name->str(), *addr, 0, ""});
      else {
        if (!flags)
          consumeError(flags.takeError());
        if (!name)
          consumeError(name.takeError());
        if (!addr)
          consumeError(addr.takeError());
      }
    }
  if (auto *coff = dyn_cast<COFFObjectFile>(obj)) {
    addPEFunctions(img, *coff);
    // Import address table slots.
    for (const ImportDirectoryEntryRef &dir : coff->import_directories()) {
      StringRef dll;
      uint32_t iat = 0;
      if (errorToBool(dir.getName(dll)) ||
          errorToBool(dir.getImportAddressTableRVA(iat))) {
        continue;
      }
      uint64_t slot = coff->getImageBase() + iat;
      // Names from the import lookup table: the IAT holds the same name
      // references only until the loader binds it (bound imports, memory
      // dumps, zero-filled IATs); without a lookup table, from the IAT.
      auto symbols = dir.lookup_table_symbols();
      if (symbols.begin() == symbols.end())
        symbols = dir.imported_symbols();
      for (const ImportedSymbolRef &sym : symbols) {
        StringRef name;
        std::string n;
        if (!errorToBool(sym.getSymbolName(name)) && !name.empty()) {
          n = (dll + "!" + name).str();
        } else {
          uint16_t ord = 0;
          (void)errorToBool(sym.getOrdinal(ord));
          n = (dll + "!#" + Twine(ord)).str();
        }
        // i386 stdcall decorations (Sleep@4) are not part of the API name.
        if (img.archKind == Arch::X86_32) {
          StringRef nm = n;
          size_t at = nm.rfind('@');
          unsigned bytes;
          if (at != StringRef::npos && at > nm.find('!') + 1 &&
              !nm.drop_front(at + 1).getAsInteger(10, bytes))
            n = nm.take_front(at).str();
        }
        StringRef fn = StringRef(n).rsplit('!').second;
        if (fn == "VirtualProtect" || fn == "VirtualProtectEx" ||
            fn == "NtProtectVirtualMemory" || fn == "ZwProtectVirtualMemory")
          img.mayProtect = true;
        img.imports[slot] = n;
        slot += coff->getBytesInAddress();
      }
    }
  }
  if (isa<ELFObjectFileBase>(obj)) {
    // GOT slots written by the dynamic linker (JUMP_SLOT, GLOB_DAT).
    for (const SectionRef &sec : obj->sections())
      for (const RelocationRef &r : sec.relocations()) {
        uint64_t type = r.getType();
        if (img.archKind == Arch::X86_32 || img.archKind == Arch::ARM) {
          // REL (i386 and ARM): the addend is in the slot. RELATIVE slots
          // already hold their value at base 0; absolute 32-bit
          // relocations against a defined symbol add its address.
          bool arm = img.archKind == Arch::ARM;
          uint64_t kAbs32 = arm ? ELF::R_ARM_ABS32 : ELF::R_386_32,
                   kSlot = arm ? ELF::R_ARM_JUMP_SLOT : ELF::R_386_JUMP_SLOT,
                   kGlob = arm ? ELF::R_ARM_GLOB_DAT : ELF::R_386_GLOB_DAT;
          if (type == kAbs32) {
            auto sym = r.getSymbol();
            if (sym == obj->symbol_end())
              continue;
            Expected<uint64_t> sv = sym->getAddress();
            Expected<uint32_t> fl = sym->getFlags();
            if (!sv || !fl || (*fl & SymbolRef::SF_Undefined) || !*sv) {
              if (!sv)
                consumeError(sv.takeError());
              if (!fl)
                consumeError(fl.takeError());
            } else {
              ArrayRef<uint8_t> old = img.bytesAt(r.getOffset());
              if (old.size() >= 4) {
                uint32_t v = uint32_t(old[0]) | uint32_t(old[1]) << 8 |
                             uint32_t(old[2]) << 16 | uint32_t(old[3]) << 24;
                v += uint32_t(*sv);
                uint8_t bytes[4] = {uint8_t(v), uint8_t(v >> 8),
                                    uint8_t(v >> 16), uint8_t(v >> 24)};
                img.writeBytes(r.getOffset(), bytes);
              }
              continue;
            }
          }
          if (type != kSlot && type != kGlob && type != kAbs32)
            continue;
          auto sym = r.getSymbol();
          if (sym == obj->symbol_end())
            continue;
          // A slot for a symbol the image defines (exported data or
          // functions in a shared object): its address.
          if (type != kAbs32) {
            Expected<uint64_t> sv = sym->getAddress();
            Expected<uint32_t> fl = sym->getFlags();
            bool defined = sv && fl && !(*fl & SymbolRef::SF_Undefined) && *sv;
            if (!sv)
              consumeError(sv.takeError());
            if (!fl)
              consumeError(fl.takeError());
            if (defined) {
              uint32_t v = uint32_t(*sv);
              uint8_t bytes[4] = {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16),
                                  uint8_t(v >> 24)};
              img.writeBytes(r.getOffset(), bytes);
              continue;
            }
          }
          auto name = sym->getName();
          if (!name) {
            consumeError(name.takeError());
            continue;
          }
          if (!name->empty())
            img.imports[r.getOffset()] = name->str();
          continue;
        }
        bool slot = img.archKind == Arch::AArch64
                        ? type == ELF::R_AARCH64_JUMP_SLOT ||
                              type == ELF::R_AARCH64_GLOB_DAT
                        : type == ELF::R_X86_64_JUMP_SLOT ||
                              type == ELF::R_X86_64_GLOB_DAT;
        // Relocations the dynamic linker applies to data with the image at
        // its link address (base 0): RELATIVE slots hold their addend,
        // absolute 64-bit slots against a defined symbol S + A. Without
        // them pointer tables in shared objects and PIEs read as zeros.
        bool relative = img.archKind == Arch::AArch64
                            ? type == ELF::R_AARCH64_RELATIVE
                            : type == ELF::R_X86_64_RELATIVE;
        bool abs64 = img.archKind == Arch::AArch64
                         ? type == ELF::R_AARCH64_ABS64
                         : type == ELF::R_X86_64_64;
        if (relative || abs64) {
          auto addend = ELFRelocationRef(r).getAddend();
          if (!addend) {
            consumeError(addend.takeError());
            continue;
          }
          uint64_t value = uint64_t(*addend);
          if (abs64) {
            auto sym = r.getSymbol();
            if (sym == obj->symbol_end())
              continue;
            Expected<uint64_t> sv = sym->getAddress();
            Expected<uint32_t> fl = sym->getFlags();
            if (!sv || !fl || (*fl & SymbolRef::SF_Undefined) || !*sv) {
              if (!sv)
                consumeError(sv.takeError());
              if (!fl)
                consumeError(fl.takeError());
              continue;
            }
            value += *sv;
          }
          uint8_t bytes[8];
          for (unsigned k = 0; k < 8; ++k)
            bytes[k] = uint8_t(value >> (8 * k));
          img.writeBytes(r.getOffset(), bytes);
          continue;
        }
        if (!slot)
          continue;
        auto sym = r.getSymbol();
        if (sym == obj->symbol_end())
          continue;
        // A slot for a symbol the image defines: its address (the local
        // definition; interposition by another library is not modelled).
        {
          Expected<uint64_t> sv = sym->getAddress();
          Expected<uint32_t> fl = sym->getFlags();
          bool defined = sv && fl && !(*fl & SymbolRef::SF_Undefined) && *sv;
          if (!sv)
            consumeError(sv.takeError());
          if (!fl)
            consumeError(fl.takeError());
          if (defined) {
            uint8_t bytes[8];
            for (unsigned k = 0; k < 8; ++k)
              bytes[k] = uint8_t(*sv >> (8 * k));
            img.writeBytes(r.getOffset(), bytes);
            continue;
          }
        }
        auto name = sym->getName();
        if (!name) {
          consumeError(name.takeError());
          continue;
        }
        img.imports[r.getOffset()] = name->str();
      }
  }
  std::sort(img.byAddr.begin(), img.byAddr.end());
  llvm::erase_if(img.funcs, [&](uint64_t a) { return !img.isExecutable(a); });
  llvm::sort(img.funcs);
  img.funcs.erase(std::unique(img.funcs.begin(), img.funcs.end()),
                  img.funcs.end());

  if (auto *elf = dyn_cast<ELFObjectFileBase>(obj)) {
    if (auto start = elf->getStartAddress())
      img.entry = *start;
    else
      consumeError(start.takeError());
  }
  else if (auto *coff = dyn_cast<COFFObjectFile>(obj)) {
    img.peBase = coff->getImageBase();
    uint32_t hdrSize = 0;
    if (const auto *pe = coff->getPE32PlusHeader()) {
      img.entry = coff->getImageBase() + pe->AddressOfEntryPoint;
      hdrSize = pe->SizeOfHeaders;
    } else if (const auto *pe32 = coff->getPE32Header()) {
      img.entry = coff->getImageBase() + pe32->AddressOfEntryPoint;
      hdrSize = pe32->SizeOfHeaders;
    }
    if (hdrSize) {
      StringRef raw = coff->getData();
      size_t n = std::min<size_t>(hdrSize, raw.size());
      img.peHeaders.assign(raw.bytes_begin(), raw.bytes_begin() + n);
    }
    if (img.entry && img.isExecutable(img.entry)) {
      img.funcs.push_back(img.entry);
      llvm::sort(img.funcs);
      img.funcs.erase(std::unique(img.funcs.begin(), img.funcs.end()),
                      img.funcs.end());
    }
  }
  if (auto *mo = dyn_cast<MachOObjectFile>(obj))
    addMachO(img, *mo);
  img.addImportThunks();
  if (isa<ELFObjectFileBase>(obj))
    img.addEntryStubFunctions();
  return img;
}

bool BinaryImage::addFunctionStart(uint64_t a, StringRef name) {
  if (!isExecutable(a))
    return false;
  bool added = false;
  if (!std::binary_search(funcs.begin(), funcs.end(), a)) {
    funcs.insert(std::upper_bound(funcs.begin(), funcs.end(), a), a);
    added = true;
  }
  if (!name.empty() && !symbolAt(a) && !symbols.count(name)) {
    symbols[name] = a;
    auto pos = std::lower_bound(byAddr.begin(), byAddr.end(), std::make_pair(a, std::string()));
    byAddr.insert(pos, {a, name.str()});
  }
  return added;
}

unsigned BinaryImage::addEntryStubFunctions() {
  if (archKind == Arch::AArch64)
    return addEntryStubFunctionsA64();
  if (archKind == Arch::X86_32 && entry && isExecutable(entry)) {
    // glibc i386 _start pushes __libc_start_main's arguments: the last
    // push is main, then argc, argv, init, fini (from the top).
    unsigned added = addFunctionStart(entry, "_start") ? 1 : 0;
    ZydisDecoder dec;
    ZydisDecoderInit(&dec, ZYDIS_MACHINE_MODE_LEGACY_32, ZYDIS_STACK_WIDTH_32);
    std::vector<std::optional<uint64_t>> pushes;
    uint64_t pc = entry;
    for (unsigned n = 0; n < 32; ++n) {
      ArrayRef<uint8_t> b = bytesAt(pc);
      ZydisDecodedInstruction in;
      ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
      if (b.empty() ||
          ZYAN_FAILED(ZydisDecoderDecodeFull(&dec, b.data(), b.size(), &in, ops)))
        return added;
      uint64_t next = pc + in.length;
      if (in.mnemonic == ZYDIS_MNEMONIC_PUSH) {
        if (ops[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE)
          pushes.push_back(uint32_t(ops[0].imm.value.u));
        else
          pushes.push_back(std::nullopt);
      } else if (in.mnemonic == ZYDIS_MNEMONIC_CALL) {
        std::string target;
        if (ops[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
          uint64_t t = uint32_t(next + ops[0].imm.value.u);
          if (auto sy = symbolAt(t))
            target = *sy;
          else if (auto it = thunks.find(t); it != thunks.end())
            target = it->second;
        }
        ArrayRef<uint8_t> after = bytesAt(next);
        bool hltAfter = !after.empty() && after[0] == 0xF4;
        StringRef t = StringRef(target).split('@').first;
        if (t != "__libc_start_main" && !hltAfter)
          return added;
        auto arg = [&](size_t fromTop, StringRef name) {
          if (pushes.size() > fromTop)
            if (auto v = pushes[pushes.size() - 1 - fromTop];
                v && *v && isExecutable(*v) && addFunctionStart(*v, name))
              ++added;
        };
        arg(0, "main");
        arg(3, "__libc_csu_init");
        arg(4, "__libc_csu_fini");
        return added;
      } else if (in.meta.category == ZYDIS_CATEGORY_RET ||
                 in.meta.category == ZYDIS_CATEGORY_UNCOND_BR) {
        return added;
      }
      pc = next;
    }
    return added;
  }
  if (archKind != Arch::X86_64 || !entry || !isExecutable(entry))
    return 0;
  unsigned added = addFunctionStart(entry, "_start") ? 1 : 0;

  ZydisDecoder dec;
  ZydisDecoderInit(&dec, ZYDIS_MACHINE_MODE_LONG_64, ZYDIS_STACK_WIDTH_64);
  // Known constants in the argument registers (by their 64-bit register).
  std::map<ZydisRegister, uint64_t> known;
  auto widen = [](ZydisRegister r) { return ZydisRegisterGetLargestEnclosing(ZYDIS_MACHINE_MODE_LONG_64, r); };
  uint64_t pc = entry;
  for (unsigned n = 0; n < 32; ++n) {
    ArrayRef<uint8_t> b = bytesAt(pc);
    ZydisDecodedInstruction in;
    ZydisDecodedOperand ops[ZYDIS_MAX_OPERAND_COUNT];
    if (b.empty() || ZYAN_FAILED(ZydisDecoderDecodeFull(&dec, b.data(), b.size(), &in, ops)))
      return added;
    uint64_t next = pc + in.length;
    auto setReg = [&](const ZydisDecodedOperand &dst, std::optional<uint64_t> v) {
      if (dst.type != ZYDIS_OPERAND_TYPE_REGISTER)
        return;
      ZydisRegister r = widen(dst.reg.value);
      if (v)
        known[r] = *v;
      else
        known.erase(r);
    };
    switch (in.mnemonic) {
    case ZYDIS_MNEMONIC_MOV:
      if (ops[1].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
        uint64_t v = ops[1].imm.value.u;
        if (ops[0].size == 32)
          v &= 0xffffffffu; // a 32-bit write zero-extends
        setReg(ops[0], v);
      } else {
        setReg(ops[0], std::nullopt);
      }
      break;
    case ZYDIS_MNEMONIC_LEA:
      if (ops[1].mem.base == ZYDIS_REGISTER_RIP && ops[1].mem.index == ZYDIS_REGISTER_NONE)
        setReg(ops[0], next + uint64_t(ops[1].mem.disp.value));
      else
        setReg(ops[0], std::nullopt);
      break;
    case ZYDIS_MNEMONIC_XOR:
      if (ops[0].type == ZYDIS_OPERAND_TYPE_REGISTER && ops[1].type == ZYDIS_OPERAND_TYPE_REGISTER &&
          widen(ops[0].reg.value) == widen(ops[1].reg.value))
        setReg(ops[0], 0);
      else
        setReg(ops[0], std::nullopt);
      break;
    case ZYDIS_MNEMONIC_CALL: {
      // The target: a direct call, or an indirect one through a GOT slot.
      std::string target;
      if (ops[0].type == ZYDIS_OPERAND_TYPE_IMMEDIATE) {
        uint64_t t = next + ops[0].imm.value.u;
        if (auto s = symbolAt(t))
          target = *s;
        else if (auto it = thunks.find(t); it != thunks.end())
          target = it->second;
      } else if (ops[0].type == ZYDIS_OPERAND_TYPE_MEMORY && ops[0].mem.base == ZYDIS_REGISTER_RIP) {
        uint64_t slot = next + uint64_t(ops[0].mem.disp.value);
        if (auto it = imports.find(slot); it != imports.end())
          target = it->second;
      }
      StringRef t = StringRef(target).split('@').first; // "__libc_start_main@GLIBC_2.34"
      ArrayRef<uint8_t> after = bytesAt(next);
      bool hltAfter = !after.empty() && after[0] == 0xF4;
      if (t != "__libc_start_main" && !(target.empty() && hltAfter))
        return added;
      auto arg = [&](ZydisRegister r, StringRef name) {
        auto it = known.find(r);
        if (it != known.end() && it->second && addFunctionStart(it->second, name))
          ++added;
      };
      arg(ZYDIS_REGISTER_RDI, "main");
      arg(ZYDIS_REGISTER_RCX, "__libc_csu_init");
      arg(ZYDIS_REGISTER_R8, "__libc_csu_fini");
      return added;
    }
    case ZYDIS_MNEMONIC_JMP: case ZYDIS_MNEMONIC_RET: case ZYDIS_MNEMONIC_HLT:
      return added;
    default:
      // Anything else written to an argument register makes it unknown.
      for (unsigned i = 0; i < in.operand_count_visible; ++i)
        if (ops[i].actions & ZYDIS_OPERAND_ACTION_MASK_WRITE)
          setReg(ops[i], std::nullopt);
      break;
    }
    pc = next;
  }
  return added;
}

unsigned BinaryImage::addImportThunks() {
  if (archKind == Arch::AArch64)
    return addImportThunksA64();
  if (archKind == Arch::ARM)
    return addImportThunksARM();
  if (imports.empty() ||
      (archKind != Arch::X86_64 && archKind != Arch::X86_32))
    return 0;
  // i386 PIC stubs jump through ebx = the GOT (.got.plt).
  uint64_t got = 0;
  for (const Segment &sg : segs)
    if (sg.name == ".got.plt")
      got = sg.addr;
  // The import a thunk at `a` jumps through: [48] FF 25 disp32 (x86-64:
  // rip-relative; i386: absolute), i386 PIC FF A3 disp32 ([ebx + disp]).
  auto thunkAt = [&](uint64_t a) -> std::optional<std::string> {
    if (!isExecutable(a))
      return std::nullopt;
    ArrayRef<uint8_t> b = bytesAt(a);
    if (archKind == Arch::X86_32) {
      if (b.size() < 6 || b[0] != 0xFF || (b[1] != 0x25 && b[1] != 0xA3))
        return std::nullopt;
      uint32_t d = uint32_t(b[2]) | uint32_t(b[3]) << 8 |
                   uint32_t(b[4]) << 16 | uint32_t(b[5]) << 24;
      if (b[1] == 0xA3 && !got)
        return std::nullopt;
      uint64_t slot = b[1] == 0x25 ? uint64_t(d) : uint32_t(got + d);
      auto it = imports.find(slot);
      if (it == imports.end())
        return std::nullopt;
      return it->second;
    }
    unsigned p = 0;
    if (b.size() >= 1 && b[0] == 0x48)
      p = 1;
    if (b.size() < p + 6 || b[p] != 0xFF || b[p + 1] != 0x25)
      return std::nullopt;
    int32_t disp = int32_t(uint32_t(b[p + 2]) | uint32_t(b[p + 3]) << 8 |
                           uint32_t(b[p + 4]) << 16 | uint32_t(b[p + 5]) << 24);
    uint64_t slot = a + p + 6 + int64_t(disp);
    auto it = imports.find(slot);
    if (it == imports.end())
      return std::nullopt;
    return it->second;
  };
  std::set<uint64_t> cands(funcs.begin(), funcs.end());
  // Targets of direct calls and jumps (E8/E9 rel32). A byte scan: what
  // matters is that the target is a thunk, which its own bytes decide.
  for (const Segment &sg : segs) {
    if (!sg.executable)
      continue;
    const std::vector<uint8_t> &b = sg.bytes;
    for (size_t i = 0; i + 5 <= b.size(); ++i) {
      if (b[i] != 0xE8 && b[i] != 0xE9)
        continue;
      int32_t rel = int32_t(uint32_t(b[i + 1]) | uint32_t(b[i + 2]) << 8 |
                            uint32_t(b[i + 3]) << 16 | uint32_t(b[i + 4]) << 24);
      uint64_t t = sg.addr + i + 5 + int64_t(rel);
      if (isExecutable(t) && bytesAt(t).size() >= 6) {
        ArrayRef<uint8_t> tb = bytesAt(t);
        if (tb[0] == 0xFF || (tb[0] == 0x48 && tb[1] == 0xFF))
          cands.insert(t);
      }
    }
  }
  unsigned added = 0;
  for (uint64_t a : cands) {
    if (thunks.count(a))
      continue;
    auto imp = thunkAt(a);
    if (!imp)
      continue;
    nameThunk(a, *imp);
    ++added;
  }
  return added;
}

void BinaryImage::addExternalThunk(uint64_t a, std::string imp) {
  thunks[a] = imp;
  if (symbolAt(a))
    return;
  StringRef base = StringRef(imp).rsplit('!').second;
  if (base.empty())
    base = imp;
  auto pos = std::lower_bound(byAddr.begin(), byAddr.end(),
                              std::make_pair(a, std::string()));
  byAddr.insert(pos, {a, base.str()});
}

void BinaryImage::nameThunk(uint64_t a, const std::string &imp) {
  thunks[a] = imp;
  if (std::binary_search(funcs.begin(), funcs.end(), a) == false)
    funcs.insert(std::upper_bound(funcs.begin(), funcs.end(), a), a);
  if (symbolAt(a))
    return; // a real symbol wins
  StringRef base = StringRef(imp).rsplit('!').second;
  if (base.empty())
    base = imp;
  std::string name = base.str();
  for (unsigned n = 1; symbols.count(name); ++n)
    name = (base + "_" + Twine(n)).str();
  symbols[name] = a;
  auto pos = std::lower_bound(byAddr.begin(), byAddr.end(),
                              std::make_pair(a, std::string()));
  byAddr.insert(pos, {a, name});
}

//===--- AArch64 (decoded by bit patterns: Support does not link MC) ------===//

namespace {
/// A little-endian word, or 0 past the end of `b` (overlapping or
/// truncated sections in a hostile file leave fewer bytes than a scan
/// expects).
uint32_t word(ArrayRef<uint8_t> b) {
  if (b.size() < 4)
    return 0;
  return uint32_t(b[0]) | uint32_t(b[1]) << 8 | uint32_t(b[2]) << 16 |
         uint32_t(b[3]) << 24;
}
int64_t sext(uint64_t v, unsigned bits) {
  return int64_t(v << (64 - bits)) >> (64 - bits);
}
/// adrp xd: the page it computes at `pc`.
std::optional<uint64_t> adrpValue(uint32_t w, uint64_t pc) {
  if ((w & 0x9f000000) != 0x90000000)
    return std::nullopt;
  uint64_t imm = (uint64_t((w >> 5) & 0x7ffff) << 2) | ((w >> 29) & 3);
  return (pc & ~0xfffull) + uint64_t(sext(imm, 21) << 12);
}
} // namespace

unsigned BinaryImage::addImportThunksA64() {
  if (imports.empty())
    return 0;
  // PLT entries: [bti c] adrp x16, P; ldr x17, [x16, #o]; add x16, x16, #o;
  // br x17. The GOT slot is P + o.
  unsigned added = 0;
  for (const Segment &sg : segs) {
    if (!sg.executable)
      continue;
    uint64_t start = (sg.addr + 3) & ~3ull;
    for (uint64_t a = start; a + 16 <= sg.addr + sg.bytes.size(); a += 4) {
      ArrayRef<uint8_t> b = bytesAt(a);
      if (b.size() < 16)
        continue;
      uint32_t w0 = word(b);
      auto page = adrpValue(w0, a);
      if (!page || (w0 & 31) != 16)
        continue;
      uint32_t w1 = word(b.drop_front(4)), w3 = word(b.drop_front(12));
      if ((w1 & 0xffc003ff) != 0xf9400211 || w3 != 0xd61f0220)
        continue;
      uint64_t slot = *page + ((w1 >> 10) & 0xfff) * 8;
      auto it = imports.find(slot);
      if (it == imports.end())
        continue;
      // With BTI the entry starts one instruction earlier.
      uint64_t entryAddr = a;
      if (a >= sg.addr + 4 && word(bytesAt(a - 4)) == 0xd503245f)
        entryAddr = a - 4;
      if (thunks.count(entryAddr))
        continue;
      nameThunk(entryAddr, it->second);
      ++added;
    }
  }
  return added;
}

unsigned BinaryImage::addImportThunksARM() {
  if (imports.empty())
    return 0;
  // A32 PLT entries (lld, bfd): add ip, pc, #a; add ip, ip, #b;
  // ldr pc, [ip, #c]!. The GOT slot is the entry + 8 + a + b + c.
  auto modImm = [](uint32_t w) {
    uint32_t i8 = w & 0xff, rot = 2 * ((w >> 8) & 15);
    return rot ? (i8 >> rot) | (i8 << (32 - rot)) : i8;
  };
  unsigned added = 0;
  for (const Segment &sg : segs) {
    if (!sg.executable)
      continue;
    uint64_t start = (sg.addr + 3) & ~3ull;
    for (uint64_t a = start; a + 12 <= sg.addr + sg.bytes.size(); a += 4) {
      ArrayRef<uint8_t> b = bytesAt(a);
      uint32_t w0 = word(b), w1 = word(b.drop_front(4)),
               w2 = word(b.drop_front(8));
      if ((w0 & 0xfffff000) != 0xe28fc000 || (w1 & 0xfffff000) != 0xe28cc000 ||
          (w2 & 0xfffff000) != 0xe5bcf000)
        continue;
      uint64_t slot =
          uint32_t(a + 8 + modImm(w0) + modImm(w1) + (w2 & 0xfff));
      auto it = imports.find(slot);
      if (it == imports.end()) {
        // A slot for a function the image defines holds its address (the
        // loader wrote it): the entry stands for that function.
        ArrayRef<uint8_t> v = bytesAt(slot);
        if (v.size() >= 4) {
          uint64_t target = (uint32_t(v[0]) | uint32_t(v[1]) << 8 |
                             uint32_t(v[2]) << 16 | uint32_t(v[3]) << 24) &
                            ~1u;
          if (target && isExecutable(target))
            pltAliases[a] = target;
        }
        continue;
      }
      if (thunks.count(a))
        continue;
      nameThunk(a, it->second);
      ++added;
    }
  }
  return added;
}

unsigned BinaryImage::addEntryStubFunctionsA64() {
  if (!entry || !isExecutable(entry))
    return 0;
  unsigned added = addFunctionStart(entry, "_start") ? 1 : 0;
  // Constants in x0-x30 while following _start (and direct branches, as
  // Bionic's _start does into _start_main) to the libc entry call:
  // glibc __libc_start_main(main, argc, argv, init, fini, ...), Bionic
  // __libc_init(raw_args, onexit, main, structors).
  std::map<unsigned, uint64_t> known;
  uint64_t pc = entry;
  for (unsigned n = 0; n < 64 && isExecutable(pc); ++n) {
    ArrayRef<uint8_t> b = bytesAt(pc);
    if (b.size() < 4)
      return added;
    uint32_t w = word(b);
    unsigned rd = w & 31, rn = (w >> 5) & 31;
    uint64_t next = pc + 4;
    if (auto page = adrpValue(w, pc)) {
      known[rd] = *page;
    } else if ((w & 0x9f000000) == 0x10000000) { // adr
      uint64_t imm = (uint64_t((w >> 5) & 0x7ffff) << 2) | ((w >> 29) & 3);
      known[rd] = pc + uint64_t(sext(imm, 21));
    } else if ((w & 0xff800000) == 0x91000000) { // add xd, xn, #imm
      auto it = known.find(rn);
      uint64_t imm = uint64_t((w >> 10) & 0xfff) << ((w >> 22) & 1 ? 12 : 0);
      if (it != known.end() && rn != 31)
        known[rd] = it->second + imm;
      else
        known.erase(rd);
    } else if ((w & 0xffc00000) == 0xf9400000) { // ldr xt, [xn, #imm]
      // A GOT slot holding a local address (PIE: main through the GOT).
      auto it = known.find(rn);
      std::optional<uint64_t> v;
      if (it != known.end() && rn != 31) {
        uint64_t slot = it->second + ((w >> 10) & 0xfff) * 8;
        ArrayRef<uint8_t> sb = readOnlyBytes(slot, 8);
        if (sb.empty() && isExecutable(slot) == false)
          if (const Segment *s = segmentFor(slot))
            if (slot + 8 <= s->addr + s->bytes.size())
              sb = ArrayRef<uint8_t>(s->bytes).slice(slot - s->addr, 8);
        if (sb.size() == 8) {
          uint64_t x = 0;
          for (int i = 7; i >= 0; --i)
            x = x << 8 | sb[i];
          if (x && isExecutable(x))
            v = x;
        }
      }
      if (v)
        known[rd] = *v;
      else
        known.erase(rd);
    } else if ((w & 0xffe0ffe0) == 0xaa0003e0) { // mov xd, xm
      unsigned rm = (w >> 16) & 31;
      auto it = known.find(rm);
      if (it != known.end() && rm != 31)
        known[rd] = it->second;
      else
        known.erase(rd);
    } else if ((w & 0xfc000000) == 0x14000000) { // b: follow
      next = pc + uint64_t(sext(w & 0x3ffffff, 26) * 4);
    } else if ((w & 0xfc000000) == 0x94000000) { // bl
      uint64_t t = pc + uint64_t(sext(w & 0x3ffffff, 26) * 4);
      std::string target;
      if (auto it = thunks.find(t); it != thunks.end())
        target = it->second;
      else if (auto s = symbolAt(t))
        target = *s;
      StringRef tn = StringRef(target).split('@').first;
      auto arg = [&](unsigned r, StringRef name) {
        auto it = known.find(r);
        if (it != known.end() && it->second && addFunctionStart(it->second, name))
          ++added;
      };
      if (tn == "__libc_init") {
        arg(2, "main");
        return added;
      }
      if (tn == "__libc_start_main" || (target.empty() && known.count(0))) {
        arg(0, "main");
        arg(3, "__libc_csu_init");
        arg(4, "__libc_csu_fini");
        return added;
      }
      // Some other call: argument registers are clobbered.
      for (unsigned r = 0; r <= 18; ++r)
        known.erase(r);
      known.erase(30);
    } else if ((w & 0xfffffc1f) == 0xd65f0000 || (w & 0xffe0001f) == 0xd4200000) {
      return added; // ret, brk
    } else {
      // Other writes: forget the destination (rd for most encodings).
      known.erase(rd);
    }
    pc = next;
  }
  return added;
}

BinaryImage BinaryImage::fromBytes(uint64_t addr, std::vector<uint8_t> bytes,
                                   Arch arch) {
  BinaryImage img;
  img.archKind = arch;
  Segment seg;
  seg.addr = addr;
  seg.bytes = std::move(bytes);
  seg.executable = true;
  seg.writable = true;
  img.segs.push_back(std::move(seg));
  img.entry = addr;
  return img;
}

const BinaryImage::Segment *BinaryImage::segmentFor(uint64_t addr) const {
  auto it = std::upper_bound(
      segs.begin(), segs.end(), addr,
      [](uint64_t a, const Segment &s) { return a < s.addr; });
  if (it == segs.begin())
    return nullptr;
  --it;
  if (addr >= it->addr + it->bytes.size())
    return nullptr;
  return &*it;
}

ArrayRef<uint8_t> BinaryImage::bytesAt(uint64_t addr) const {
  const Segment *s = segmentFor(addr);
  if (!s)
    return {};
  return ArrayRef<uint8_t>(s->bytes).drop_front(addr - s->addr);
}

std::optional<std::string> BinaryImage::importAt(uint64_t addr) const {
  auto it = imports.find(addr);
  if (it == imports.end())
    return std::nullopt;
  return it->second;
}

ArrayRef<uint8_t> BinaryImage::readOnlyBytes(uint64_t addr,
                                             size_t size) const {
  if (mayProtect)
    return {};
  const Segment *s = segmentFor(addr);
  if (!s || addr - s->addr + size > s->bytes.size())
    return {};
  if (s->writable) {
    bool inRelro = false;
    for (auto [lo, hi] : relro)
      if (addr >= lo && addr + size <= hi)
        inRelro = true;
    if (!inRelro)
      return {};
  }
  // Import slots (8 bytes) are filled by the loader.
  auto it = imports.upper_bound(addr + size - 1);
  if (it != imports.begin() && std::prev(it)->first + 8 > addr)
    return {};
  return ArrayRef<uint8_t>(s->bytes).slice(addr - s->addr, size);
}

ArrayRef<uint8_t> BinaryImage::mappedBytes(uint64_t addr, size_t size) const {
  const Segment *s = segmentFor(addr);
  if (!s || addr - s->addr + size > s->bytes.size())
    return {};
  auto it = imports.upper_bound(addr + size - 1);
  if (it != imports.begin() && std::prev(it)->first + 8 > addr)
    return {};
  return ArrayRef<uint8_t>(s->bytes).slice(addr - s->addr, size);
}

void BinaryImage::writeBytes(uint64_t addr, ArrayRef<uint8_t> bytes) {
  for (Segment &s : segs) {
    uint64_t lo = std::max(addr, s.addr);
    uint64_t hi = std::min(addr + bytes.size(), s.addr + s.bytes.size());
    if (lo >= hi)
      continue;
    std::copy(bytes.begin() + (lo - addr), bytes.begin() + (hi - addr),
              s.bytes.begin() + (lo - s.addr));
  }
}

void BinaryImage::addSegment(uint64_t addr, ArrayRef<uint8_t> bytes,
                             std::string name, bool writable, bool executable) {
  if (bytes.empty())
    return;
  uint64_t end = addr + bytes.size();
  for (const Segment &s : segs)
    if (addr < s.addr + s.bytes.size() && s.addr < end)
      return;
  Segment seg;
  seg.addr = addr;
  seg.name = std::move(name);
  seg.bytes.assign(bytes.begin(), bytes.end());
  seg.writable = writable;
  seg.executable = executable;
  auto it = std::lower_bound(
      segs.begin(), segs.end(), addr,
      [](const Segment &s, uint64_t a) { return s.addr < a; });
  segs.insert(it, std::move(seg));
}

void BinaryImage::markWritable(uint64_t addr, uint64_t size) {
  for (Segment &s : segs)
    if (addr < s.addr + s.bytes.size() && s.addr < addr + size)
      s.writable = true;
}

bool BinaryImage::isExecutable(uint64_t addr) const {
  const Segment *s = segmentFor(addr);
  return s && s->executable;
}

std::optional<uint64_t> BinaryImage::symbolAddress(StringRef name) const {
  auto it = symbols.find(name);
  if (it == symbols.end())
    return std::nullopt;
  return it->second;
}

std::optional<std::string> BinaryImage::symbolAt(uint64_t addr) const {
  auto it = std::lower_bound(byAddr.begin(), byAddr.end(),
                             std::make_pair(addr, std::string()));
  if (it != byAddr.end() && it->first == addr)
    return it->second;
  return std::nullopt;
}

} // namespace kraftwerk

bool kraftwerk::BinaryImage::isThumb(uint64_t addr) const {
  if (archKind != Arch::ARM)
    return false;
  if (thumbStarts.count(addr))
    return true;
  // PLT stubs are A32 (lld and bfd emit ARM PLT entries).
  if (const Segment *seg = segmentFor(addr))
    if (seg->name == ".plt")
      return false;
  auto known = codeModes.find(addr);
  if (known != codeModes.end())
    return known->second;
  // The mapping symbol in force at addr ($t / $a), if any.
  auto it = mapping.upper_bound(addr);
  if (it != mapping.begin()) {
    char k = std::prev(it)->second;
    if (k == 't' || k == 'a')
      return k == 't';
  }
  // The nearest function symbol at or before addr.
  auto f = std::upper_bound(funcs.begin(), funcs.end(), addr);
  if (f != funcs.begin())
    return thumbStarts.count(*std::prev(f)) != 0;
  return false;
}

//===--- C++ virtual function tables ------------------------------------===//

const std::vector<std::vector<uint64_t>> &kraftwerk::BinaryImage::vtableSlots() const {
  VtableCache &c = *vtables;
  std::call_once(c.once, [&] {
    const unsigned pb =
        archKind == Arch::X86_32 || archKind == Arch::ARM ? 4 : 8;
    auto ptrAt = [&](uint64_t a) -> std::optional<uint64_t> {
      ArrayRef<uint8_t> b = bytesAt(a);
      if (b.size() < pb)
        return std::nullopt;
      uint64_t v = 0;
      for (unsigned k = 0; k < pb; ++k)
        v |= uint64_t(b[k]) << (8 * k);
      return v;
    };
    auto code = [&](uint64_t v) {
      if (archKind == Arch::ARM)
        v &= ~uint64_t(1);
      return v && isExecutable(v);
    };
    std::set<uint64_t> starts;
    // MSVC: the slot before a vftable points to its complete object
    // locator { signature 1 (x64), offset, cdOffset, type descriptor RVA,
    // class descriptor RVA, self RVA }.
    if (peFormat && pb == 8 && peBase) {
      for (const Segment &sg : segs) {
        if (sg.executable)
          continue;
        uint64_t a0 = (sg.addr + 7) & ~7ull;
        for (uint64_t a = a0; a + 16 <= sg.addr + sg.bytes.size(); a += 8) {
          auto col = ptrAt(a);
          if (!col || *col < peBase || isExecutable(*col))
            continue;
          ArrayRef<uint8_t> b = bytesAt(*col);
          if (b.size() < 24)
            continue;
          auto u32 = [&](unsigned o) {
            return uint32_t(b[o]) | uint32_t(b[o + 1]) << 8 |
                   uint32_t(b[o + 2]) << 16 | uint32_t(b[o + 3]) << 24;
          };
          if (u32(0) != 1 || u32(20) != uint32_t(*col - peBase))
            continue;
          if (auto f = ptrAt(a + 8); f && code(*f))
            starts.insert(a + 8);
        }
      }
      for (auto &[addr, name] : byAddr)
        if (llvm::StringRef(name).starts_with("??_7"))
          starts.insert(addr);
    }
    // Itanium: _ZTV symbols: offset to top, typeinfo, then the functions.
    if (!peFormat)
      for (auto &[addr, name] : byAddr)
        if (llvm::StringRef(name).starts_with("_ZTV"))
          starts.insert(addr + 2 * pb);
    for (uint64_t s : starts) {
      bool any = false;
      for (unsigned i = 0; i < 1024; ++i) {
        // Another table (or its locator) starts here.
        if (i && starts.count(s + i * pb))
          break;
        auto f = ptrAt(s + i * pb);
        if (!f || !code(*f))
          break;
        if (c.slots.size() <= i)
          c.slots.resize(i + 1);
        c.slots[i].push_back(archKind == Arch::ARM ? (*f & ~uint64_t(1)) : *f);
        any = true;
      }
      c.tables += any;
    }
    for (auto &v : c.slots) {
      llvm::sort(v);
      v.erase(std::unique(v.begin(), v.end()), v.end());
    }
  });
  return c.slots;
}

unsigned kraftwerk::BinaryImage::vtableCount() const {
  vtableSlots();
  return vtables->tables;
}

//===----------------------------------------------------------------------===//
// Mach-O
//===----------------------------------------------------------------------===//

namespace {
/// Library names (the install name's last component) by two-level ordinal
/// (1-based, in LC_*_DYLIB order).
std::vector<std::string> machoLibraries(const MachOObjectFile &mo) {
  std::vector<std::string> libs;
  for (const auto &lc : mo.load_commands()) {
    switch (lc.C.cmd) {
    case MachO::LC_LOAD_DYLIB:
    case MachO::LC_LOAD_WEAK_DYLIB:
    case MachO::LC_REEXPORT_DYLIB:
    case MachO::LC_LAZY_LOAD_DYLIB:
    case MachO::LC_LOAD_UPWARD_DYLIB: {
      MachO::dylib_command d = mo.getDylibIDLoadCommand(lc);
      if (d.dylib.name >= d.cmdsize) { // hostile: name outside the command
        libs.push_back("?");
        break;
      }
      const char *p = lc.Ptr + d.dylib.name;
      StringRef path(p, strnlen(p, d.cmdsize - d.dylib.name));
      libs.push_back(llvm::sys::path::filename(path).str());
      break;
    }
    default:
      break;
    }
  }
  return libs;
}

/// "lib!name" for an import of `rawName` (with its leading underscore) from
/// library `ordinal`.
std::string machoImportName(const std::vector<std::string> &libs, int ordinal,
                            StringRef rawName) {
  StringRef n = rawName;
  if (n.size() > 1 && n[0] == '_')
    n = n.drop_front();
  if (ordinal >= 1 && unsigned(ordinal) <= libs.size())
    return libs[ordinal - 1] + "!" + n.str();
  return n.str(); // self, main executable, flat lookup
}
} // namespace

void kraftwerk::BinaryImage::addMachO(kraftwerk::BinaryImage &img,
                                      const MachOObjectFile &mo) {
  const bool is64 = mo.is64Bit();
  const unsigned ptrSize = is64 ? 8 : 4;
  // The image base: the segment mapping the start of the file (__TEXT).
  uint64_t base = 0;
  for (const auto &lc : mo.load_commands()) {
    if (lc.C.cmd == MachO::LC_SEGMENT_64) {
      auto sc = mo.getSegment64LoadCommand(lc);
      if (sc.fileoff == 0 && sc.filesize)
        base = sc.vmaddr;
    } else if (lc.C.cmd == MachO::LC_SEGMENT) {
      auto sc = mo.getSegmentLoadCommand(lc);
      if (sc.fileoff == 0 && sc.filesize)
        base = sc.vmaddr;
    }
  }
  // Segments dyld fixes up once and then protects (like ELF RELRO):
  // __DATA_CONST / __AUTH_CONST, or any segment flagged SG_READ_ONLY.
  for (const auto &lc : mo.load_commands()) {
    if (lc.C.cmd != MachO::LC_SEGMENT_64)
      continue;
    auto sc = mo.getSegment64LoadCommand(lc);
    StringRef name(sc.segname, strnlen(sc.segname, sizeof(sc.segname)));
    if (name == "__DATA_CONST" || name == "__AUTH_CONST" ||
        (sc.flags & 0x10 /* SG_READ_ONLY */))
      img.relro.push_back({sc.vmaddr, sc.vmaddr + sc.vmsize});
  }
  std::vector<std::string> libs = machoLibraries(mo);
  StringRef file = mo.getData();
  auto rd = [&](uint64_t off, unsigned n) -> uint64_t {
    uint64_t v = 0;
    if (off + n <= file.size())
      for (unsigned i = 0; i < n; ++i)
        v |= uint64_t(uint8_t(file[off + i])) << (8 * i);
    return v;
  };
  auto putPointer = [&](uint64_t at, uint64_t value) {
    uint8_t b[8];
    for (unsigned k = 0; k < 8; ++k)
      b[k] = uint8_t(value >> (8 * k));
    img.writeBytes(at, ArrayRef<uint8_t>(b, ptrSize));
  };

  // Function starts (LC_FUNCTION_STARTS, offsets from the base) and the
  // entry point (LC_MAIN); stripped binaries have nothing else.
  for (uint64_t off : mo.getFunctionStarts())
    if (img.isExecutable(base + off))
      img.funcs.push_back(base + off);
  for (const auto &lc : mo.load_commands()) {
    if (lc.C.cmd == MachO::LC_MAIN) {
      MachO::entry_point_command ep = mo.getEntryPointCommand(lc);
      img.entry = base + ep.entryoff;
      if (img.isExecutable(img.entry))
        img.funcs.push_back(img.entry);
      if (!img.symbolAt(img.entry) && !img.symbols.count("main")) {
        img.symbols["main"] = img.entry;
        img.byAddr.insert(std::lower_bound(img.byAddr.begin(), img.byAddr.end(),
                                           std::make_pair(img.entry, std::string())),
                          {img.entry, "main"});
      }
    }
    if (lc.C.cmd == MachO::LC_ENCRYPTION_INFO || lc.C.cmd == MachO::LC_ENCRYPTION_INFO_64) {
      uint32_t cryptid = lc.C.cmd == MachO::LC_ENCRYPTION_INFO_64
                             ? mo.getEncryptionInfoCommand64(lc).cryptid
                             : mo.getEncryptionInfoCommand(lc).cryptid;
      uint32_t cryptoff = lc.C.cmd == MachO::LC_ENCRYPTION_INFO_64
                              ? mo.getEncryptionInfoCommand64(lc).cryptoff
                              : mo.getEncryptionInfoCommand(lc).cryptoff;
      uint32_t cryptsize = lc.C.cmd == MachO::LC_ENCRYPTION_INFO_64
                               ? mo.getEncryptionInfoCommand64(lc).cryptsize
                               : mo.getEncryptionInfoCommand(lc).cryptsize;
      if (cryptid)
        img.notes.push_back(
            formatv("encrypted Mach-O (App Store FairPlay): file bytes {0:x}-{1:x} "
                    "are ciphertext, so code there does not disassemble; lift a "
                    "decrypted dump instead",
                    cryptoff, uint64_t(cryptoff) + cryptsize)
                .str());
    }
  }

  // Exports (the export trie; addresses are offsets from the base). Walked
  // here with bounds, a depth limit and a visited set: LLVM's
  // MachOObjectFile::exports() crashes on some corrupt tries.
  {
    ArrayRef<uint8_t> trie;
    for (const auto &lc : mo.load_commands()) {
      uint64_t off = 0, size = 0;
      if (lc.C.cmd == MachO::LC_DYLD_EXPORTS_TRIE) {
        auto ld = mo.getLinkeditDataLoadCommand(lc);
        off = ld.dataoff, size = ld.datasize;
      } else if (lc.C.cmd == MachO::LC_DYLD_INFO ||
                 lc.C.cmd == MachO::LC_DYLD_INFO_ONLY) {
        auto di = mo.getDyldInfoLoadCommand(lc);
        off = di.export_off, size = di.export_size;
      }
      if (size && off + size <= file.size() && off + size >= off)
        trie = ArrayRef<uint8_t>(reinterpret_cast<const uint8_t *>(file.data()) + off, size);
    }
    auto uleb = [&](uint64_t &p, bool &ok) -> uint64_t {
      uint64_t v = 0;
      for (unsigned sh = 0; ok; sh += 7) {
        if (p >= trie.size() || sh > 63) {
          ok = false;
          return 0;
        }
        uint8_t b = trie[p++];
        v |= uint64_t(b & 0x7f) << sh;
        if (!(b & 0x80))
          break;
      }
      return v;
    };
    std::set<uint64_t> visited;
    std::function<void(uint64_t, std::string, unsigned)> walk =
        [&](uint64_t node, std::string prefix, unsigned depth) {
          if (depth > 128 || node >= trie.size() || !visited.insert(node).second ||
              img.exportList.size() > 1000000)
            return;
          bool ok = true;
          uint64_t p = node;
          uint64_t termSize = uleb(p, ok);
          if (!ok || p + termSize > trie.size())
            return;
          uint64_t children = p + termSize;
          if (termSize) {
            uint64_t q = p;
            uint64_t flags = uleb(q, ok);
            if (ok && !(flags & (MachO::EXPORT_SYMBOL_FLAGS_REEXPORT |
                                 MachO::EXPORT_SYMBOL_FLAGS_STUB_AND_RESOLVER)) &&
                (flags & MachO::EXPORT_SYMBOL_FLAGS_KIND_MASK) !=
                    MachO::EXPORT_SYMBOL_FLAGS_KIND_ABSOLUTE) {
              uint64_t addr = uleb(q, ok);
              StringRef n = prefix;
              if (ok && !n.empty()) {
                if (n.size() > 1 && n[0] == '_')
                  n = n.drop_front();
                img.exportList.push_back({n.str(), base + addr, 0, ""});
              }
            }
          }
          p = children;
          if (p >= trie.size())
            return;
          uint8_t count = trie[p++];
          for (unsigned c = 0; c < count; ++c) {
            size_t len = 0;
            while (p + len < trie.size() && trie[p + len])
              ++len;
            if (p + len >= trie.size())
              return;
            std::string edge(reinterpret_cast<const char *>(trie.data() + p), len);
            p += len + 1;
            bool ok2 = true;
            uint64_t child = uleb(p, ok2);
            if (!ok2)
              return;
            walk(child, prefix + edge, depth + 1);
          }
        };
    if (!trie.empty())
      walk(0, "", 0);
  }

  // Import pointer slots and stubs through the indirect symbol table:
  // __got / __la_symbol_ptr / __auth_got (pointers) and __stubs /
  // __auth_stubs (code; one entry per import).
  std::vector<std::pair<uint64_t, std::string>> stubs;
  MachO::dysymtab_command dys = mo.getDysymtabLoadCommand();
  if (dys.nindirectsyms) {
    for (const SectionRef &sec : mo.sections()) {
      DataRefImpl d = sec.getRawDataRefImpl();
      uint32_t flags, reserved1, reserved2;
      uint64_t addr, size;
      if (is64) {
        MachO::section_64 s64 = mo.getSection64(d);
        flags = s64.flags; reserved1 = s64.reserved1; reserved2 = s64.reserved2;
        addr = s64.addr; size = s64.size;
      } else {
        MachO::section s32 = mo.getSection(d);
        flags = s32.flags; reserved1 = s32.reserved1; reserved2 = s32.reserved2;
        addr = s32.addr; size = s32.size;
      }
      uint32_t type = flags & MachO::SECTION_TYPE;
      unsigned stride;
      bool isStub = type == MachO::S_SYMBOL_STUBS;
      if (isStub)
        stride = reserved2;
      else if (type == MachO::S_LAZY_SYMBOL_POINTERS ||
               type == MachO::S_NON_LAZY_SYMBOL_POINTERS ||
               type == MachO::S_LAZY_DYLIB_SYMBOL_POINTERS)
        stride = ptrSize;
      else
        continue;
      if (!stride)
        continue;
      for (uint64_t i = 0; i < size / stride; ++i) {
        if (reserved1 + i >= dys.nindirectsyms)
          break;
        uint32_t idx = mo.getIndirectSymbolTableEntry(dys, reserved1 + i);
        if (idx & (MachO::INDIRECT_SYMBOL_LOCAL | MachO::INDIRECT_SYMBOL_ABS))
          continue;
        // getSymbolByIndex aborts the process on a bad index (a hostile
        // indirect symbol table): check it first.
        if (idx >= mo.getSymtabLoadCommand().nsyms)
          continue;
        symbol_iterator sym = mo.getSymbolByIndex(idx);
        if (sym == mo.symbol_end())
          continue;
        auto name = sym->getName();
        if (!name) {
          consumeError(name.takeError());
          continue;
        }
        int ordinal = 0;
        DataRefImpl sd = sym->getRawDataRefImpl();
        uint16_t desc = is64 ? mo.getSymbol64TableEntry(sd).n_desc
                             : mo.getSymbolTableEntry(sd).n_desc;
        ordinal = MachO::GET_LIBRARY_ORDINAL(desc);
        Expected<uint32_t> sf = sym->getFlags();
        bool undefined = sf && (*sf & SymbolRef::SF_Undefined);
        if (!sf)
          consumeError(sf.takeError());
        if (!undefined)
          continue; // a local definition, not an import
        std::string imp = machoImportName(libs, ordinal, *name);
        uint64_t at = addr + i * stride;
        if (isStub)
          stubs.push_back({at, imp});
        else
          img.imports[at] = imp;
      }
    }
  }

  // Chained fixups (macOS 12 / iOS 15 and later): rebased pointers get
  // their target written back, bound slots become imports. The formats
  // userland binaries use: DYLD_CHAINED_PTR_64(_OFFSET) and the arm64e
  // formats (ARM64E, ARM64E_USERLAND, ARM64E_USERLAND24).
  for (const auto &lc : mo.load_commands()) {
    if (lc.C.cmd != MachO::LC_DYLD_CHAINED_FIXUPS)
      continue;
    MachO::linkedit_data_command ld = mo.getLinkeditDataLoadCommand(lc);
    uint64_t h = ld.dataoff;
    // Every count and offset below comes from the file: bounded by the
    // fixup data (a hostile file must not make this loop or allocate
    // without end).
    uint64_t dataSize = ld.datasize;
    if (h + dataSize > file.size())
      continue;
    uint32_t startsOff = rd(h + 4, 4), importsOff = rd(h + 8, 4),
             symbolsOff = rd(h + 12, 4), importsCount = rd(h + 16, 4),
             importsFormat = rd(h + 20, 4);
    {
      uint64_t entry = importsFormat == 1 ? 4 : importsFormat == 2 ? 8 : 16;
      if (importsOff > dataSize || importsCount > (dataSize - importsOff) / entry)
        importsCount = 0;
    }
    // The import table: ordinal -> name.
    std::vector<std::string> targets;
    for (uint32_t i = 0; i < importsCount; ++i) {
      int libOrdinal;
      uint64_t nameOff;
      if (importsFormat == 1 || importsFormat == 2) { // IMPORT, IMPORT_ADDEND
        uint32_t w = rd(h + importsOff + i * (importsFormat == 1 ? 4 : 8), 4);
        libOrdinal = int8_t(w & 0xff);
        nameOff = w >> 9;
      } else if (importsFormat == 3) { // IMPORT_ADDEND64
        uint64_t w = rd(h + importsOff + i * 16, 8);
        libOrdinal = int16_t(w & 0xffff);
        nameOff = w >> 32;
      } else {
        break;
      }
      uint64_t p = h + symbolsOff + nameOff;
      StringRef nm = p < file.size() ? StringRef(file.data() + p, strnlen(file.data() + p, file.size() - p)) : StringRef();
      targets.push_back(machoImportName(libs, libOrdinal, nm));
    }
    uint32_t segCount = rd(h + startsOff, 4);
    if (startsOff > dataSize || segCount > (dataSize - startsOff) / 4)
      segCount = 0;
    for (uint32_t si = 0; si < segCount; ++si) {
      uint32_t segInfo = rd(h + startsOff + 4 + 4 * si, 4);
      if (!segInfo)
        continue;
      uint64_t sseg = h + startsOff + segInfo;
      uint16_t pageSize = rd(sseg + 4, 2), format = rd(sseg + 6, 2);
      uint64_t segOffset = rd(sseg + 8, 8);
      uint16_t pageCount = rd(sseg + 20, 2);
      if (sseg + 22 + 2 * uint64_t(pageCount) > h + dataSize || !pageSize)
        continue;
      bool arm64e = format == 1 || format == 9 || format == 12;
      bool offsetTargets = format == 6 || format == 9 || format == 12;
      if (!(format == 2 || format == 6 || arm64e))
        continue; // kernel / firmware / 32-bit formats: not userland 64-bit
      unsigned stride = arm64e ? 8 : 4;
      for (uint16_t pi = 0; pi < pageCount; ++pi) {
        uint16_t start = rd(sseg + 22 + 2 * pi, 2);
        if (start == 0xffff) // DYLD_CHAINED_PTR_START_NONE
          continue;
        uint64_t at = base + segOffset + uint64_t(pi) * pageSize + start;
        // A chain stays in its page: at most pageSize / stride links.
        for (unsigned guard = 0; guard <= pageSize / stride; ++guard) {
          ArrayRef<uint8_t> raw = img.bytesAt(at);
          if (raw.size() < 8)
            break;
          uint64_t v = 0;
          for (unsigned k = 0; k < 8; ++k)
            v |= uint64_t(raw[k]) << (8 * k);
          uint64_t next;
          if (arm64e) {
            bool auth = v >> 63, bind = (v >> 62) & 1;
            next = (v >> 51) & 0x7ff;
            if (bind) {
              uint32_t ord = format == 12 ? (v & 0xffffff) : (v & 0xffff);
              if (ord < targets.size())
                img.imports[at] = targets[ord];
              putPointer(at, 0);
            } else if (auth) {
              putPointer(at, base + (v & 0xffffffff));
            } else {
              uint64_t target = v & 0x7ffffffffffull, high8 = (v >> 43) & 0xff;
              putPointer(at, (offsetTargets ? base + target : target) | (high8 << 56));
            }
          } else {
            bool bind = v >> 63;
            next = (v >> 51) & 0xfff;
            if (bind) {
              uint32_t ord = v & 0xffffff;
              if (ord < targets.size())
                img.imports[at] = targets[ord];
              putPointer(at, 0);
            } else {
              uint64_t target = v & 0xfffffffffull, high8 = (v >> 36) & 0xff;
              putPointer(at, (offsetTargets ? base + target : target) | (high8 << 56));
            }
          }
          if (!next)
            break;
          at += next * stride;
        }
      }
    }
  }

  // Older binaries: bind opcodes (LC_DYLD_INFO). Their rebased pointers are
  // already absolute in the file.
  {
    Error err = Error::success();
    auto addBinds = [&](auto range) {
      for (const MachOBindEntry &b : range)
        img.imports.try_emplace(b.address(),
                                machoImportName(libs, b.ordinal(), b.symbolName()));
    };
    MachOObjectFile &m = const_cast<MachOObjectFile &>(mo);
    addBinds(m.bindTable(err));
    consumeError(std::move(err));
    err = Error::success();
    addBinds(m.lazyBindTable(err));
    consumeError(std::move(err));
    err = Error::success();
    addBinds(m.weakBindTable(err));
    consumeError(std::move(err));
  }

  llvm::sort(img.funcs);
  img.funcs.erase(std::unique(img.funcs.begin(), img.funcs.end()), img.funcs.end());
  for (const auto &[a, imp] : stubs)
    img.nameThunk(a, imp);
}
