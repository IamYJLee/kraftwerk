//===- Prototypes.cpp - C prototypes and types from system headers --------===//
//
// The databases are gzip-compressed JSON files in data/protos (see
// scripts/gen-protos.py), embedded by PrototypeData.c and parsed on first
// use.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Service/Prototypes.h"

#include <map>
#include "kraftwerk/Service/JNI.h"

#include "llvm/Demangle/Demangle.h"
#include "llvm/Demangle/MicrosoftDemangle.h"
#include "llvm/Demangle/MicrosoftDemangleNodes.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"

#include <zlib.h>

#include <mutex>

using namespace kraftwerk;
using namespace kraftwerk::service;
namespace json = llvm::json;

extern "C" {
extern const unsigned char kraftwerk_protos_win64[];
extern const unsigned char kraftwerk_protos_win64_end[];
extern const unsigned char kraftwerk_protos_linux64[];
extern const unsigned char kraftwerk_protos_linux64_end[];
}

namespace {

bool gunzip(const unsigned char *data, size_t size, std::string &out,
            std::string &error) {
  z_stream zs{};
  if (inflateInit2(&zs, 16 + MAX_WBITS) != Z_OK) {
    error = "inflateInit2 failed";
    return false;
  }
  zs.next_in = const_cast<unsigned char *>(data);
  zs.avail_in = unsigned(size);
  char buf[1 << 16];
  int rc;
  do {
    zs.next_out = reinterpret_cast<unsigned char *>(buf);
    zs.avail_out = sizeof(buf);
    rc = inflate(&zs, Z_NO_FLUSH);
    if (rc != Z_OK && rc != Z_STREAM_END) {
      error = zs.msg ? zs.msg : "inflate failed";
      inflateEnd(&zs);
      return false;
    }
    out.append(buf, sizeof(buf) - zs.avail_out);
  } while (rc != Z_STREAM_END);
  inflateEnd(&zs);
  return true;
}

CType typeFrom(const json::Value *v) {
  CType t;
  const json::Object *o = v ? v->getAsObject() : nullptr;
  if (!o)
    return t;
  t.spelling = o->getString("spelling").value_or("").str();
  llvm::StringRef cls = o->getString("class").value_or("int");
  t.cls = cls == "fp" ? CType::FP
          : cls == "record" ? CType::Record
          : cls == "void" ? CType::Void
                          : CType::Int;
  t.size = unsigned(o->getInteger("size").value_or(0));
  t.pointer = o->getBoolean("pointer").value_or(false);
  return t;
}

/// "kernel32.dll!Sleep", "__imp_Sleep", "Sleep@4" -> "Sleep".
llvm::StringRef plainName(llvm::StringRef name) {
  if (size_t bang = name.rfind('!'); bang != llvm::StringRef::npos)
    name = name.substr(bang + 1);
  name.consume_front("__imp_");
  return name;
}

} // namespace

std::string Prototype::text() const {
  // Constructors and destructors (a member without return type) show none.
  std::string s = ret.spelling.empty() ? (hasThis || retUnknown ? "" : "void ") : ret.spelling + " ";
  s += name + "(";
  // `this` and the hidden return pointer are implied by the C++ syntax.
  size_t first = (hasThis ? 1 : 0) + (hiddenReturn ? 1 : 0);
  for (size_t i = first; i < params.size(); ++i) {
    if (i > first)
      s += ", ";
    s += params[i].second.spelling;
    if (!params[i].first.empty())
      s += " " + params[i].first;
  }
  if (variadic)
    s += params.size() == first ? "..." : ", ...";
  else if (params.size() == first && !hasThis && !hiddenReturn)
    s += "void";
  return s + ")";
}

std::string RecordType::text() const {
  std::string s = (isUnion ? "union " : "struct ") + name + " { // " +
                  std::to_string(size) + " bytes\n";
  for (const RecordField &f : fields) {
    s += "  " + f.type.spelling + " " + f.name + ";";
    if (f.bitOffset >= 0) {
      s += " // +" + llvm::formatv("{0:x}", f.bitOffset / 8).str();
      if (f.bitOffset % 8)
        s += llvm::formatv(" bit {0}", f.bitOffset % 8).str();
    }
    s += "\n";
  }
  return s + "};";
}

void PrototypeDB::load(const unsigned char *begin, const unsigned char *end,
                       const std::string &source) {
  sourceName = source;
  std::string text;
  if (!gunzip(begin, size_t(end - begin), text, loadError))
    return;
  auto parsed = json::parse(text);
  if (!parsed) {
    loadError = llvm::toString(parsed.takeError());
    return;
  }
  const json::Object *root = parsed->getAsObject();
  if (!root) {
    loadError = "not an object";
    return;
  }
  if (const json::Object *fs = root->getObject("functions"))
    for (const auto &[name, v] : *fs) {
      const json::Object *o = v.getAsObject();
      if (!o)
        continue;
      Prototype p;
      p.name = name.str();
      p.ret = typeFrom(o->get("ret"));
      p.variadic = o->getBoolean("variadic").value_or(false);
      p.source = source;
      if (const json::Array *ps = o->getArray("params"))
        for (const json::Value &pv : *ps)
          if (const json::Array *pa = pv.getAsArray(); pa && pa->size() == 2)
            p.params.push_back(
                {(*pa)[0].getAsString().value_or("").str(), typeFrom(&(*pa)[1])});
      functions.emplace(p.name, std::move(p));
    }
  if (const json::Object *rs = root->getObject("records"))
    for (const auto &[name, v] : *rs) {
      const json::Object *o = v.getAsObject();
      if (!o)
        continue;
      RecordType r;
      r.name = name.str();
      r.isUnion = o->getString("kind").value_or("") == "union";
      r.size = unsigned(o->getInteger("size").value_or(0));
      r.align = unsigned(o->getInteger("align").value_or(0));
      if (const json::Array *fs = o->getArray("fields"))
        for (const json::Value &fv : *fs)
          if (const json::Array *fa = fv.getAsArray(); fa && fa->size() == 3)
            r.fields.push_back({(*fa)[0].getAsString().value_or("").str(),
                                typeFrom(&(*fa)[1]),
                                (*fa)[2].getAsInteger().value_or(-1)});
      records.emplace(r.name, std::move(r));
    }
  if (const json::Object *ts = root->getObject("typedefs"))
    for (const auto &[name, v] : *ts)
      typedefs.emplace(name.str(), typeFrom(&v));
  if (const json::Object *es = root->getObject("enums"))
    for (const auto &[name, v] : *es) {
      auto &list = enums[name.str()];
      if (const json::Array *a = v.getAsArray())
        for (const json::Value &cv : *a)
          if (const json::Array *c = cv.getAsArray(); c && c->size() == 2)
            list.push_back({(*c)[0].getAsString().value_or("").str(),
                            (*c)[1].getAsInteger().value_or(0)});
    }
  ok = true;
}

const PrototypeDB &PrototypeDB::forConvention(x86::Convention conv) {
  static PrototypeDB win, glibc;
  static std::once_flag winOnce, glibcOnce;
  if (conv == x86::Convention::Win64) {
    std::call_once(winOnce, [] {
      win.load(kraftwerk_protos_win64, kraftwerk_protos_win64_end,
               "win64 headers");
    });
    return win;
  }
  std::call_once(glibcOnce, [] {
    glibc.load(kraftwerk_protos_linux64, kraftwerk_protos_linux64_end,
               "glibc headers");
  });
  return glibc;
}

/// The ARM EABI run-time helpers (division, 64-bit arithmetic, soft-float,
/// memory) that armeabi code calls; the C library headers do not declare
/// them. Sizes are ARM's (int, long and pointers 4 bytes).
static std::optional<Prototype> aeabiPrototype(llvm::StringRef name) {
  static const std::map<std::string, Prototype> table = [] {
    std::map<std::string, Prototype> t;
    CType i{"int", CType::Int, 4, false}, u{"unsigned int", CType::Int, 4, false},
        ll{"long long", CType::Int, 8, false},
        ull{"unsigned long long", CType::Int, 8, false},
        d{"double", CType::FP, 8, false}, f{"float", CType::FP, 4, false},
        vp{"void *", CType::Int, 4, true}, cvp{"const void *", CType::Int, 4, true},
        sz{"size_t", CType::Int, 4, false}, v{"void", CType::Void, 0, false};
    auto add = [&](const char *n, CType ret,
                   std::vector<std::pair<std::string, CType>> ps) {
      Prototype p;
      p.name = n;
      p.ret = ret;
      p.params = std::move(ps);
      p.source = "ARM run-time ABI";
      t[n] = p;
    };
    add("__aeabi_idiv", i, {{"numerator", i}, {"denominator", i}});
    add("__aeabi_uidiv", u, {{"numerator", u}, {"denominator", u}});
    // {quotient, remainder} in r0, r1: the quotient.
    add("__aeabi_idivmod", i, {{"numerator", i}, {"denominator", i}});
    add("__aeabi_uidivmod", u, {{"numerator", u}, {"denominator", u}});
    add("__aeabi_ldivmod", ll, {{"numerator", ll}, {"denominator", ll}});
    add("__aeabi_uldivmod", ull, {{"numerator", ull}, {"denominator", ull}});
    add("__aeabi_lmul", ll, {{"a", ll}, {"b", ll}});
    for (const char *n : {"__aeabi_llsl", "__aeabi_llsr", "__aeabi_lasr"})
      add(n, ll, {{"value", ll}, {"shift", i}});
    for (const char *n : {"__aeabi_memcpy", "__aeabi_memcpy4", "__aeabi_memcpy8",
                          "__aeabi_memmove", "__aeabi_memmove4",
                          "__aeabi_memmove8"})
      add(n, v, {{"dest", vp}, {"src", cvp}, {"n", sz}});
    // Note the order: dest, n, c.
    for (const char *n : {"__aeabi_memset", "__aeabi_memset4", "__aeabi_memset8"})
      add(n, v, {{"dest", vp}, {"n", sz}, {"c", i}});
    for (const char *n : {"__aeabi_memclr", "__aeabi_memclr4", "__aeabi_memclr8"})
      add(n, v, {{"dest", vp}, {"n", sz}});
    for (const char *n : {"__aeabi_dadd", "__aeabi_dsub", "__aeabi_drsub",
                          "__aeabi_dmul", "__aeabi_ddiv"})
      add(n, d, {{"a", d}, {"b", d}});
    for (const char *n : {"__aeabi_fadd", "__aeabi_fsub", "__aeabi_frsub",
                          "__aeabi_fmul", "__aeabi_fdiv"})
      add(n, f, {{"a", f}, {"b", f}});
    for (const char *n : {"__aeabi_dcmpeq", "__aeabi_dcmplt", "__aeabi_dcmple",
                          "__aeabi_dcmpge", "__aeabi_dcmpgt", "__aeabi_dcmpun"})
      add(n, i, {{"a", d}, {"b", d}});
    for (const char *n : {"__aeabi_fcmpeq", "__aeabi_fcmplt", "__aeabi_fcmple",
                          "__aeabi_fcmpge", "__aeabi_fcmpgt", "__aeabi_fcmpun"})
      add(n, i, {{"a", f}, {"b", f}});
    add("__aeabi_i2d", d, {{"a", i}});
    add("__aeabi_ui2d", d, {{"a", u}});
    add("__aeabi_l2d", d, {{"a", ll}});
    add("__aeabi_ul2d", d, {{"a", ull}});
    add("__aeabi_i2f", f, {{"a", i}});
    add("__aeabi_ui2f", f, {{"a", u}});
    add("__aeabi_l2f", f, {{"a", ll}});
    add("__aeabi_ul2f", f, {{"a", ull}});
    add("__aeabi_d2iz", i, {{"a", d}});
    add("__aeabi_d2uiz", u, {{"a", d}});
    add("__aeabi_d2lz", ll, {{"a", d}});
    add("__aeabi_d2ulz", ull, {{"a", d}});
    add("__aeabi_f2iz", i, {{"a", f}});
    add("__aeabi_f2uiz", u, {{"a", f}});
    add("__aeabi_f2lz", ll, {{"a", f}});
    add("__aeabi_f2ulz", ull, {{"a", f}});
    add("__aeabi_f2d", d, {{"a", f}});
    add("__aeabi_d2f", f, {{"a", d}});
    add("__aeabi_read_tp", vp, {});
    return t;
  }();
  auto it = table.find(name.str());
  if (it == table.end())
    return std::nullopt;
  return it->second;
}

/// Common Darwin / libdispatch / Blocks / Objective-C runtime entry points
/// absent from the bundled glibc and Win64 headers.
static std::optional<Prototype> darwinPrototype(llvm::StringRef name) {
  static const std::map<std::string, Prototype> table = [] {
    std::map<std::string, Prototype> t;
    CType v{"void", CType::Void, 0, false}, i{"int", CType::Int, 4, false},
        l{"long", CType::Int, 8, false}, ul{"unsigned long", CType::Int, 8, false},
        u64{"uint64_t", CType::Int, 8, false},
        vp{"void *", CType::Int, 8, true},
        cvp{"const void *", CType::Int, 8, true},
        cstr{"const char *", CType::Int, 8, true},
        vpp{"void **", CType::Int, 8, true};
    auto add = [&](const char *n, CType ret,
                   std::vector<std::pair<std::string, CType>> ps) {
      Prototype p;
      p.name = n;
      p.ret = ret;
      p.params = std::move(ps);
      p.source = "Darwin runtime";
      t[n] = p;
    };
    add("dispatch_main", v, {});
    add("dispatch_async", v, {{"queue", vp}, {"block", vp}});
    add("dispatch_sync", v, {{"queue", vp}, {"block", vp}});
    add("dispatch_barrier_async", v, {{"queue", vp}, {"block", vp}});
    add("dispatch_barrier_sync", v, {{"queue", vp}, {"block", vp}});
    add("dispatch_after", v, {{"when", u64}, {"queue", vp}, {"block", vp}});
    add("dispatch_once", v, {{"predicate", vp}, {"block", vp}});
    add("dispatch_queue_create", vp, {{"label", cstr}, {"attr", vp}});
    add("dispatch_get_global_queue", vp, {{"identifier", l}, {"flags", ul}});
    add("dispatch_semaphore_create", vp, {{"value", l}});
    add("dispatch_semaphore_wait", l, {{"dsema", vp}, {"timeout", u64}});
    add("dispatch_semaphore_signal", l, {{"dsema", vp}});
    add("dispatch_retain", v, {{"object", vp}});
    add("dispatch_release", v, {{"object", vp}});
    add("dispatch_time", u64, {{"when", u64}, {"delta", l}});
    add("_Block_object_assign", v, {{"dst", vp}, {"src", cvp}, {"flags", i}});
    add("_Block_object_dispose", v, {{"object", cvp}, {"flags", i}});
    add("_Block_copy", vp, {{"aBlock", cvp}});
    add("_Block_release", v, {{"aBlock", cvp}});
    add("objc_retain", vp, {{"obj", vp}});
    add("objc_release", v, {{"obj", vp}});
    add("objc_autorelease", vp, {{"obj", vp}});
    add("objc_autoreleaseReturnValue", vp, {{"obj", vp}});
    add("objc_retainAutoreleasedReturnValue", vp, {{"obj", vp}});
    add("objc_claimAutoreleasedReturnValue", vp, {{"obj", vp}});
    add("objc_autoreleasePoolPush", vp, {});
    add("objc_autoreleasePoolPop", v, {{"pool", vp}});
    add("objc_storeStrong", v, {{"location", vpp}, {"obj", vp}});
    add("objc_destroyWeak", v, {{"location", vpp}});
    add("objc_loadWeakRetained", vp, {{"location", vpp}});
    add("objc_initWeak", vp, {{"location", vpp}, {"val", vp}});
    add("objc_copyWeak", v, {{"to", vpp}, {"from", vpp}});
    add("objc_moveWeak", v, {{"to", vpp}, {"from", vpp}});
    return t;
  }();
  auto it = table.find(name.str());
  if (it != table.end())
    return it->second;
  if (name.starts_with("_")) {
    it = table.find(name.drop_front().str());
    if (it != table.end())
      return it->second;
  }
  return std::nullopt;
}

std::optional<Prototype> PrototypeDB::function(llvm::StringRef name) const {
  llvm::StringRef plain = plainName(name);
  if (plain.starts_with("__aeabi_"))
    if (auto p = aeabiPrototype(plain))
      return p;
  if (auto p = darwinPrototype(plain))
    return p;
  // JNI entry points found in the binary or declared in the app's DEX.
  if (auto p = extraPrototype(plain))
    return p;
  if (plain.starts_with("?") || plain.starts_with("_Z"))
    return prototypeFromMangledName(plain);
  auto it = functions.find(plain);
  if (it == functions.end()) {
    // stdcall-decorated or underscore-prefixed spellings.
    llvm::StringRef base = plain.split('@').first;
    it = functions.find(base);
    if (it == functions.end() && base.consume_front("_"))
      it = functions.find(base);
    if (it == functions.end())
      return std::nullopt;
  }
  return it->second;
}

const RecordType *PrototypeDB::record(llvm::StringRef name) const {
  auto it = records.find(name);
  return it == records.end() ? nullptr : &it->second;
}

std::optional<CType> PrototypeDB::typedefOf(llvm::StringRef name) const {
  auto it = typedefs.find(name);
  if (it == typedefs.end())
    return std::nullopt;
  return it->second;
}

const RecordType *PrototypeDB::recordForType(llvm::StringRef name,
                                             bool throughPointer) const {
  std::string cur = name.str();
  for (int depth = 0; depth < 16; ++depth) {
    llvm::StringRef s = llvm::StringRef(cur).trim();
    s.consume_front("const ");
    s.consume_front("struct ");
    s.consume_front("union ");
    s = s.trim();
    if (throughPointer && s.ends_with("*")) {
      s = s.drop_back().trim();
      throughPointer = false;
    }
    if (const RecordType *r = record(s))
      return r;
    auto t = typedefOf(s);
    if (!t || t->spelling == s)
      return nullptr;
    cur = t->spelling;
  }
  return nullptr;
}

const std::vector<std::pair<std::string, int64_t>> *
PrototypeDB::enumConstants(llvm::StringRef name) const {
  auto it = enums.find(name);
  return it == enums.end() ? nullptr : &it->second;
}

std::vector<std::string> PrototypeDB::search(llvm::StringRef prefix,
                                             unsigned limit) const {
  std::vector<std::string> out;
  auto scan = [&](const auto &map) {
    for (auto it = map.lower_bound(prefix);
         it != map.end() && out.size() < limit &&
         llvm::StringRef(it->first).starts_with(prefix);
         ++it)
      out.push_back(it->first);
  };
  scan(functions);
  scan(records);
  scan(typedefs);
  return out;
}

//===----------------------------------------------------------------------===//
// C++ manglings
//===----------------------------------------------------------------------===//

namespace {

using namespace llvm::ms_demangle;

CType msType(TypeNode *t) {
  CType c;
  if (!t)
    return c;
  c.spelling = t->toString();
  if (t->kind() == NodeKind::PrimitiveType) {
    switch (static_cast<PrimitiveTypeNode *>(t)->PrimKind) {
    case PrimitiveKind::Void: c.cls = CType::Void; break;
    case PrimitiveKind::Float: c.cls = CType::FP; c.size = 4; break;
    case PrimitiveKind::Double:
    case PrimitiveKind::Ldouble: c.cls = CType::FP; c.size = 8; break;
    case PrimitiveKind::Bool:
    case PrimitiveKind::Char:
    case PrimitiveKind::Schar:
    case PrimitiveKind::Uchar:
    case PrimitiveKind::Char8: c.size = 1; break;
    case PrimitiveKind::Short:
    case PrimitiveKind::Ushort:
    case PrimitiveKind::Char16:
    case PrimitiveKind::Wchar: c.size = 2; break;
    case PrimitiveKind::Int64:
    case PrimitiveKind::Uint64:
    case PrimitiveKind::Nullptr: c.size = 8; break;
    default: c.size = 4; break;
    }
  } else if (t->kind() == NodeKind::TagType) {
    // A class or struct by value: its size is not in the mangling.
    c.cls = CType::Record;
    auto *tag = static_cast<TagTypeNode *>(t);
    if (tag->Tag == TagKind::Enum) {
      c.cls = CType::Int;
      c.size = 4;
    }
  } else {
    c.size = 8; // pointers, references, member pointers
    c.pointer = t->kind() == NodeKind::PointerType;
  }
  return c;
}

std::optional<Prototype> fromMicrosoft(llvm::StringRef name) {
  Demangler d;
  std::string_view sv(name.data(), name.size());
  SymbolNode *sym = d.parse(sv);
  if (d.Error || !sym || sym->kind() != NodeKind::FunctionSymbol)
    return std::nullopt;
  FunctionSignatureNode *sig = static_cast<FunctionSymbolNode *>(sym)->Signature;
  if (!sig || (sig->FunctionClass & FC_NoParameterList))
    return std::nullopt;
  Prototype p;
  auto *fsym = static_cast<FunctionSymbolNode *>(sym);
  p.name = fsym->Name ? fsym->Name->toString(OF_NoCallingConvention)
                      : sym->toString(OF_NoCallingConvention);
  p.source = "msvc mangling";
  p.ret = msType(sig->ReturnType);
  if (!sig->ReturnType) { // constructors and destructors: no return type
    p.ret.cls = CType::Void;
    p.ret.spelling.clear();
  }
  p.variadic = sig->IsVariadic;
  bool member = !(sig->FunctionClass & FC_Global) &&
                !(sig->FunctionClass & FC_Static);
  if (member) {
    p.hasThis = true;
    // `this` points to the class: the qualified name up to the method.
    llvm::StringRef qn(p.name);
    size_t colons = qn.rfind("::");
    std::string cls = colons == llvm::StringRef::npos ? "" : qn.take_front(colons).str();
    p.params.push_back({"this", CType{cls.empty() ? "void *" : cls + " *", CType::Int, 8, true}});
  }
  // A class returned by value comes back through a hidden pointer (always
  // for member functions; free functions return small PODs in rax, which
  // this overestimates by one argument).
  if (p.ret.cls == CType::Record) {
    p.hiddenReturn = true;
    p.params.push_back({"__return", CType{p.ret.spelling + " *", CType::Int, 8, true}});
  }
  if (sig->Params)
    for (size_t i = 0; i < sig->Params->Count; ++i) {
      Node *n = sig->Params->Nodes[i];
      CType t = msType(static_cast<TypeNode *>(n));
      if (t.cls == CType::Void)
        continue; // (void)
      // By-value classes are passed in a register (1, 2, 4, 8 bytes) or
      // by reference: an integer register either way.
      if (t.cls == CType::Record)
        t.cls = CType::Int;
      p.params.push_back({"", t});
    }
  return p;
}

/// Splits the demangled parameter list "(int, double, QString const&)" at
/// top-level commas.
std::vector<std::string> splitParams(llvm::StringRef list) {
  std::vector<std::string> out;
  int depth = 0;
  size_t start = 0;
  for (size_t i = 0; i < list.size(); ++i) {
    char c = list[i];
    if (c == '(' || c == '<' || c == '[')
      ++depth;
    else if (c == ')' || c == '>' || c == ']')
      --depth;
    else if (c == ',' && depth == 0) {
      out.push_back(list.slice(start, i).trim().str());
      start = i + 1;
    }
  }
  if (!list.trim().empty())
    out.push_back(list.substr(start).trim().str());
  return out;
}

std::optional<Prototype> fromItanium(llvm::StringRef name) {
  llvm::ItaniumPartialDemangler d;
  std::string owned = name.str();
  if (d.partialDemangle(owned.c_str()) || !d.isFunction())
    return std::nullopt;
  Prototype p;
  p.source = "itanium mangling";
  size_t n = 0;
  if (char *fname = d.getFunctionName(nullptr, &n)) {
    p.name = fname;
    std::free(fname);
  }
  std::string params;
  if (char *ps = d.getFunctionParameters(nullptr, &n)) {
    params = ps;
    std::free(ps);
  }
  llvm::StringRef list = llvm::StringRef(params).trim();
  if (list.consume_front("(") && list.consume_back(")")) {
    for (const std::string &s : splitParams(list)) {
      if (s == "void")
        continue;
      if (s == "...") {
        p.variadic = true;
        continue;
      }
      CType t;
      t.spelling = s;
      bool fp = s == "float" || s == "double" || s == "long double";
      t.cls = fp ? CType::FP : CType::Int;
      t.size = s == "float" ? 4 : 8;
      p.params.push_back({"", t});
    }
  }
  if (char *rt = d.getFunctionReturnType(nullptr, &n)) {
    p.ret.spelling = rt;
    std::free(rt);
  }
  llvm::StringRef ret = p.ret.spelling;
  p.retUnknown = ret.empty();
  p.ret.cls = ret.empty() || ret == "void" ? CType::Void
              : ret == "float" || ret == "double" ? CType::FP
                                                  : CType::Int;
  // A function in a class scope that is not a constructor/destructor
  // could be static; assume a member (one argument too many at worst).
  if (char *ctx = d.getFunctionDeclContextName(nullptr, &n)) {
    if (*ctx) {
      p.hasThis = true;
      p.params.insert(p.params.begin(),
                      {"this", CType{std::string(ctx) + " *", CType::Int, 8, true}});
    }
    std::free(ctx);
  }
  return p;
}

} // namespace

std::optional<Prototype>
service::prototypeFromMangledName(llvm::StringRef name) {
  if (name.starts_with("?"))
    return fromMicrosoft(name);
  if (name.starts_with("_Z"))
    return fromItanium(name);
  return std::nullopt;
}
