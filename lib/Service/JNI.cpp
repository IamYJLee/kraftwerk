//===- JNI.cpp - JNI entry points of native libraries ---------------------===//

#include "kraftwerk/Service/JNI.h"

#include "kraftwerk/Dex/Apk.h"
#include "kraftwerk/Service/DexSession.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <map>
#include <mutex>
#include <set>

using namespace kraftwerk;
using namespace kraftwerk::service;

namespace {

std::mutex extrasMu;
std::map<std::string, Prototype, std::less<>> &extras() {
  static std::map<std::string, Prototype, std::less<>> m;
  return m;
}

CType jniType(llvm::StringRef desc) {
  auto prim = [](const char *s, CType::Class c, unsigned size) {
    return CType{s, c, size, false};
  };
  auto ref = [](std::string s) { return CType{std::move(s), CType::Int, 8, true}; };
  switch (desc.empty() ? 0 : desc.front()) {
  case 'Z': return prim("jboolean", CType::Int, 1);
  case 'B': return prim("jbyte", CType::Int, 1);
  case 'C': return prim("jchar", CType::Int, 2);
  case 'S': return prim("jshort", CType::Int, 2);
  case 'I': return prim("jint", CType::Int, 4);
  case 'J': return prim("jlong", CType::Int, 8);
  case 'F': return prim("jfloat", CType::FP, 4);
  case 'D': return prim("jdouble", CType::FP, 8);
  case 'V': return CType{"void", CType::Void, 0, false};
  case '[': {
    static const std::map<char, const char *> arrays = {
        {'Z', "jbooleanArray"}, {'B', "jbyteArray"}, {'C', "jcharArray"},
        {'S', "jshortArray"},   {'I', "jintArray"},  {'J', "jlongArray"},
        {'F', "jfloatArray"},   {'D', "jdoubleArray"}};
    if (desc.size() == 2)
      if (auto it = arrays.find(desc[1]); it != arrays.end())
        return ref(it->second);
    return ref("jobjectArray");
  }
  default:
    if (desc == "Ljava/lang/String;") return ref("jstring");
    if (desc == "Ljava/lang/Class;") return ref("jclass");
    if (desc == "Ljava/lang/Throwable;") return ref("jthrowable");
    return ref("jobject");
  }
}

/// A C type spelling of jni.h ("const char*", "jint", "jobject").
CType jniCType(llvm::StringRef sp) {
  std::string s = sp.trim().str();
  bool ptr = s.find('*') != std::string::npos;
  if (ptr)
    return CType{s, CType::Int, 8, true};
  static const std::map<std::string, CType> prims = {
      {"void", {"void", CType::Void, 0, false}},
      {"jboolean", {"jboolean", CType::Int, 1, false}},
      {"jbyte", {"jbyte", CType::Int, 1, false}},
      {"jchar", {"jchar", CType::Int, 2, false}},
      {"jshort", {"jshort", CType::Int, 2, false}},
      {"jint", {"jint", CType::Int, 4, false}},
      {"jsize", {"jsize", CType::Int, 4, false}},
      {"jobjectRefType", {"jobjectRefType", CType::Int, 4, false}},
      {"jlong", {"jlong", CType::Int, 8, false}},
      {"jfloat", {"jfloat", CType::FP, 4, false}},
      {"jdouble", {"jdouble", CType::FP, 8, false}}};
  if (auto it = prims.find(s); it != prims.end())
    return it->second;
  // jobject and its kinds, jmethodID, jfieldID, va_list: pointers.
  return CType{s, CType::Int, 8, true};
}

struct JNIFunctionEntry {
  unsigned slot;
  const char *name;
  const char *ret;
  std::vector<const char *> params;
  bool variadic;
};
const std::vector<JNIFunctionEntry> &jniTable() {
  static const std::vector<JNIFunctionEntry> t = {
#include "JNITable.inc"
  };
  return t;
}

/// The type descriptors of a signature's parameters and its return type.
bool splitSignature(llvm::StringRef sig, std::vector<std::string> &params,
                    std::string &ret) {
  if (!sig.consume_front("("))
    return false;
  while (!sig.empty() && sig.front() != ')') {
    size_t n = 0;
    while (n < sig.size() && sig[n] == '[')
      ++n;
    if (n >= sig.size())
      return false;
    if (sig[n] == 'L') {
      size_t semi = sig.find(';', n);
      if (semi == llvm::StringRef::npos)
        return false;
      n = semi + 1;
    } else if (llvm::StringRef("ZBCSIJFD").contains(sig[n])) {
      ++n;
    } else {
      return false;
    }
    params.push_back(sig.take_front(n).str());
    sig = sig.drop_front(n);
  }
  if (!sig.consume_front(")") || sig.empty())
    return false;
  ret = sig.str();
  if (ret != "V") {
    std::vector<std::string> r;
    std::string tail;
    if (!splitSignature(("(" + ret + ")V").c_str(), r, tail) || r.size() != 1)
      return false;
  }
  return true;
}

/// JNI name mangling of one identifier or descriptor part.
std::string mangle(llvm::StringRef s) {
  std::string out;
  for (unsigned char c : s) {
    if (c == '/' || c == '.')
      out += '_';
    else if (c == '_')
      out += "_1";
    else if (c == ';')
      out += "_2";
    else if (c == '[')
      out += "_3";
    else if (llvm::isAlnum(c))
      out += char(c);
    else
      out += llvm::formatv("_0{0:x-4}", unsigned(c)).str();
  }
  return out;
}

bool isIdentifier(llvm::StringRef s) {
  if (s.empty() || s.size() > 128 || llvm::isDigit(s[0]))
    return false;
  return llvm::all_of(s, [](char c) { return llvm::isAlnum(c) || c == '_' || c == '$'; }) ||
         s == "<init>";
}

/// A NUL-terminated string in a mapped, non-executable segment.
std::optional<std::string> cString(const BinaryImage &img, uint64_t addr) {
  if (!addr || img.isExecutable(addr))
    return std::nullopt;
  llvm::ArrayRef<uint8_t> b = img.bytesAt(addr);
  std::string s;
  for (size_t i = 0; i < b.size() && i < 512; ++i) {
    if (!b[i])
      return s;
    s += char(b[i]);
  }
  return std::nullopt;
}

} // namespace

std::optional<Prototype> service::jniPrototype(llvm::StringRef name,
                                               llvm::StringRef sig,
                                               bool isStatic) {
  std::vector<std::string> params;
  std::string ret;
  if (!splitSignature(sig, params, ret))
    return std::nullopt;
  Prototype p;
  p.name = name.str();
  p.ret = jniType(ret);
  p.params.push_back({"env", CType{"JNIEnv *", CType::Int, 8, true}});
  p.params.push_back(isStatic ? std::make_pair(std::string("clazz"), jniType("Ljava/lang/Class;"))
                              : std::make_pair(std::string("thiz"), jniType("Ljava/lang/Object;")));
  for (size_t i = 0; i < params.size(); ++i)
    p.params.push_back({"p" + std::to_string(i), jniType(params[i])});
  p.source = ("JNI " + sig).str();
  return p;
}

std::string service::jniSymbol(llvm::StringRef classDesc, llvm::StringRef method,
                               llvm::StringRef sig, bool withArgs) {
  llvm::StringRef cls = classDesc;
  cls.consume_front("L");
  cls.consume_back(";");
  std::string s = "Java_" + mangle(cls) + "_" + mangle(method);
  if (withArgs) {
    llvm::StringRef args = sig.drop_front().split(')').first;
    s += "__" + mangle(args);
  }
  return s;
}

void service::registerPrototype(const Prototype &p) {
  std::lock_guard<std::mutex> g(extrasMu);
  extras()[p.name] = p;
}

std::optional<Prototype> service::extraPrototype(llvm::StringRef name) {
  std::lock_guard<std::mutex> g(extrasMu);
  auto it = extras().find(name);
  if (it == extras().end())
    return std::nullopt;
  return it->second;
}

unsigned service::addJNIEntryPoints(BinaryImage &img) {
  unsigned found = 0;
  std::set<std::string> used;
  for (const BinaryImage::Segment &sg : img.segments()) {
    if (sg.executable)
      continue;
    const std::vector<uint8_t> &b = sg.bytes;
    // Pointer-sized fields (4 bytes on i386 and ARM).
    const bool arm = img.arch() == BinaryImage::Arch::ARM;
    const unsigned pb =
        img.arch() == BinaryImage::Arch::X86_32 || arm ? 4 : 8;
    uint64_t start = (sg.addr + pb - 1) & ~uint64_t(pb - 1);
    auto ptrAt = [&](uint64_t a) {
      uint64_t v = 0;
      for (unsigned k = 0; k < pb; ++k)
        v |= uint64_t(b[a - sg.addr + k]) << (8 * k);
      return v;
    };
    for (uint64_t a = start; a + 3 * pb <= sg.addr + b.size(); a += pb) {
      uint64_t fn = ptrAt(a + 2 * pb);
      // ARM: bit 0 of a code pointer selects Thumb.
      bool thumb = arm && (fn & 1);
      if (arm)
        fn &= ~uint64_t(1);
      if (!img.isExecutable(fn))
        continue;
      auto name = cString(img, ptrAt(a));
      if (!name || !isIdentifier(*name))
        continue;
      auto sig = cString(img, ptrAt(a + pb));
      if (!sig || sig->empty() || sig->front() != '(')
        continue;
      std::string sym = "jni_" + *name;
      for (unsigned k = 2; used.count(sym) || img.symbolAddress(sym); ++k)
        sym = "jni_" + *name + "_" + std::to_string(k);
      auto proto = jniPrototype(sym, *sig, /*isStatic=*/false);
      if (!proto)
        continue;
      if (thumb)
        img.markThumb(fn);
      img.addFunctionStart(fn, sym);
      used.insert(sym);
      // The function's own name decides its prototype (a symbol wins).
      std::string actual = img.symbolAt(fn).value_or(sym);
      proto->name = actual;
      proto->source = "RegisterNatives table: " + *name + *sig;
      registerPrototype(*proto);
      ++found;
      a += 2 * pb; // the next entry starts after this one
    }
  }
  return found;
}

unsigned service::registerDexNatives(DexSession &dex) {
  constexpr uint32_t kNative = 0x100, kStatic = 0x8;
  unsigned n = 0;
  for (const DexSession::ClassInfo &c : dex.classes()) {
    // Overloaded native methods use the long form of the symbol.
    std::map<std::string, unsigned> count;
    for (const DexSession::MethodInfo &m : c.methods)
      if (m.access & kNative)
        ++count[m.name];
    for (const DexSession::MethodInfo &m : c.methods) {
      if (!(m.access & kNative))
        continue;
      bool isStatic = m.access & kStatic;
      for (bool withArgs : {false, true}) {
        std::string sym = jniSymbol(c.descriptor, m.name, m.proto, withArgs);
        if (auto p = jniPrototype(sym, m.proto, isStatic)) {
          p->source = "JNI: " + c.descriptor + "->" + m.name + m.proto;
          registerPrototype(*p);
        }
      }
      ++n;
    }
  }
  return n;
}

std::vector<ApkLib> service::apkNativeLibs(const std::string &apkPath) {
  std::vector<ApkLib> out;
  auto buf = llvm::MemoryBuffer::getFile(apkPath, /*IsText=*/false,
                                         /*RequiresNullTerminator=*/false);
  if (!buf)
    return out;
  std::vector<uint8_t> data((*buf)->getBuffer().begin(), (*buf)->getBuffer().end());
  auto zip = dex::ZipArchive::open(std::move(data));
  if (!zip) {
    llvm::consumeError(zip.takeError());
    return out;
  }
  for (const auto &e : zip->entries()) {
    llvm::StringRef n = e.name;
    if (!n.starts_with("lib/") || !n.ends_with(".so"))
      continue;
    llvm::SmallVector<llvm::StringRef, 4> parts;
    n.split(parts, '/');
    if (parts.size() != 3)
      continue;
    out.push_back({e.name, parts[1].str(), e.size});
  }
  return out;
}

std::string service::extractApkEntry(const std::string &apkPath,
                                     const std::string &entry,
                                     std::string &error) {
  if (llvm::StringRef(entry).contains("..")) {
    error = "bad entry name";
    return "";
  }
  auto buf = llvm::MemoryBuffer::getFile(apkPath, false, false);
  if (!buf) {
    error = "cannot read " + apkPath;
    return "";
  }
  std::vector<uint8_t> data((*buf)->getBuffer().begin(), (*buf)->getBuffer().end());
  auto zip = dex::ZipArchive::open(std::move(data));
  if (!zip) {
    error = llvm::toString(zip.takeError());
    return "";
  }
  const auto *e = zip->find(entry);
  if (!e) {
    error = "no entry " + entry + " in " + apkPath;
    return "";
  }
  auto bytes = zip->extract(*e);
  if (!bytes) {
    error = llvm::toString(bytes.takeError());
    return "";
  }
  llvm::SmallString<256> path(apkPath + ".kraftwerk-libs");
  llvm::sys::path::append(path, entry);
  llvm::sys::fs::create_directories(llvm::sys::path::parent_path(path));
  std::error_code ec;
  llvm::raw_fd_ostream os(path, ec);
  if (ec) {
    error = "cannot write " + path.str().str();
    return "";
  }
  os.write(reinterpret_cast<const char *>(bytes->data()), bytes->size());
  return path.str().str();
}

std::optional<Prototype> service::jniFunction(unsigned slot) {
  for (const JNIFunctionEntry &e : jniTable())
    if (e.slot == slot) {
      Prototype p;
      p.name = e.name;
      p.ret = jniCType(e.ret);
      for (size_t i = 0; i < e.params.size(); ++i)
        p.params.push_back({i == 0 ? "env" : "", jniCType(e.params[i])});
      p.variadic = e.variadic;
      p.source = "jni.h";
      return p;
    }
  return std::nullopt;
}
