//===- Tools.cpp - Tools the agent can call on a session ------------------===//

#include "kraftwerk/Service/Tools.h"
#include "kraftwerk/Service/VarNames.h"
#include "kraftwerk/Service/CVE.h"
#include "kraftwerk/Service/SourceLayout.h"
#include <set>
#include "kraftwerk/Service/Prototypes.h"

#include "kraftwerk/Service/Analysis.h"
#include "kraftwerk/Service/FunctionEmulator.h"
#include "kraftwerk/Service/LiftPipeline.h"
#include "kraftwerk/Service/LLVMMBA.h"

#ifdef KRAFTWERK_HAVE_SIMBA
#include "simba/Core.h"
#endif

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <cctype>
#include <thread>
#include <map>
#include <mutex>

using namespace kraftwerk;
using namespace kraftwerk::service;
using llvm::formatv;
namespace json = llvm::json;

namespace {

struct ToolError {
  std::string message;
};

std::string hex(uint64_t v) { return formatv("{0:x}", v).str(); }

std::string escapeText(llvm::StringRef s) {
  std::string out;
  for (char c : s) {
    if (c == '\n')
      out += "\\n";
    else if (c == '\r')
      out += "\\r";
    else if (c == '\t')
      out += "\\t";
    else if (c == '"')
      out += "\\\"";
    else
      out += c;
  }
  return out;
}

/// An address argument: a number, "0x..." or a name.
uint64_t argAddr(ToolContext &ctx, const json::Object &a, llvm::StringRef key,
                 std::optional<uint64_t> def = std::nullopt) {
  const json::Value *v = a.get(key);
  if (!v) {
    if (def)
      return *def;
    throw ToolError{"missing argument '" + key.str() + "'"};
  }
  if (auto n = v->getAsUINT64())
    return *n;
  if (auto n = v->getAsInteger())
    return uint64_t(*n);
  if (auto s = v->getAsString()) {
    if (auto addr = ctx.session.addressOf(s->str()))
      return *addr;
    throw ToolError{"unknown address or name '" + s->str() + "'"};
  }
  throw ToolError{"argument '" + key.str() + "' must be an address"};
}

int64_t argInt(const json::Object &a, llvm::StringRef key, int64_t def) {
  const json::Value *v = a.get(key);
  if (!v)
    return def;
  if (auto n = v->getAsInteger())
    return *n;
  if (auto s = v->getAsString()) {
    int64_t n;
    llvm::StringRef t = *s;
    if (t.consume_front("0x") ? !t.getAsInteger(16, n) : !t.getAsInteger(10, n))
      return n;
  }
  return def;
}

uint64_t argU64(const json::Value &v) {
  if (auto n = v.getAsUINT64())
    return *n;
  if (auto n = v.getAsInteger())
    return uint64_t(*n);
  if (auto s = v.getAsString()) {
    uint64_t n;
    llvm::StringRef t = *s;
    bool neg = t.consume_front("-");
    if (t.consume_front("0x") ? !t.getAsInteger(16, n) : !t.getAsInteger(10, n))
      return neg ? uint64_t(-int64_t(n)) : n;
  }
  throw ToolError{"expected an integer"};
}

std::string argStr(const json::Object &a, llvm::StringRef key,
                   std::string def = "") {
  if (auto s = a.getString(key))
    return s->str();
  return def;
}

bool argBool(const json::Object &a, llvm::StringRef key, bool def) {
  if (auto b = a.getBoolean(key))
    return *b;
  return def;
}

std::vector<uint8_t> parseHexBytes(llvm::StringRef s) {
  std::string digits;
  for (char c : s)
    if (llvm::isHexDigit(c))
      digits += c;
  if (digits.size() % 2)
    throw ToolError{"odd number of hex digits"};
  std::vector<uint8_t> out;
  for (size_t i = 0; i < digits.size(); i += 2)
    out.push_back(llvm::hexFromNibbles(digits[i], digits[i + 1]));
  return out;
}

json::Object schema(std::initializer_list<std::pair<const char *, json::Value>> props,
                    std::vector<std::string> required = {}) {
  json::Object p;
  for (auto &[k, v] : props)
    p[k] = v;
  json::Array req;
  for (auto &r : required)
    req.push_back(r);
  return json::Object{
      {"type", "object"}, {"properties", std::move(p)}, {"required", std::move(req)}};
}

json::Value prop(const char *type, const char *desc) {
  return json::Object{{"type", type}, {"description", desc}};
}

const char *kAddrDesc = "address as \"0x...\" or a function name";

std::string defaultAbi(ToolContext &ctx, const json::Object &a) {
  std::string abi = argStr(a, "abi", ctx.defaultAbi);
  if (abi.empty())
    abi = ctx.session.defaultAbi();
  if (abi == "none")
    abi = "";
  return abi;
}

std::string disasmLines(ToolContext &ctx, uint64_t addr, unsigned count,
                        bool before = false) {
  auto img = ctx.session.image();
  auto comments = ctx.session.comments();
  std::string out;
  llvm::raw_string_ostream os(out);
  for (const Insn &in : before ? ctx.session.listingBefore(addr, count)
                               : ctx.session.listing(addr, count)) {
    std::string label = ctx.session.nameAt(in.addr);
    if (!label.empty())
      os << label << ":\n";
    os << "  " << hex(in.addr) << "  " << in.text;
    std::string note;
    if (in.target) {
      std::string n = ctx.session.nameAt(*in.target);
      if (!n.empty())
        note = n;
    } else if (in.memRef) {
      std::string n = ctx.session.nameAt(*in.memRef);
      if (!n.empty())
        note = n;
    }
    auto c = comments.find(in.addr);
    if (c != comments.end())
      note += (note.empty() ? "" : "; ") + c->second;
    if (!note.empty())
      os << "    ; " << note;
    os << "\n";
  }
  return out;
}

const TextView &viewOf(const LiftResult &r, llvm::StringRef view) {
  if (view == "mach")
    return r.mach;
  if (view == "llvm")
    return r.llvm;
  if (view == "asm")
    return r.assembly;
  if (view == "c" && !r.pseudoC.text.empty())
    return r.pseudoC;
  return r.llvmOpt;
}

std::string liftSummary(const LiftResult &r) {
  unsigned unresolved = 0, stubs = 0, imports = 0;
  for (auto &d : r.diagnostics) {
    unresolved += d.kind == "unresolved";
    stubs += d.kind == "stub";
    imports += d.kind == "import";
  }
  return formatv("; {0} instructions lifted, {1} ops, {2} unresolved jumps, "
                 "{3} stubs, {4} jumps to imports; resolution: {5} "
                 "iterations, {6} tables, {7} constant targets, {8} constant "
                 "branches ({10} proven opaque predicates); {9:f2}s\n",
                 r.instructions, r.ops, unresolved, stubs, imports,
                 r.stats.iterations, r.stats.tables, r.stats.constantTargets,
                 r.stats.foldedBranches, r.seconds, r.stats.provenBranches)
      .str();
}

LiftResult liftFor(ToolContext &ctx, const json::Object &a, bool wantText,
                   std::set<uint64_t> *deps = nullptr);

/// The `lift` tool's text, before variable names are applied (stored lifts
/// keep the printer's names; see VarNames.h).
std::string liftToolText(ToolContext &ctx, const json::Object &a) {
                 // Stored lifts (the project database): the same request
                 // on the same image state is not lifted again; renames
                 // update the stored text.
                 uint64_t addr = argAddr(ctx, a, "addr");
                 std::string view = argStr(a, "view", "llvm_o2");
                 std::optional<bool> snapOpt = a.getBoolean("snapshot");
                 std::string key = llvm::formatv(
                     "tool:lift:{0}:{1}:{2}:{3}:{4}:{5}:{6}:{7}",
                     ctx.session.stateOfImage(), addr, view, defaultAbi(ctx, a),
                     argBool(a, "resolve", true), argBool(a, "mba", false),
                     argBool(a, "callee_arity", true),
                     argStr(a, "returns", "rax")).str() +
                     (argBool(a, "devirtualize", false) ? ":devirt" : "") +
                     (snapOpt.has_value() ? (*snapOpt ? ":snap" : ":nosnap") : "");
                 if (auto stored = ctx.session.cachedLift(key))
                   return *stored;
                 std::set<uint64_t> deps{addr};
                 LiftResult r = liftFor(ctx, a, true, &deps);
                 if (!r.ok)
                   throw ToolError{"lift failed: " + r.error};
                 std::string sig;
                 for (auto &d : r.diagnostics)
                   if (llvm::StringRef(d.message).starts_with("C signature") ||
                       llvm::StringRef(d.message).contains("devirtualized"))
                     sig += "; " + d.message + "\n";
                 std::string text = sig + viewOf(r, view).text + liftSummary(r);
                 if (!(ctx.cancel && ctx.cancel->load()))
                   ctx.session.storeLift(key, addr, deps, text);
                 return text;
               }


LiftResult liftFor(ToolContext &ctx, const json::Object &a, bool wantText,
                   std::set<uint64_t> *deps) {
  uint64_t addr = argAddr(ctx, a, "addr");
  LiftRequest req;
  req.addr = addr;
  req.name = ctx.session.displayName(addr);
  req.abi = defaultAbi(ctx, a);
  req.resolve = argBool(a, "resolve", true);
  req.devirtualize = argBool(a, "devirtualize", false);
  req.snapshot = a.getBoolean("snapshot");
  req.mba = argBool(a, "mba", false);
  req.returnRax = argStr(a, "returns", "rax") == "rax" && !req.abi.empty();
  req.cancel = ctx.cancel;
  {
    // The names the result contains (deps: kept with a stored lift, so
    // renames update it).
    Session *sp = &ctx.session;
    auto mu = std::make_shared<std::mutex>();
    req.nameOf = [sp, deps, mu](uint64_t t) {
      if (deps) {
        std::lock_guard<std::mutex> g(*mu);
        deps->insert(t);
      }
      return sp->nameAt(t);
    };
  }
  std::string view = argStr(a, "view", "llvm_o2");
  req.wantLLVM = wantText && view == "llvm";
  req.wantLLVMOpt = wantText && (view == "llvm_o2" || view == "" || view == "c");
  req.wantAsm = wantText && view == "asm";
  auto conv = common::parseConvention(req.abi);
  if (req.returnRax && conv && *conv != x86::Convention::None &&
      argBool(a, "callee_arity", true)) {
    // Summaries of the callees (two levels) give calls their real
    // argument counts.
    AnalysisOptions ao;
    ao.convention = *conv;
    ao.roots = {addr};
    ao.depth = 2;
    ao.skipRoots = true;
    ao.snapshot = req.snapshot;
    AnalysisProgress prog;
    std::atomic<bool> done{false};
    std::thread watch([&] {
      while (!done) {
        if (ctx.cancel && ctx.cancel->load())
          prog.cancel = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
      }
    });
    runAnalysis(ctx.session, ao, prog);
    done = true;
    watch.join();
    Session *sp = &ctx.session;
    x86::Convention c = *conv;
    req.callees = [sp, c](uint64_t t) { return sp->summary(c, t); };
  }
  return runLift(*ctx.session.image(), req);
}

//===----------------------------------------------------------------------===//
// The tools
//===----------------------------------------------------------------------===//

std::vector<Tool> makeTools() {
  std::vector<Tool> t;

  t.push_back({"list_functions",
               "List known functions (address, name, size in bytes, "
               "instruction count, and any detected feature tags such as "
               "aes, sha256, rc4, vm, obf, simd, syscall). Optional "
               "case-insensitive substring filter on the name or tags.",
               schema({{"filter", prop("string", "substring of the name or tag")},
                       {"offset", prop("integer", "skip this many")},
                       {"limit", prop("integer", "at most this many (default 50)")}}),
               [](ToolContext &ctx, const json::Object &a) {
                 std::string filter = llvm::StringRef(argStr(a, "filter")).lower();
                 int64_t off = argInt(a, "offset", 0), lim = argInt(a, "limit", 50);
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 int64_t seen = 0, shown = 0;
                 auto fs = ctx.session.functions();
                 x86::Convention conv = ctx.session.defaultConvention();
                 auto sums = ctx.session.summaries(conv);
                 auto matchesFilter = [&](const FunctionInfo &f) {
                   if (filter.empty())
                     return true;
                   if (llvm::StringRef(f.name).lower().find(filter) !=
                       std::string::npos)
                     return true;
                   for (const std::string &tag : f.tags) {
                     if (tag.find(filter) != std::string::npos)
                       return true;
                     if (filter == "crypto" &&
                         (tag == "aes" || tag == "sha256" || tag == "sha512" ||
                          tag == "sha1" || tag == "sha3" || tag == "md5" ||
                          tag == "chacha" || tag == "rc4" || tag == "tea" ||
                          tag == "crc32"))
                       return true;
                   }
                   return false;
                 };
                 for (const FunctionInfo &f : fs) {
                   if (!matchesFilter(f))
                     continue;
                   if (seen++ < off || shown >= lim)
                     continue;
                   ++shown;
                   os << hex(f.addr) << "  " << f.name << "  size=" << f.size
                      << " insns=" << f.instructions;
                   auto it = sums.find(f.addr);
                   if (it != sums.end())
                     os << "  " << it->second.prototype(conv)
                        << (it->second.complete ? "" : " ?");
                   if (!f.tags.empty()) {
                     os << "  [";
                     for (size_t i = 0; i < f.tags.size(); ++i) {
                       if (i)
                         os << ",";
                       os << f.tags[i];
                     }
                     os << "]";
                   }
                   os << "\n";
                 }
                 os << "; " << shown << " shown of " << seen << " matching ("
                    << fs.size() << " functions)\n";
                 return out;
               }});

  t.push_back({"function_signature",
               "C-level signature of a function: how many argument registers "
               "and stack arguments it reads and whether it returns rax, "
               "found by lifting it and its callees. 'incomplete' means "
               "callers cannot rely on it (and why).",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"abi", json::Object{{"type", "string"},
                                            {"enum", json::Array{"win64", "sysv", "aapcs64", "cdecl", "aapcs", "aapcs-vfp"}}}}},
                      {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 std::string abi = defaultAbi(ctx, a);
                 auto conv = common::parseConvention(abi.empty() ? "win64" : abi);
                 if (!conv || *conv == x86::Convention::None)
                   throw ToolError{"needs a calling convention"};
                 if (!ctx.session.summary(*conv, addr)) {
                   AnalysisOptions ao;
                   ao.convention = *conv;
                   ao.roots = {addr};
                   ao.depth = 3;
                   AnalysisProgress prog;
                   runAnalysis(ctx.session, ao, prog);
                 }
                 auto s = ctx.session.summary(*conv, addr);
                 if (!s)
                   throw ToolError{"no summary"};
                 return ctx.session.displayName(addr) + ": " +
                        s->prototype(*conv) +
                        (s->complete ? "" : "  (incomplete: " + s->source + ")") +
                        "\n";
               }});

  t.push_back({"analyze_all",
               "Lift every known function bottom-up over the call graph (in "
               "parallel) and record their signatures (argument counts, "
               "return value). Afterwards list_functions shows prototypes "
               "and lifts use exact call arguments. Can take a while on big "
               "binaries.",
               schema({{"abi", json::Object{{"type", "string"},
                                            {"enum", json::Array{"win64", "sysv", "aapcs64", "cdecl", "aapcs", "aapcs-vfp"}}}}}),
               [](ToolContext &ctx, const json::Object &a) {
                 std::string abi = defaultAbi(ctx, a);
                 auto conv = common::parseConvention(abi.empty() ? "win64" : abi);
                 if (!conv || *conv == x86::Convention::None)
                   throw ToolError{"needs a calling convention"};
                 AnalysisOptions ao;
                 ao.convention = *conv;
                 AnalysisProgress prog;
                 std::atomic<bool> done{false};
                 std::thread watch([&] {
                   while (!done) {
                     if (ctx.cancel && ctx.cancel->load())
                       prog.cancel = true;
                     std::this_thread::sleep_for(std::chrono::milliseconds(50));
                   }
                 });
                 runAnalysis(ctx.session, ao, prog);
                 done = true;
                 watch.join();
                 if (ctx.emit)
                   ctx.emit("summaries", json::Object{});
                 return formatv("analyzed {0} functions in {1:f1}s; {2} "
                                "incomplete, {3} failed\n",
                                prog.done.load(), prog.seconds,
                                prog.incomplete.load(), prog.failed.load())
                     .str();
               }});

  t.push_back({"function_info",
               "Summary of the function containing an address: start, name, "
               "extent, instruction count, direct callees, callers, comments.",
               schema({{"addr", prop("string", kAddrDesc)}}, {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 uint64_t start = ctx.session.functionContaining(addr).value_or(addr);
                 auto img = ctx.session.image();
                 FunctionExtent ext = ctx.session.disassembler().walk(*img, start);
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 os << "function " << ctx.session.displayName(start) << " at "
                    << hex(start) << ", extent " << hex(start) << ".." << hex(ext.end)
                    << ", " << ext.instructions.size() << " instructions"
                    << (ext.truncated ? " (truncated)" : "") << "\n";
                 os << "callees:";
                 for (uint64_t c : ext.calls)
                   os << " " << ctx.session.displayName(c) << "(" << hex(c) << ")";
                 os << "\ncallers:";
                 unsigned n = 0;
                 for (const Xref &x : ctx.session.xrefsTo(start))
                   if (x.kind == XrefKind::Call && n++ < 30)
                     os << " " << hex(x.from) << " in " << ctx.session.displayName(x.function);
                 os << "\n";
                 for (auto &[ca, text] : ctx.session.comments())
                   if (ext.instructions.count(ca))
                     os << "comment " << hex(ca) << ": " << text << "\n";
                 return out;
               }});

  t.push_back({"xrefs_to",
               "Instructions that call, jump to or reference (RIP-relative) "
               "an address.",
               schema({{"addr", prop("string", kAddrDesc)}}, {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 auto xs = ctx.session.xrefsTo(addr);
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 unsigned n = 0;
                 for (const Xref &x : xs) {
                   if (n++ >= 100)
                     break;
                   const char *k = x.kind == XrefKind::Call   ? "call"
                                   : x.kind == XrefKind::Jump ? "jump"
                                                              : "data";
                   os << hex(x.from) << "  " << k << "  in "
                      << ctx.session.displayName(x.function) << "\n";
                 }
                 os << "; " << xs.size() << " references\n";
                 return out;
               }});

  t.push_back({"search_strings",
               "Search printable strings (ASCII and UTF-16) in the image by "
               "case-insensitive regular expression.",
               schema({{"pattern", prop("string", "regular expression")},
                       {"limit", prop("integer", "default 50")}},
                      {"pattern"}),
               [](ToolContext &ctx, const json::Object &a) {
                 llvm::Regex re(argStr(a, "pattern"), llvm::Regex::IgnoreCase);
                 std::string err;
                 if (!re.isValid(err))
                   throw ToolError{"bad pattern: " + err};
                 int64_t lim = argInt(a, "limit", 50);
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 int64_t n = 0, total = 0;
                 for (const StringRefInfo &s : ctx.session.strings()) {
                   if (!re.match(s.text))
                     continue;
                   ++total;
                   if (n++ >= lim)
                     continue;
                   std::string text = s.text.substr(0, 200);
                   os << hex(s.addr) << (s.wide ? "  W " : "    ") << '"'
                      << escapeText(text) << '"' << "\n";
                 }
                 os << "; " << total << " matches\n";
                 return out;
               }});

  t.push_back({"search_bytes",
               "Search the image for a byte pattern in hex; \"??\" matches "
               "any byte, e.g. \"48 8b 05 ?? ?? ?? ??\".",
               schema({{"pattern", prop("string", "hex bytes with ?? wildcards")},
                       {"limit", prop("integer", "default 20")}},
                      {"pattern"}),
               [](ToolContext &ctx, const json::Object &a) {
                 std::vector<int> pat;
                 llvm::SmallVector<llvm::StringRef> toks;
                 llvm::StringRef(argStr(a, "pattern")).split(toks, ' ', -1, false);
                 for (llvm::StringRef tk : toks) {
                   if (tk == "??" || tk == "?")
                     pat.push_back(-1);
                   else
                     for (uint8_t b : parseHexBytes(tk))
                       pat.push_back(b);
                 }
                 if (pat.empty())
                   throw ToolError{"empty pattern"};
                 int64_t lim = argInt(a, "limit", 20);
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 int64_t n = 0;
                 for (const auto &seg : ctx.session.image()->segments())
                   for (size_t i = 0; i + pat.size() <= seg.bytes.size() && n < lim; ++i) {
                     bool ok = true;
                     for (size_t j = 0; j < pat.size() && ok; ++j)
                       ok = pat[j] < 0 || seg.bytes[i + j] == pat[j];
                     if (ok) {
                       ++n;
                       uint64_t at = seg.addr + i;
                       os << hex(at);
                       if (auto f = ctx.session.functionContaining(at))
                         os << "  in " << ctx.session.displayName(*f);
                       os << "\n";
                     }
                   }
                 os << "; " << n << " matches (limit " << lim << ")\n";
                 return out;
               }});

  t.push_back({"list_imports",
               "Imported functions with the address of their pointer slot "
               "(import table, or slots filled by the loader emulation).",
               schema({{"filter", prop("string", "substring of the name")}}),
               [](ToolContext &ctx, const json::Object &a) {
                 std::string filter = llvm::StringRef(argStr(a, "filter")).lower();
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 unsigned n = 0;
                 const PrototypeDB &db = PrototypeDB::forConvention(
                     ctx.session.defaultConvention());
                 for (auto &[slot, name] : ctx.session.image()->importSlots()) {
                   if (!filter.empty() &&
                       llvm::StringRef(name).lower().find(filter) == std::string::npos)
                     continue;
                   if (n++ < 300) {
                     os << hex(slot) << "  " << name;
                     if (auto p = db.function(name))
                       os << "  ; " << p->text();
                     os << "\n";
                   }
                 }
                 os << "; " << n << " imports\n";
                 return out;
               }});

  t.push_back({"lookup_prototype",
               "C prototype of a function from the platform headers (Windows "
               "API and CRT for PE files, glibc for ELF) or from a C++ mangled "
               "name: return type, parameter types, variadic. Also accepts "
               "'dll!name'. With a trailing '*', lists names with that prefix.",
               schema({{"name", prop("string", "function name")}}, {"name"}),
               [](ToolContext &ctx, const json::Object &a) {
                 const PrototypeDB &db = PrototypeDB::forConvention(
                     ctx.session.defaultConvention());
                 std::string name = argStr(a, "name");
                 if (llvm::StringRef(name).ends_with("*")) {
                   std::string out;
                   for (const std::string &n : db.search(llvm::StringRef(name).drop_back(), 80))
                     out += n + "\n";
                   return out.empty() ? std::string("no match\n") : out;
                 }
                 auto p = db.function(name);
                 if (!p)
                   return "no prototype for " + name + "\n";
                 std::string out = p->text() + "\n; from " + p->source + "\n";
                 for (size_t i = 0; i < p->params.size(); ++i) {
                   const CType &t = p->params[i].second;
                   if (const RecordType *r = db.recordForType(t.spelling, true))
                     out += "; parameter " + std::to_string(i + 1) + " (" +
                            t.spelling + ") points to struct " + r->name + " (" +
                            std::to_string(r->size) + " bytes, see lookup_type)\n";
                 }
                 return out;
               }});

  t.push_back({"lookup_type",
               "Layout of a struct/union from the platform headers (field "
               "names, types and byte offsets for this target), the meaning of "
               "a typedef, or the constants of an enum. Pointer typedefs "
               "(LPSTARTUPINFOW) give the struct they point to.",
               schema({{"name", prop("string", "type name")}}, {"name"}),
               [](ToolContext &ctx, const json::Object &a) {
                 const PrototypeDB &db = PrototypeDB::forConvention(
                     ctx.session.defaultConvention());
                 std::string name = argStr(a, "name");
                 std::string out;
                 if (auto t = db.typedefOf(name))
                   out += "typedef " + t->spelling + " " + name + "; // " +
                          std::to_string(t->size) + " bytes\n";
                 if (const RecordType *r = db.recordForType(name, true))
                   out += r->text() + "\n";
                 if (auto *e = db.enumConstants(name)) {
                   out += "enum " + name + " {\n";
                   for (auto &[c, v] : *e)
                     out += "  " + c + " = " + std::to_string(v) + ",\n";
                   out += "};\n";
                 }
                 return out.empty() ? "no type named " + name + "\n" : out;
               }});

  t.push_back({"list_segments", "Mapped segments with permissions.",
               schema({}),
               [](ToolContext &ctx, const json::Object &) {
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 auto img = ctx.session.image();
                 for (const auto &s : img->segments())
                   os << (s.name.empty() ? std::string("?") : s.name) << "  "
                      << hex(s.addr) << ".." << hex(s.addr + s.bytes.size()) << "  r"
                      << (s.writable ? "w" : "-") << (s.executable ? "x" : "-")
                      << "\n";
                 os << "entry " << hex(img->entryPoint()) << ", "
                    << (ctx.session.isPE() ? "PE" : "ELF/other")
                    << (ctx.session.loaderRun() ? ", loader emulation applied" : "")
                    << "\n";
                 return out;
               }});

  t.push_back({"disassemble",
               "Listing of `count` lines from an address: instructions in code "
               "sections (Intel syntax), data elsewhere (strings, pointers, "
               "bytes), with names and comments.",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"count", prop("integer", "default 40, at most 400")},
                       {"before", prop("boolean", "the lines that end at addr "
                                                  "(what comes before it)")}},
                      {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 unsigned count = unsigned(std::clamp<int64_t>(argInt(a, "count", 40), 1, 400));
                 return disasmLines(ctx, addr, count, argBool(a, "before", false));
               }});

  t.push_back({"define_data",
               "Define a data item in a data section (d / a / u): "
               "\"db\", \"dw\", \"dd\", \"dq\", \"string\" (to its "
               "terminator; UTF-16 when it looks like one) or \"undefine\" "
               "(back to the automatic view). Shown in the user's listing.",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"type", prop("string", "db, dw, dd, dq, string or undefine")}},
                      {"addr", "type"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 std::string ty = argStr(a, "type");
                 unsigned code = ty == "db"       ? 1
                                 : ty == "dw"     ? 2
                                 : ty == "dd"     ? 4
                                 : ty == "dq"     ? 8
                                 : ty == "string" ? Session::kStringType
                                 : ty == "undefine"
                                     ? 0
                                     : ~0u;
                 if (code == ~0u)
                   throw ToolError{"type is one of db, dw, dd, dq, string, undefine"};
                 auto img = ctx.session.image();
                 bool data = false;
                 for (const auto &sg : img->segments())
                   if (addr >= sg.addr && addr < sg.addr + sg.bytes.size())
                     data = !sg.executable;
                 if (!data)
                   throw ToolError{hex(addr) + " is not in a data section"};
                 ctx.session.setDataType(addr, code);
                 if (ctx.emit)
                   ctx.emit("annotate", json::Object{{"addr", hex(addr)}});
                 return disasmLines(ctx, addr, 1);
               }});

  t.push_back({"read_bytes", "Hex dump of memory in the image.",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"len", prop("integer", "default 128, at most 1024")}},
                      {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 size_t len = size_t(std::clamp<int64_t>(argInt(a, "len", 128), 1, 1024));
                 auto bytes = ctx.session.image()->bytesAt(addr);
                 if (bytes.empty())
                   throw ToolError{"unmapped address " + hex(addr)};
                 bytes = bytes.take_front(len);
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 for (size_t i = 0; i < bytes.size(); i += 16) {
                   os << hex(addr + i) << "  ";
                   std::string ascii;
                   for (size_t j = i; j < i + 16; ++j) {
                     if (j < bytes.size()) {
                       os << formatv("{0:x-2} ", bytes[j]);
                       ascii += std::isprint(bytes[j]) ? char(bytes[j]) : '.';
                     } else {
                       os << "   ";
                     }
                   }
                   os << " " << ascii << "\n";
                 }
                 return out;
               }});

  t.push_back({"read_qwords",
               "Read 64-bit little-endian values (pointer tables), with the "
               "names of the addresses they point to.",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"count", prop("integer", "default 16, at most 256")}},
                      {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 unsigned count = unsigned(std::clamp<int64_t>(argInt(a, "count", 16), 1, 256));
                 auto img = ctx.session.image();
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 for (unsigned i = 0; i < count; ++i) {
                   auto b = img->bytesAt(addr + 8 * i);
                   if (b.size() < 8)
                     break;
                   uint64_t v = 0;
                   for (int j = 0; j < 8; ++j)
                     v |= uint64_t(b[j]) << (8 * j);
                   os << hex(addr + 8 * i) << "  " << hex(v);
                   std::string n = ctx.session.nameAt(v);
                   if (!n.empty())
                     os << "  " << n;
                   else if (img->isExecutable(v))
                     os << "  (code)";
                   os << "\n";
                 }
                 return out;
               }});

  t.push_back({"lift",
               "Lift a function with Kraftwerk and return it in one view: "
               "llvm_o2 (LLVM IR after -O2, default and usually the most "
               "readable), llvm (unoptimized LLVM IR), mach (Kraftwerk's MLIR "
               "dialect), asm (the lifted code recompiled to x86-64). "
               "Resolution of indirect jumps is on by default; abi defaults "
               "to the binary's convention (\"none\" disables it; aapcs64 for AArch64).",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"view", json::Object{{"type", "string"},
                                             {"enum", json::Array{"llvm_o2", "llvm", "mach", "asm", "c"}},
                                             {"description", "c: pseudo C of the C view (needs an abi)"}}},
                       {"abi", json::Object{{"type", "string"},
                                            {"enum", json::Array{"win64", "sysv", "aapcs64", "cdecl", "aapcs", "aapcs-vfp", "none"}}}},
                       {"resolve", prop("boolean", "resolve jump tables and computed jumps (default true)")},
                       {"mba", prop("boolean", "simplify mixed boolean-arithmetic expressions")},
                       {"devirtualize", prop("boolean", "evaluate the function through an interpreter it runs over constant bytecode (VM devirtualization; the trace shows as vm.insn in the mach view)")},
                       {"snapshot", prop("boolean", "treat the binary as a memory snapshot: fold loads from writable data sections (.data) when unwritten by the function")},
                       {"callee_arity", prop("boolean", "lift callees (2 levels) to give calls their real argument count (default true)")},
                       {"returns", json::Object{{"type", "string"},
                                                {"enum", json::Array{"rax", "state"}},
                                                {"description", "rax (default): C-like function of the argument registers returning rax, or void if rax is never set; state: the full machine state in and out"}}}},
                      {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 std::string text = liftToolText(ctx, a);
                 if (argStr(a, "view", "llvm_o2") == "c")
                   text = applyVarNames(text, ctx.session.varNames(argAddr(ctx, a, "addr")));
                 return text;
               }});

  t.push_back({"lift_diagnostics",
               "Lift a function and list what is left: unresolved indirect "
               "jumps with the shape of their target, stubs (code not "
               "lifted), jumps to imports, errors, resolution statistics.",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"abi", json::Object{{"type", "string"},
                                            {"enum", json::Array{"win64", "sysv", "aapcs64", "cdecl", "aapcs", "aapcs-vfp", "none"}}}},
                       {"resolve", prop("boolean", "default true")}},
                      {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 LiftResult r = liftFor(ctx, a, false);
                 if (!r.ok)
                   throw ToolError{"lift failed: " + r.error};
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 for (auto &d : r.diagnostics)
                   os << (d.addr ? hex(d.addr) : std::string("-")) << "  " << d.kind
                      << "  " << d.message << "\n";
                 os << liftSummary(r);
                 return out;
               }});

  t.push_back({"simplify_mba",
               "Simplify a mixed boolean-arithmetic expression with SiMBA, "
               "e.g. \"(x ^ y) + 2*(x & y)\" -> \"x + y\". Variables are "
               "identifiers; operators + - * & | ^ ~; constants decimal or 0x.",
               schema({{"expr", prop("string", "the expression")},
                       {"bits", prop("integer", "bit width, default 64")}},
                      {"expr"}),
               [](ToolContext &, const json::Object &a) {
                 return simplifyMBAText(argStr(a, "expr"),
                                        unsigned(argInt(a, "bits", 64)));
               }});

  t.push_back({"compile_llvm",
               "Optimize LLVM IR text and compile it to x86-64 assembly (to "
               "check a cleaned-up version of lifted code).",
               schema({{"ir", prop("string", "a complete LLVM IR module")},
                       {"opt", prop("integer", "optimization level 0-3, default 2")},
                       {"show_ir", prop("boolean", "also return the optimized IR")}},
                      {"ir"}),
               [](ToolContext &, const json::Object &a) {
                 std::string err, optIR;
                 bool showIR = argBool(a, "show_ir", false);
                 std::string asmText = compileLLVM(
                     argStr(a, "ir"), unsigned(std::clamp<int64_t>(argInt(a, "opt", 2), 0, 3)),
                     err, showIR ? &optIR : nullptr);
                 if (!err.empty())
                   throw ToolError{err};
                 return showIR ? optIR + "\n; assembly:\n" + asmText : asmText;
               }});

  t.push_back({"emulate",
               "Run a function in the emulator (Unicorn; PE images get a "
               "minimal Windows environment with API calls logged). "
               "Arguments go to the calling convention's registers. A "
               "scratch buffer at 0x600000000000 (1 MB, zeroed) can be used "
               "for pointer arguments; fill it with `memory`. Returns final "
               "registers (rax = return value), API calls, memory writes "
               "and, with trace, the executed basic blocks.",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"args", json::Object{{"type", "array"},
                                             {"items", json::Object{{"type", "string"}}},
                                             {"description", "integer arguments, decimal or 0x"}}},
                       {"regs", json::Object{{"type", "object"},
                                             {"description", "register overrides, e.g. {\"rbx\": \"0x10\"}"}}},
                       {"memory", json::Object{{"type", "array"},
                                               {"description", "[{\"addr\": \"0x...\", \"hex\": \"41 42 00\"}]"},
                                               {"items", json::Object{{"type", "object"}}}}},
                       {"stop_at", prop("string", "stop when reaching this address")},
                       {"max_insns", prop("integer", "instruction limit, default 2000000")},
                       {"trace", prop("boolean", "return the executed basic blocks")}},
                      {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 EmulateRequest req;
                 req.addr = argAddr(ctx, a, "addr");
                 if (const json::Array *args = a.getArray("args"))
                   for (const json::Value &v : *args)
                     req.args.push_back(argU64(v));
                 if (const json::Object *regs = a.getObject("regs"))
                   for (auto &[k, v] : *regs)
                     req.regs[llvm::StringRef(k).lower()] = argU64(v);
                 if (const json::Array *mem = a.getArray("memory"))
                   for (const json::Value &v : *mem)
                     if (const json::Object *o = v.getAsObject())
                       req.memory.push_back(
                           {argAddr(ctx, *o, "addr"), parseHexBytes(argStr(*o, "hex"))});
                 if (a.get("stop_at"))
                   req.stopAt = argAddr(ctx, a, "stop_at");
                 req.maxInstructions = uint64_t(argInt(a, "max_insns", 2000000));
                 req.trace = argBool(a, "trace", false);
                 req.windows = ctx.session.isPE();
                 auto loader = ctx.session.loaderRun();
                 req.loader = loader ? &*loader : nullptr;
                 req.cancel = ctx.cancel;
                 auto img = ctx.session.image();
                 auto r = emulateFunction(*img, req);
                 if (!r)
                   throw ToolError{llvm::toString(r.takeError())};
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 os << "stop: " << r->stopReason << " at " << hex(r->stoppedAt)
                    << (r->returned ? " (returned)" : "") << "\n";
                 for (auto &[n, v] : r->regs)
                   os << n << "=" << hex(v) << " ";
                 os << "\n";
                 if (!r->apiLog.empty()) {
                   os << "api calls (" << r->apiLog.size() << "):\n";
                   for (size_t i = 0; i < r->apiLog.size() && i < 100; ++i)
                     os << "  " << r->apiLog[i] << "\n";
                 }
                 os << "memory writes outside the stack (" << r->writes.size()
                    << " ranges, " << r->stackWrites << " stack writes):\n";
                 for (auto &w : r->writes) {
                   os << "  " << hex(w.addr) << " +" << w.size << ": ";
                   for (uint8_t b : w.bytes)
                     os << formatv("{0:x-2}", b);
                   os << (w.size > w.bytes.size() ? "..." : "") << "\n";
                 }
                 if (req.trace) {
                   os << "blocks (" << r->blocks.size()
                      << (r->traceTruncated ? ", truncated" : "") << "): ";
                   for (auto &[b, n] : r->blocks)
                     os << hex(b) << (n > 1 ? "x" + std::to_string(n) : "") << " ";
                   os << "\n";
                 }
                 return out;
               }});

  t.push_back({"run_loader",
               "PE only: run the image's loader stub from the entry point in "
               "the emulator until it hands over (or until stop_at), then "
               "use that state (decrypted memory, resolved import slots) for "
               "everything else. Returns the API log and resolved slots.",
               schema({{"args", prop("string", "command-line arguments")},
                       {"stop_at", prop("string", "stop at this address")},
                       {"max_insns", prop("integer", "instruction limit")},
                       {"anyway", prop("boolean", "apply state even if the loader did not hand over")}}),
               [](ToolContext &ctx, const json::Object &a) {
                 if (!ctx.session.isPE())
                   throw ToolError{"loader emulation needs a PE image"};
                 EmulateOptions eo;
                 if (a.get("stop_at"))
                   eo.stopAt = argAddr(ctx, a, "stop_at");
                 if (a.get("max_insns"))
                   eo.maxInstructions = uint64_t(argInt(a, "max_insns", eo.maxInstructions));
                 bool anyway = argBool(a, "anyway", eo.stopAt != 0);
                 std::string args = argStr(a, "args");
                 if (!args.empty())
                   eo.commandLine += " " + args;
                 auto run = ctx.session.runLoader(eo, anyway);
                 if (!run)
                   throw ToolError{llvm::toString(run.takeError())};
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 os << "stop: " << run->stopReason << " at " << hex(run->stoppedAt)
                    << ((run->handedOver || anyway) ? " (state applied)" : " (state not applied)")
                    << "\n";
                 for (size_t i = 0; i < run->apiLog.size() && i < 200; ++i)
                   os << "  api: " << run->apiLog[i] << "\n";
                 for (auto &[slot, name] : run->resolvedSlots)
                   os << "  slot " << hex(slot) << ": " << name << "\n";
                 if (ctx.emit)
                   ctx.emit("reload", json::Object{});
                 return out;
               }});

  // CVE matching (lib/Service/CVE.cpp). Network: only the advisory from
  // api.osv.dev and the fix commit's patch from GitHub / GitLab /
  // git.kernel.org; local files instead with advisory_file / patch_file.
  auto cveInputs = [](const json::Object &a, CveAdvisory &adv,
                      std::vector<PatchHunk> &hunks, std::string &notes) {
    if (llvm::Error e = loadCveInputs(argStr(a, "id"), argStr(a, "advisory_file"),
                                      argStr(a, "patch_file"), argBool(a, "fetch_patch", true),
                                      adv, hunks, notes))
      throw ToolError{llvm::toString(std::move(e))};
  };
  auto cveSchema = [] {
    return schema({{"id", prop("string", "CVE-YYYY-NNNN (or GHSA-/OSV- id)")},
                   {"advisory_file", prop("string", "a local OSV JSON instead of fetching")},
                   {"patch_file", prop("string", "a local unified diff of the fix instead of fetching")},
                   {"fetch_patch", prop("boolean", "fetch the fix commit's patch (default true)")},
                   {"package", prop("string", "the binary's package name, if not installed here")},
                   {"package_version", prop("string", "its distribution version (e.g. 1.1.1n-0+deb11u5)")},
                   {"ecosystem", prop("string", "its distribution as OSV names it (e.g. Debian:11)")},
                   {"source_dir", prop("string", "a local checkout of the project at the fix (struct layouts without debug info)")}});
  };

  t.push_back({"source_field",
               "Where a struct field lives for this binary, computed from C "
               "source (no compiler): the struct's definition from a file and the "
               "headers it includes, laid out with the binary's data model "
               "(LP64 / LLP64 / ILP32). One line per candidate layout (#if blocks).",
               schema({{"source_dir", prop("string", "a local checkout of the project")},
                       {"file", prop("string", "the file to start from, relative to source_dir")},
                       {"param_type", prop("string", "the pointer type, e.g. 'struct buf *' or 'buf_t *'")},
                       {"path", prop("string", "the access, e.g. 'b->hdr.len' or 'ctx->out->len'")}},
                      {"source_dir", "file", "param_type", "path"}),
               [](ToolContext &ctx, const json::Object &a) {
                 std::string path = argStr(a, "path");
                 // name, then ->member / .member steps
                 std::vector<PathStep> steps;
                 llvm::StringRef rest = path;
                 rest = rest.drop_while([](char c) { return isalnum(c) || c == '_'; });
                 while (!rest.empty()) {
                   PathStep st;
                   if (rest.consume_front("->"))
                     st.arrow = true;
                   else if (rest.consume_front("."))
                     st.arrow = false;
                   else
                     throw ToolError{"cannot read the path '" + path + "'"};
                   size_t n = 0;
                   while (n < rest.size() && (isalnum(rest[n]) || rest[n] == '_'))
                     ++n;
                   st.name = rest.take_front(n).str();
                   rest = rest.drop_front(n);
                   steps.push_back(st);
                 }
                 if (steps.empty() || !steps.front().arrow)
                   throw ToolError{"the path must start with 'param->'"};
                 std::string why;
                 auto ls = sourceFieldLayouts(sourceProviderFor("", argStr(a, "source_dir")),
                                              argStr(a, "file"), argStr(a, "param_type"), steps,
                                              dataModelFor(*ctx.session.image()), why);
                 if (ls.empty())
                   throw ToolError{"no layout: " + why};
                 std::string out;
                 for (const FieldLayout &f : ls) {
                   std::string chain;
                   for (size_t k = 0; k < f.offsets.size(); ++k)
                     chain += (k ? " -> +" : "+") + ("0x" + llvm::utohexstr(f.offsets[k], true));
                   std::string what = f.bits ? f.type + ":" + std::to_string(f.bits) + " bitfield at bit " +
                                                   std::to_string(f.bitOffset)
                                     : f.bytes ? f.type + ", " + std::to_string(f.bytes) + " bytes"
                                               : f.type + ", " + std::to_string(f.totalBytes) + " bytes in all";
                   if (f.bytes && f.totalBytes > f.bytes)
                     what += " (" + std::to_string(f.totalBytes) + " bytes in all)";
                   out += path + " at " + chain + ": " + what + ", " + (f.isSigned ? "signed" : "unsigned") +
                          " (" + f.source + ")\n";
                 }
                 return out;
               }});

  t.push_back({"cve_lookup",
               "Fetch a CVE's advisory (OSV) and its fix commit: affected "
               "package and versions, the functions the fix changes, and the "
               "constants, strings and calls only the fixed or only the "
               "vulnerable code has.",
               cveSchema(),
               [cveInputs](ToolContext &, const json::Object &a) {
                 CveAdvisory adv;
                 std::vector<PatchHunk> hunks;
                 std::string notes;
                 cveInputs(a, adv, hunks, notes);
                 std::string out;
                 llvm::raw_string_ostream os(out);
                 os << adv.id << ": " << adv.summary << "\n";
                 for (const auto &aff : adv.affected)
                   os << "affected: " << aff.package << " (" << aff.ecosystem << ")"
                      << (aff.fixed.empty() ? "" : ", fixed in " + llvm::join(aff.fixed, ", ")) << "\n";
                 for (const auto &u : adv.fixUrls)
                   os << "fix: " << u << "\n";
                 for (const PatchHunk &h : hunks) {
                   Fingerprints f = fingerprints(h);
                   os << "\n" << h.file << ": " << h.function << "\n";
                   for (const auto &l : h.removed)
                     os << "  - " << l << "\n";
                   for (const auto &l : h.added)
                     os << "  + " << l << "\n";
                   for (const FixGuard &g : fixGuards(h)) {
                     os << "  guard: " << g.text << " -> exit";
                     for (const GuardExpr *e : {&g.lhs, &g.rhs})
                       for (const auto &[o, k] : e->terms)
                         if (o.kind == GuardOperand::Param || o.kind == GuardOperand::Field)
                           os << "; " << o.text << " (parameter " << o.param + 1 << ", " << o.paramType << ")";
                     os << "\n";
                   }
                   if (f.empty() && fixGuards(h).empty())
                     os << "  (no constant, string, call or guard only one side has)\n";
                 }
                 return out + notes;
               }});

  t.push_back({"cve_match",
               "Check whether the open binary contains the fix for a CVE: "
               "finds the library's version strings and the functions the fix "
               "changes (by symbol or by the strings they use), lifts them and "
               "looks for the fix's fingerprints. Verdict patched / vulnerable / "
               "unclear / unknown, with the evidence.",
               cveSchema(),
               [cveInputs](ToolContext &ctx, const json::Object &a) {
                 CveAdvisory adv;
                 std::vector<PatchHunk> hunks;
                 std::string notes;
                 cveInputs(a, adv, hunks, notes);
                 CvePackageHint hint{argStr(a, "package"), argStr(a, "package_version"),
                                     argStr(a, "ecosystem"), argStr(a, "source_dir")};
                 return matchCve(ctx.session, adv, hunks, ctx.cancel, nullptr, hint) + notes;
               }});

  t.push_back({"rename",
               "Give an address (usually a function) a name; it shows up in "
               "the user's views and in later tool output.",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"name", prop("string", "new name (empty removes it)")}},
                      {"addr", "name"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 std::string name = argStr(a, "name");
                 for (char c : name)
                   if (!(std::isalnum((unsigned char)c) || c == '_' || c == '.' ||
                         c == ':' || c == '@' || c == '$'))
                     throw ToolError{"names may contain letters, digits and _ . : @ $"};
                 ctx.session.setName(addr, name);
                 if (ctx.emit)
                   ctx.emit("annotate", json::Object{{"addr", hex(addr)}, {"name", name}});
                 return "renamed " + hex(addr) + " to " + name + "\n";
               }});

  t.push_back({"rename_variables",
               "Name a function's parameters and local variables in its pseudo C (lift view c), "
               "e.g. {\"rdi\": \"buf\", \"rsi\": \"len\", \"t3\": \"remaining\", \"local_18\": \"tmp\"}. "
               "Keys are the names in the current pseudo C (the printer's names or names given "
               "before); an empty value restores the printer's name. Saved in the project; the "
               "user's pseudo C view and later lift output show them.",
               schema({{"addr", prop("string", "the function (the address its pseudo C was lifted at)")},
                       {"names", json::Object{{"type", "object"},
                                              {"description", "current name -> new name"},
                                              {"additionalProperties", json::Object{{"type", "string"}}}}},
                       {"abi", prop("string", "calling convention of the lift (default: the binary's)")},
                       {"pseudo", prop("string", "the pseudo C as shown (Studio); default: lifted here")}},
                      {"addr", "names"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 const json::Object *req = a.getObject("names");
                 if (!req || req->empty())
                   throw ToolError{"names: give at least one current name -> new name"};
                 // The variables of the pseudo C as the printer names them.
                 // (the lift's options as the caller lifted it)
                 json::Object la{{"addr", hex(addr)}, {"view", "c"}};
                 for (const char *k : {"abi", "resolve", "mba", "devirtualize", "snapshot", "callee_arity", "returns"})
                   if (const json::Value *v = a.get(k))
                     la[k] = *v;
                 std::map<std::string, std::string> cur = ctx.session.varNames(addr);
                 std::string raw;
                 if (auto shown = a.getString("pseudo")) {
                   // The pseudo C the user sees (Studio's lift options):
                   // back to the printer's names.
                   std::map<std::string, std::string> inverse;
                   for (const auto &[k, v] : cur)
                     inverse[v] = k;
                   raw = applyVarNames(*shown, inverse);
                 } else {
                   raw = liftToolText(ctx, la);
                 }
                 std::vector<std::string> vars = pseudoVariables(raw);
                 if (vars.empty())
                   throw ToolError{"no pseudo C variables at " + hex(addr) + " (is it a function? an abi is needed)"};
                 std::vector<std::pair<std::string, std::string>> request;
                 std::string out, errors;
                 for (const auto &[k, v] : *req) {
                   if (auto nv = v.getAsString())
                     request.push_back({k.str(), nv->str()});
                   else
                     errors += k.str() + ": the new name must be a string\n";
                 }
                 std::map<std::string, std::string> next = planVarRenames(raw, cur, request, out, errors);
                 for (const auto &[pk, pn] : cur)
                   if (!next.count(pk))
                     ctx.session.setVarName(addr, pk, "");
                 for (const auto &[pk, pn] : next)
                   if (!cur.count(pk) || cur[pk] != pn)
                     ctx.session.setVarName(addr, pk, pn);
                 if (ctx.emit && out.size())
                   ctx.emit("annotate", json::Object{{"addr", hex(addr)}, {"vars", true}});
                 if (!errors.empty() && out.empty())
                   throw ToolError{errors};
                 return "renamed in " + ctx.session.displayName(addr) + ":\n" + out +
                        (errors.empty() ? "" : "not renamed:\n" + errors);
               }});

  t.push_back({"comment", "Attach a comment to an instruction address.",
               schema({{"addr", prop("string", kAddrDesc)},
                       {"text", prop("string", "comment (empty removes it)")}},
                      {"addr", "text"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 std::string text = argStr(a, "text");
                 ctx.session.setComment(addr, text);
                 if (ctx.emit)
                   ctx.emit("annotate", json::Object{{"addr", hex(addr)}, {"comment", text}});
                 return "commented " + hex(addr) + "\n";
               }});

  t.push_back({"navigate",
               "Move the user's disassembly view to an address (to show them "
               "what you are talking about).",
               schema({{"addr", prop("string", kAddrDesc)}}, {"addr"}),
               [](ToolContext &ctx, const json::Object &a) {
                 uint64_t addr = argAddr(ctx, a, "addr");
                 if (ctx.emit)
                   ctx.emit("navigate", json::Object{{"addr", hex(addr)}});
                 return "navigated to " + hex(addr) + "\n";
               }});

  t.push_back({"read_result",
               "Read more of a long tool result that was cut off (results "
               "are numbered result#N).",
               schema({{"id", prop("integer", "N of result#N")},
                       {"offset", prop("integer", "character offset")},
                       {"length", prop("integer", "characters, default 6000")}},
                      {"id"}),
               [](ToolContext &ctx, const json::Object &a) {
                 unsigned id = unsigned(argInt(a, "id", 0));
                 auto it = ctx.store.results.find(id);
                 if (it == ctx.store.results.end())
                   throw ToolError{"no result#" + std::to_string(id)};
                 size_t off = size_t(std::max<int64_t>(argInt(a, "offset", 0), 0));
                 size_t len = size_t(std::clamp<int64_t>(argInt(a, "length", 6000), 100, 20000));
                 const std::string &s = it->second;
                 if (off >= s.size())
                   return std::string("; end of result (") + std::to_string(s.size()) + " characters)\n";
                 std::string part = s.substr(off, len);
                 part += formatv("\n; characters {0}..{1} of {2}\n", off,
                                 off + part.size(), s.size())
                             .str();
                 return part;
               }});
  return t;
}

} // namespace

const std::vector<Tool> &service::tools() {
  static std::vector<Tool> t = makeTools();
  return t;
}

std::string service::runTool(ToolContext &ctx, llvm::StringRef name,
                             llvm::StringRef argumentsJson) {
  const Tool *tool = nullptr;
  for (const Tool &t : tools())
    if (t.name == name)
      tool = &t;
  if (!tool)
    return "error: unknown tool '" + name.str() + "'";
  json::Object args;
  llvm::StringRef trimmed = argumentsJson.trim();
  if (!trimmed.empty()) {
    auto v = json::parse(trimmed);
    if (!v)
      return "error: arguments are not valid JSON: " +
             llvm::toString(v.takeError());
    if (json::Object *o = v->getAsObject())
      args = std::move(*o);
    else
      return "error: arguments must be a JSON object";
  }
  try {
    return tool->run(ctx, args);
  } catch (const ToolError &e) {
    return "error: " + e.message;
  }
}

json::Array service::toolSchemas() {
  json::Array out;
  for (const Tool &t : tools())
    out.push_back(json::Object{
        {"type", "function"},
        {"function", json::Object{{"name", t.name},
                                  {"description", t.description},
                                  {"parameters", t.parameters}}}});
  return out;
}

std::string service::agentSystemPrompt(Session &session) {
  auto img = session.image();
  std::string s = R"(You are a reverse-engineering assistant inside Kraftwerk Studio, a tool built on Kraftwerk, an MLIR-based lifter for x86-64 code (including obfuscated code: mixed boolean-arithmetic, virtualization, opaque predicates, computed jumps).

You work on one loaded binary through tools. Prefer facts from tools over guesses; say when something is a hypothesis, and test hypotheses with the emulator. Cite addresses as 0x... (they become links in the user's view). Keep answers short and concrete.

How to work:
- Start from the user's current function (given in the context) unless asked otherwise.
- `disassemble` for a quick look, `lift` (view llvm_o2) to understand what code computes: the lifter turns obfuscated instruction sequences into simplified IR. Use `mba: true` when the IR shows long chains mixing arithmetic and bitwise operations.
- `lift_diagnostics` shows where lifting is incomplete (unresolved indirect jumps, stubs).
- `emulate` runs a function on concrete inputs; use it to confirm what a function returns or which path it takes (trace).
- `rename` and `comment` record what you found; do it for functions you have understood. `rename_variables` names a function's parameters and locals in its pseudo C (lift view c): once you know what a parameter or variable holds, give it a meaningful name (buf, len, key, count), several at once.
- Tool results longer than a few thousand characters are cut; use `read_result` for more.

Reading lifted code: by default `lift` gives a C-like function: parameters are the calling convention's argument registers (named rcx, rdx, r8, r9 or rdi, rsi, ...; extra inputs such as rsp or gs_base appear when the code reads them) and it returns rax as i64, or void if no path sets rax. With returns=state, a lifted function takes and returns the whole machine state. In LLVM IR it is `ptr` arguments/fields or a struct of registers (rax, rbx, ..., flags, xmm). Memory accesses go through the state's memory pointer; with an ABI applied, stack slots are promoted to SSA values and only the convention's argument and return registers stay live. `mach.jump_indirect` (in mach) or a call/branch to an address value marks control flow that was not resolved. In the mach dialect, values named after registers come from `mach.get`/`mach.set`-style ops on the state; `mach.load`/`mach.store` are memory accesses; `cf.switch` over addresses are resolved jump tables.
)";
  s += formatv("\nThe binary: {0} ({1}), entry {2:x}, {3} known functions{4}.\n",
               session.path(), session.isPE() ? "PE, win64" : session.isAArch64() ? "ELF, aapcs64" : "ELF, sysv",
               img->entryPoint(), img->functions().size(),
               session.loaderRun() ? ", loader emulation applied" : "")
           .str();
  return s;
}

//===----------------------------------------------------------------------===//
// MBA text
//===----------------------------------------------------------------------===//

#ifdef KRAFTWERK_HAVE_SIMBA
namespace {
struct MBAParser {
  llvm::StringRef s;
  size_t i = 0;
  simba::ExprBuilder &b;
  std::map<std::string, unsigned> &vars;
  std::vector<std::string> &names;

  void ws() {
    while (i < s.size() && std::isspace((unsigned char)s[i]))
      ++i;
  }
  bool eat(char c) {
    ws();
    if (i < s.size() && s[i] == c) {
      ++i;
      return true;
    }
    return false;
  }
  simba::Expr orExpr() {
    simba::Expr l = xorExpr();
    while (eat('|'))
      l = b.bitOr(l, xorExpr());
    return l;
  }
  simba::Expr xorExpr() {
    simba::Expr l = andExpr();
    while (eat('^'))
      l = b.bitXor(l, andExpr());
    return l;
  }
  simba::Expr andExpr() {
    simba::Expr l = addExpr();
    while (eat('&'))
      l = b.bitAnd(l, addExpr());
    return l;
  }
  simba::Expr addExpr() {
    simba::Expr l = mulExpr();
    for (;;) {
      if (eat('+'))
        l = b.add(l, mulExpr());
      else if (eat('-'))
        l = b.sub(l, mulExpr());
      else
        return l;
    }
  }
  simba::Expr mulExpr() {
    simba::Expr l = unary();
    while (eat('*'))
      l = b.mul(l, unary());
    return l;
  }
  simba::Expr unary() {
    if (eat('-'))
      return b.neg(unary());
    if (eat('~'))
      return b.bitNot(unary());
    return primary();
  }
  simba::Expr primary() {
    ws();
    if (eat('(')) {
      simba::Expr e = orExpr();
      if (!eat(')'))
        throw ToolError{"expected ')'"};
      return e;
    }
    if (i < s.size() && std::isdigit((unsigned char)s[i])) {
      size_t j = i;
      while (j < s.size() && std::isalnum((unsigned char)s[j]))
        ++j;
      llvm::StringRef tok = s.slice(i, j);
      i = j;
      llvm::APInt v;
      llvm::StringRef digits = tok;
      unsigned radix = 10;
      if (digits.consume_front("0x") || digits.consume_front("0X"))
        radix = 16;
      if (digits.getAsInteger(radix, v))
        throw ToolError{"bad constant " + tok.str()};
      return b.constant(v.zextOrTrunc(b.bitWidth()));
    }
    if (i < s.size() && (std::isalpha((unsigned char)s[i]) || s[i] == '_')) {
      size_t j = i;
      while (j < s.size() && (std::isalnum((unsigned char)s[j]) || s[j] == '_'))
        ++j;
      std::string name = s.slice(i, j).str();
      i = j;
      auto it = vars.find(name);
      if (it == vars.end()) {
        it = vars.emplace(name, names.size()).first;
        names.push_back(name);
      }
      return b.variable(it->second);
    }
    throw ToolError{"unexpected input at offset " + std::to_string(i)};
  }
};

std::string printExpr(const simba::Expr &e, const std::vector<std::string> &names) {
  std::string s = e.str();
  // SiMBA prints variables by its own naming; map common forms back.
  return s;
}
} // namespace
#endif

std::string service::simplifyMBAText(const std::string &expr, unsigned bits) {
#ifdef KRAFTWERK_HAVE_SIMBA
  if (bits == 0 || bits > 64)
    throw ToolError{"bits must be 1..64"};
  simba::ExprBuilder b(bits);
  std::map<std::string, unsigned> vars;
  std::vector<std::string> names;
  MBAParser p{expr, 0, b, vars, names};
  simba::Expr e = p.orExpr();
  p.ws();
  if (p.i != expr.size())
    throw ToolError{"unexpected input at offset " + std::to_string(p.i)};
  simba::Options o;
  o.prove = true;
  simba::Result r = simba::simplify(e, o);
  std::string out;
  llvm::raw_string_ostream os(out);
  os << "variables:";
  for (unsigned i = 0; i < names.size(); ++i)
    os << " x" << i << "=" << names[i];
  os << "\ninput:  " << e.str() << "\n";
  switch (r.status) {
  case simba::Status::Simplified:
    os << "result: " << printExpr(r.expr, names) << "\n";
    os << "guarantee: "
       << (r.guarantee == simba::Guarantee::Proven         ? "proven (Z3)"
           : r.guarantee == simba::Guarantee::Construction ? "exact (linear MBA)"
           : r.guarantee == simba::Guarantee::Sampled      ? "sampled only"
                                                           : "none")
       << "\n";
    break;
  case simba::Status::NotSimplified:
    os << "not simplified\n";
    break;
  case simba::Status::Skipped:
    os << "skipped (too many variables or too small)\n";
    break;
  case simba::Status::Invalid:
    os << "a result failed verification and was dropped\n";
    break;
  case simba::Status::Unsupported:
    os << "unsupported input\n";
    break;
  }
  return out;
#else
  (void)expr;
  (void)bits;
  throw ToolError{"this build has no SiMBA (configure with -DKRAFTWERK_SIMBA_DIR)"};
#endif
}
