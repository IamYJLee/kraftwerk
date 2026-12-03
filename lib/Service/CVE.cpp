//===- CVE.cpp - Match a CVE's fix against a binary -----------------------===//
//
// 1. The advisory (OSV): affected packages, the versions or commits that
//    introduce and fix it, references; a FIX reference to a GitHub or
//    GitLab commit gives the fix as a unified diff.
// 2. The diff: per hunk, the function it changes (hunk header) and the
//    fingerprints only one side has: integer constants (|v| >= 3), string
//    literals and called functions that only the added lines (the fix) or
//    only the removed lines (the vulnerable code) contain.
// 3. The binary: the package's name and version strings (a version below
//    the fixed one is evidence, not proof: distributions backport fixes);
//    the changed functions by symbol, else by the strings the hunk's code
//    references (xrefs to them); each candidate is lifted (resolved,
//    optimized LLVM IR) and searched for the fingerprints. A comparison
//    constant may be off by one after compilation (x > 64 becomes
//    x >= 65), so constants match with +-1, marked as such.
// 4. The verdict per hunk and overall: "patched" (fix fingerprints, no
//    vulnerable ones), "vulnerable" (the reverse), "unclear" (both),
//    "likely vulnerable" (the function is found, the fix leaves
//    fingerprints, none are there), "unknown" (nothing to go on). The
//    evidence is always listed; the agent can lift the functions and read
//    the diff to go further.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Service/CVE.h"

#include "kraftwerk/Service/LiftPipeline.h"
#include "kraftwerk/Service/SourceLayout.h"
#include "kraftwerk/Dialect/Mach/MachOps.h"
#include "kraftwerk/MBA/MBA.h"
#include "kraftwerk/Target/Common/ArchState.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "kraftwerk/Service/Session.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/Regex.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cctype>
#include <deque>
#include <map>
#include <optional>
#include <tuple>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::service;

//===----------------------------------------------------------------------===//
// Advisory
//===----------------------------------------------------------------------===//

Expected<CveAdvisory> service::parseOsv(StringRef text) {
  auto v = json::parse(text);
  if (!v)
    return v.takeError();
  const json::Object *o = v->getAsObject();
  if (!o)
    return createStringError("advisory: expected a JSON object");
  CveAdvisory a;
  a.id = o->getString("id").value_or("").str();
  a.summary = o->getString("summary").value_or("").str();
  a.details = o->getString("details").value_or("").str();
  if (a.id.empty())
    return createStringError("advisory: no id (" +
                             o->getString("message").value_or("not an OSV record").str() + ")");
  if (const json::Array *al = o->getArray("aliases"))
    for (const json::Value &x : *al)
      if (auto s = x.getAsString())
        a.aliases.push_back(s->str());
  if (const json::Array *af = o->getArray("affected"))
    for (const json::Value &x : *af) {
      const json::Object *e = x.getAsObject();
      if (!e)
        continue;
      CveAdvisory::Affected aff;
      if (const json::Object *p = e->getObject("package")) {
        aff.package = p->getString("name").value_or("").str();
        aff.ecosystem = p->getString("ecosystem").value_or("").str();
      }
      if (const json::Array *rs = e->getArray("ranges"))
        for (const json::Value &r : *rs)
          if (const json::Object *ro = r.getAsObject())
            if (const json::Array *ev = ro->getArray("events"))
              for (const json::Value &event : *ev)
                if (const json::Object *eo = event.getAsObject()) {
                  if (auto s = eo->getString("introduced"); s && *s != "0")
                    aff.introduced.push_back(s->str());
                  if (auto s = eo->getString("fixed"))
                    aff.fixed.push_back(s->str());
                }
      if (const json::Array *vs = e->getArray("versions"))
        for (const json::Value &v : *vs)
          if (auto s = v.getAsString())
            aff.versions.push_back(s->str());
      a.affected.push_back(std::move(aff));
    }
  if (const json::Array *rs = o->getArray("references"))
    for (const json::Value &x : *rs)
      if (const json::Object *r = x.getAsObject()) {
        std::string url = r->getString("url").value_or("").str();
        if (url.empty())
          continue;
        if (r->getString("type").value_or("") == "FIX")
          a.fixUrls.push_back(url);
        else
          a.otherUrls.push_back(url);
      }
  return a;
}

Expected<std::string> service::fetchUrl(StringRef url, size_t maxBytes) {
  // KRAFTWERK_OFFLINE=1: no network at all (tests, air-gapped machines).
  if (getenv("KRAFTWERK_OFFLINE"))
    return createStringError("offline (KRAFTWERK_OFFLINE): not fetching " + url.str());
  // Only public sources the CVE workflow needs, over https.
  StringRef rest = url;
  if (!rest.consume_front("https://"))
    return createStringError("only https URLs are fetched: " + url.str());
  StringRef host = rest.take_until([](char c) { return c == '/' || c == ':' || c == '?'; });
  static const char *kAllowed[] = {"api.osv.dev", "github.com", "gitlab.com",
                                   "git.kernel.org"};
  if (!llvm::is_contained(kAllowed, host))
    return createStringError("not fetched (host " + host.str() +
                             " is not one of api.osv.dev, github.com, "
                             "gitlab.com, git.kernel.org): " + url.str());
  auto curl = sys::findProgramByName("curl");
  if (!curl)
    return createStringError("curl not found (needed to fetch " + url.str() + ")");
  SmallString<128> tmp;
  if (std::error_code ec = sys::fs::createTemporaryFile("kraftwerk-cve", "txt", tmp))
    return createStringError(ec, "temporary file");
  std::string limit = std::to_string(maxBytes);
  SmallVector<StringRef> args = {*curl, "-sSfL", "--proto", "=https",
                                 "--proto-redir", "=https", "--max-redirs", "5",
                                 "--max-time", "30", "--max-filesize", limit,
                                 "-A", "kraftwerk-cve", "-o", tmp, url};
  std::string err;
  int rc = sys::ExecuteAndWait(*curl, args, std::nullopt, {}, 60, 0, &err);
  auto buf = MemoryBuffer::getFile(tmp);
  sys::fs::remove(tmp);
  if (rc != 0)
    return createStringError(formatv("fetching {0} failed (curl exit {1}{2})", url, rc,
                                     err.empty() ? "" : ": " + err)
                                 .str());
  if (!buf)
    return createStringError(buf.getError(), "reading the download");
  return (*buf)->getBuffer().take_front(maxBytes).str();
}

Expected<CveAdvisory> service::fetchAdvisory(StringRef id) {
  if (id.empty() || id.size() > 64 ||
      !llvm::all_of(id, [](char c) { return isAlnum(c) || c == '-' || c == '_' || c == '.'; }))
    return createStringError("not an advisory id: '" + id.str() + "'");
  auto text = fetchUrl("https://api.osv.dev/v1/vulns/" + id.str(), 2u << 20);
  if (!text)
    return text.takeError();
  return parseOsv(*text);
}

std::string service::patchUrlFor(StringRef fixUrl) {
  StringRef u = fixUrl.take_until([](char c) { return c == '#' || c == '?'; });
  if (fixUrl.contains("git.kernel.org") && fixUrl.contains("/commit/"))
    return (fixUrl.split("/commit/").first + "/patch/" + fixUrl.split("/commit/").second).str();
  if ((u.starts_with("https://github.com/") && u.contains("/commit/")) ||
      (u.starts_with("https://gitlab.com/") && u.contains("/-/commit/"))) {
    if (u.ends_with(".patch") || u.ends_with(".diff"))
      return u.str();
    return (u.rtrim('/') + ".patch").str();
  }
  return {};
}

Error service::loadCveInputs(StringRef id, StringRef advisoryFile,
                             StringRef patchFile, bool fetchPatch, CveAdvisory &adv,
                             std::vector<PatchHunk> &hunks, std::string &notes,
                             StringRef advisoryText, StringRef patchText) {
  if (advisoryText.size() > (4u << 20) || patchText.size() > (4u << 20))
    return createStringError("an advisory or patch over 4 MB");
  auto readLocal = [](StringRef path, std::initializer_list<const char *> exts) -> Expected<std::string> {
    if (!llvm::any_of(exts, [&](const char *e) { return path.ends_with(e); }))
      return createStringError("expected a " + join(exts.begin(), exts.end(), " / ") +
                               " file: " + path.str());
    auto buf = MemoryBuffer::getFile(path, /*IsText=*/true);
    if (!buf || (*buf)->getBufferSize() > (4u << 20))
      return createStringError("cannot read " + path.str() + " (missing or over 4 MB)");
    return (*buf)->getBuffer().str();
  };
  if (!advisoryText.empty()) {
    auto parsed = parseOsv(advisoryText);
    if (!parsed)
      return parsed.takeError();
    adv = std::move(*parsed);
  } else if (!advisoryFile.empty()) {
    auto text = readLocal(advisoryFile, {".json"});
    if (!text)
      return text.takeError();
    auto parsed = parseOsv(*text);
    if (!parsed)
      return parsed.takeError();
    adv = std::move(*parsed);
  } else {
    if (id.empty())
      return createStringError("need an id (CVE-YYYY-NNNN) or an advisory file");
    auto fetched = fetchAdvisory(id);
    if (!fetched)
      return fetched.takeError();
    adv = std::move(*fetched);
  }
  if (!patchText.empty() || !patchFile.empty()) {
    std::string text = patchText.str();
    if (text.empty()) {
      auto t = readLocal(patchFile, {".patch", ".diff"});
      if (!t)
        return t.takeError();
      text = std::move(*t);
    }
    hunks = parsePatch(text);
    // A local diff of the advisory's one fix commit: its source files come
    // from that commit.
    if (adv.fixUrls.size() == 1)
      for (PatchHunk &h : hunks)
        h.fixUrl = adv.fixUrls[0];
    return Error::success();
  }
  if (!fetchPatch)
    return Error::success();
  for (const std::string &u : adv.fixUrls) {
    std::string pu = patchUrlFor(u);
    if (pu.empty()) {
      notes += "; fix reference not fetched (not a known commit URL): " + u + "\n";
      continue;
    }
    auto diff = fetchUrl(pu);
    if (!diff) {
      notes += "; " + toString(diff.takeError()) + "\n";
      continue;
    }
    auto hs = parsePatch(*diff);
    for (PatchHunk &h : hs)
      h.fixUrl = u;
    hunks.insert(hunks.end(), hs.begin(), hs.end());
  }
  if (adv.fixUrls.empty())
    notes += "; the advisory names no fix commit: version evidence only\n";
  return Error::success();
}

//===----------------------------------------------------------------------===//
// The fix
//===----------------------------------------------------------------------===//

std::vector<PatchHunk> service::parsePatch(StringRef diff) {
  std::vector<PatchHunk> hunks;
  std::string file;
  auto source = [](StringRef f) {
    return f.ends_with(".c") || f.ends_with(".h") || f.ends_with(".cc") ||
           f.ends_with(".cpp") || f.ends_with(".cxx") || f.ends_with(".hpp") ||
           f.ends_with(".hh") || f.ends_with(".m") || f.ends_with(".mm") ||
           f.ends_with(".inc");
  };
  SmallVector<StringRef> lines;
  diff.split(lines, '\n');
  PatchHunk *cur = nullptr;
  for (StringRef line : lines) {
    line = line.rtrim('\r');
    if (line.starts_with("+++ ")) {
      StringRef f = line.drop_front(4);
      f.consume_front("b/");
      file = f.str();
      cur = nullptr;
      continue;
    }
    if (line.starts_with("--- ") || line.starts_with("diff ") || line.starts_with("index "))
      continue;
    if (line.starts_with("@@")) {
      cur = nullptr;
      if (!source(file))
        continue;
      PatchHunk h;
      h.file = file;
      // "@@ -a,b +c,d @@ int parse(const char *s)": the function name is the
      // identifier before the first '(' of the context, if any.
      StringRef ctx = line.drop_front(2);
      size_t end = ctx.find("@@");
      ctx = end == StringRef::npos ? StringRef() : ctx.drop_front(end + 2).trim();
      size_t paren = ctx.find('(');
      StringRef before = paren == StringRef::npos ? StringRef() : ctx.take_front(paren).rtrim();
      size_t i = before.size();
      while (i > 0 && (isAlnum(before[i - 1]) || before[i - 1] == '_'))
        --i;
      h.function = before.drop_front(i).str();
      h.header = ctx.str();
      hunks.push_back(std::move(h));
      cur = &hunks.back();
      continue;
    }
    if (!cur)
      continue;
    if (line.starts_with("+") || line.starts_with("-") || line.starts_with(" "))
      cur->lines.push_back(line.str());
    if (line.starts_with("+"))
      cur->added.push_back(line.drop_front().str());
    else if (line.starts_with("-"))
      cur->removed.push_back(line.drop_front().str());
    else if (line.starts_with(" "))
      cur->context.push_back(line.drop_front().str());
  }
  return hunks;
}

namespace {
struct LineTokens {
  std::set<int64_t> consts;
  std::set<std::string> strings, calls;
};

const std::set<std::string> &keywords() {
  static const std::set<std::string> k = {
      "if", "while", "for", "switch", "return", "sizeof", "defined", "case",
      "else", "do", "goto", "typeof", "alignof", "_Alignof", "__attribute__",
      "static_assert", "_Static_assert", "assert", "likely", "unlikely"};
  return k;
}

/// Constants, string literals and calls of C source lines (comments
/// removed; string contents unescaped).
LineTokens tokens(const std::vector<std::string> &lines) {
  LineTokens t;
  for (const std::string &raw : lines) {
    std::string code;
    for (size_t i = 0; i < raw.size(); ++i) {
      char c = raw[i];
      if (c == '/' && i + 1 < raw.size() && raw[i + 1] == '/')
        break;
      if (c == '/' && i + 1 < raw.size() && raw[i + 1] == '*') {
        size_t e = raw.find("*/", i + 2);
        if (e == std::string::npos)
          break;
        i = e + 1;
        continue;
      }
      if (c == '"') {
        std::string s;
        size_t j = i + 1;
        for (; j < raw.size() && raw[j] != '"'; ++j) {
          if (raw[j] == '\\' && j + 1 < raw.size()) {
            char n = raw[++j];
            s += n == 'n' ? '\n' : n == 't' ? '\t' : n == 'r' ? '\r' : n == '0' ? '\0' : n;
          } else {
            s += raw[j];
          }
        }
        if (s.size() >= 4)
          t.strings.insert(s);
        i = j;
        code += ' ';
        continue;
      }
      if (c == '\'') { // character literal: skip
        size_t j = raw.find('\'', i + 1 + (i + 1 < raw.size() && raw[i + 1] == '\\'));
        i = j == std::string::npos ? raw.size() : j;
        code += " 0 ";
        continue;
      }
      code += c;
    }
    for (size_t i = 0; i < code.size();) {
      char c = code[i];
      if (isAlpha(c) || c == '_') {
        size_t j = i;
        while (j < code.size() && (isAlnum(code[j]) || code[j] == '_'))
          ++j;
        std::string id = code.substr(i, j - i);
        size_t k = j;
        while (k < code.size() && code[k] == ' ')
          ++k;
        if (k < code.size() && code[k] == '(' && !keywords().count(id))
          t.calls.insert(id);
        i = j;
        continue;
      }
      if (isDigit(c)) {
        size_t j = i;
        while (j < code.size() && (isAlnum(code[j]) || code[j] == '.'))
          ++j;
        StringRef num = StringRef(code).substr(i, j - i).rtrim("uUlL");
        uint64_t v;
        if (!num.contains('.') && !num.getAsInteger(0, v) && v <= uint64_t(INT64_MAX) && v >= 3)
          t.consts.insert(int64_t(v));
        i = j;
        continue;
      }
      ++i;
    }
  }
  return t;
}

template <typename T>
std::set<T> minus(const std::set<T> &a, const std::set<T> &b, const std::set<T> &c) {
  std::set<T> r;
  for (const T &x : a)
    if (!b.count(x) && !c.count(x))
      r.insert(x);
  return r;
}

/// Version numbers in a string ("1.2.11", "3.0.7a").
std::vector<std::string> versionsIn(StringRef s) {
  std::vector<std::string> out;
  Regex re("([0-9]+(\\.[0-9]+)+[a-z]?)");
  SmallVector<StringRef> m;
  StringRef rest = s;
  while (re.match(rest, &m)) {
    out.push_back(m[1].str());
    rest = rest.drop_front(m[0].data() - rest.data() + m[0].size());
  }
  return out;
}

/// -1, 0, 1: a < b, a == b, a > b ("1.2.9" < "1.2.11"; a trailing letter
/// sorts after the bare number).
int compareVersions(StringRef a, StringRef b) {
  SmallVector<StringRef> pa, pb;
  a.split(pa, '.');
  b.split(pb, '.');
  for (size_t i = 0; i < std::max(pa.size(), pb.size()); ++i) {
    StringRef x = i < pa.size() ? pa[i] : "0", y = i < pb.size() ? pb[i] : "0";
    StringRef xd = x.take_while(isDigit), yd = y.take_while(isDigit);
    unsigned long long xn = 0, yn = 0;
    xd.getAsInteger(10, xn);
    yd.getAsInteger(10, yn);
    if (xn != yn)
      return xn < yn ? -1 : 1;
    StringRef xs = x.drop_front(xd.size()), ys = y.drop_front(yd.size());
    if (xs != ys)
      return xs < ys ? -1 : 1;
  }
  return 0;
}

bool looksLikeVersion(StringRef s) {
  return !s.empty() && isDigit(s.front()) && s.contains('.') && s.size() < 32;
}

/// Integer constants and called names in optimized LLVM IR text.
struct LiftedFacts {
  std::set<int64_t> consts;
  std::set<std::string> calls;
};

LiftedFacts factsOf(StringRef ir) {
  LiftedFacts f;
  SmallVector<StringRef> lines;
  ir.split(lines, '\n');
  for (StringRef line : lines) {
    if (line.starts_with("!") || line.starts_with(";") || line.starts_with("declare") ||
        line.starts_with("attributes") || line.starts_with("source_filename"))
      continue;
    line = line.split(", !dbg").first;
    // Calls: "call ... @name(".
    for (size_t p = line.find("@"); p != StringRef::npos; p = line.find("@", p + 1)) {
      if (!line.take_front(p).contains("call") && !line.take_front(p).contains("invoke"))
        continue;
      size_t e = p + 1;
      while (e < line.size() && (isAlnum(line[e]) || line[e] == '_' || line[e] == '.' || line[e] == '$'))
        ++e;
      StringRef name = line.slice(p + 1, e);
      name.consume_front("_"); // Mach-O style
      if (!name.empty())
        f.calls.insert(name.split('.').first.str());
    }
    // Constants: numbers after a space, '(' or ',' that are not value names.
    for (size_t i = 0; i < line.size(); ++i) {
      char prev = i ? line[i - 1] : ' ';
      bool neg = line[i] == '-' && i + 1 < line.size() && isDigit(line[i + 1]);
      if (!(isDigit(line[i]) || neg) || !(prev == ' ' || prev == '(' || prev == ',' || prev == '['))
        continue;
      size_t j = i + (neg ? 1 : 0);
      while (j < line.size() && isDigit(line[j]))
        ++j;
      if (j < line.size() && (isAlpha(line[j]) || line[j] == '_' || line[j] == '.'))
        continue;
      long long v;
      if (!line.slice(i, j).getAsInteger(10, v)) {
        f.consts.insert(v);
        f.consts.insert(-v);
      }
      i = j;
    }
  }
  return f;
}
} // namespace

Fingerprints service::fingerprints(const PatchHunk &h) {
  LineTokens a = tokens(h.added), r = tokens(h.removed), c = tokens(h.context);
  Fingerprints f;
  f.fixConsts = minus(a.consts, r.consts, c.consts);
  f.vulnConsts = minus(r.consts, a.consts, c.consts);
  f.fixStrings = minus(a.strings, r.strings, c.strings);
  f.vulnStrings = minus(r.strings, a.strings, c.strings);
  f.fixCalls = minus(a.calls, r.calls, c.calls);
  f.vulnCalls = minus(r.calls, a.calls, c.calls);
  f.fixCalls.erase(h.function);
  f.vulnCalls.erase(h.function);
  for (const auto *s : {&a.strings, &r.strings, &c.strings})
    f.strings.insert(s->begin(), s->end());
  return f;
}

namespace {
/// (type, name) of each parameter in a signature line; a parameter list cut
/// off by the line end keeps the parameters before the cut.
std::vector<std::pair<std::string, std::string>> parameters(StringRef sig) {
  std::vector<std::pair<std::string, std::string>> out;
  size_t open = sig.find('(');
  if (open == StringRef::npos)
    return out;
  StringRef list = sig.drop_front(open + 1);
  size_t close = list.rfind(')');
  if (close != StringRef::npos)
    list = list.take_front(close);
  SmallVector<StringRef> parts;
  list.split(parts, ',');
  for (StringRef p : parts) {
    p = p.trim();
    if (p.empty() || p == "void" || p == "...")
      continue;
    size_t i = p.size();
    while (i > 0 && (isAlnum(p[i - 1]) || p[i - 1] == '_'))
      --i;
    StringRef name = p.drop_front(i), type = p.take_front(i).trim();
    if (type.empty()) // unnamed parameter or K&R
      type = name, name = "";
    out.push_back({type.str(), name.str()});
  }
  return out;
}

/// Width and signedness of a C parameter type, or nullopt if unknown.
std::optional<std::pair<unsigned, bool>> intType(StringRef t) {
  if (t.contains('*'))
    return std::make_pair(64u, false); // a pointer (NULL checks)
  std::string s = t.str();
  for (const char *q : {"const ", "volatile ", "register "})
    for (size_t p; (p = s.find(q)) != std::string::npos;)
      s.erase(p, strlen(q));
  StringRef v = StringRef(s).trim();
  static const std::pair<const char *, std::pair<unsigned, bool>> kTypes[] = {
      {"size_t", {64, false}}, {"uintptr_t", {64, false}}, {"uint64_t", {64, false}},
      {"u64", {64, false}}, {"unsigned long", {64, false}}, {"unsigned long long", {64, false}},
      {"unsigned long int", {64, false}}, {"ssize_t", {64, true}}, {"int64_t", {64, true}},
      {"s64", {64, true}}, {"long", {64, true}}, {"long long", {64, true}}, {"long int", {64, true}},
      {"off_t", {64, true}}, {"ptrdiff_t", {64, true}}, {"intptr_t", {64, true}},
      {"unsigned", {32, false}}, {"unsigned int", {32, false}}, {"uint32_t", {32, false}},
      {"u32", {32, false}}, {"uint", {32, false}}, {"int", {32, true}}, {"int32_t", {32, true}},
      {"s32", {32, true}}, {"uint16_t", {16, false}}, {"u16", {16, false}},
      {"unsigned short", {16, false}}, {"short", {16, true}}, {"int16_t", {16, true}},
      {"uint8_t", {8, false}}, {"u8", {8, false}}, {"unsigned char", {8, false}},
      {"char", {8, true}}, {"int8_t", {8, true}}, {"bool", {8, false}}, {"_Bool", {8, false}}};
  for (const auto &[n, wt] : kTypes)
    if (v == n)
      return wt;
  return std::nullopt;
}
} // namespace

std::vector<FixGuard> service::fixGuards(const PatchHunk &h) {
  std::vector<FixGuard> out;
  auto params = parameters(h.header);
  static const bool debug = getenv("KRAFTWERK_CVE_DEBUG") != nullptr;
  if (debug) {
    errs() << "cve: hunk " << h.file << " header '" << h.header << "' params:";
    for (auto &[t, n] : params)
      errs() << " [" << t << "|" << n << "]";
    errs() << "\n";
  }
  // The added lines as one text (comments removed), each followed by the
  // unchanged lines right after it (up to two): a fix may change only the
  // condition and keep the `return` below it. A guard's `if` must be in an
  // added line; `added` holds the ranges of added text. Other lines break
  // the text (";;") so a match cannot span them.
  std::string text;
  std::vector<std::pair<size_t, size_t>> added;
  unsigned afterAdded = 99;
  auto clean = [](std::string line) {
    if (size_t c = line.find("//"); c != std::string::npos)
      line.erase(c);
    for (size_t p; (p = line.find("/*")) != std::string::npos;) {
      size_t e = line.find("*/", p + 2);
      line.erase(p, e == std::string::npos ? std::string::npos : e + 2 - p);
    }
    return line;
  };
  for (const std::string &l : h.lines) {
    char kind = l.empty() ? ' ' : l[0];
    std::string body = clean(l.substr(1));
    if (kind == '+') {
      added.push_back({text.size(), text.size() + body.size() + 1});
      text += body + " ";
      afterAdded = 0;
    } else if (kind == ' ' && afterAdded < 2) {
      text += body + " ";
      ++afterAdded;
    } else {
      if (kind == '-')
        continue; // removed lines are not in the fixed code, nor a break
      text += " ;; ";
      afterAdded = 99;
    }
  }
  auto inAdded = [&](size_t pos) {
    return llvm::any_of(added, [&](auto r) { return pos >= r.first && pos < r.second; });
  };
  static const char *kExits[] = {"return", "goto", "break", "continue", "abort",
                                 "exit", "panic", "BUG", "die"};
  for (size_t at = 0; (at = text.find("if", at)) != std::string::npos; at += 2) {
    if (at && (isAlnum(text[at - 1]) || text[at - 1] == '_'))
      continue;
    if (!inAdded(at))
      continue; // an unchanged check: not what the fix adds
    size_t open = text.find_first_not_of(' ', at + 2);
    if (open == std::string::npos || text[open] != '(')
      continue;
    int depth = 0;
    size_t close = open;
    for (; close < text.size(); ++close) {
      depth += text[close] == '(' ? 1 : text[close] == ')' ? -1 : 0;
      if (!depth)
        break;
    }
    if (close >= text.size())
      break;
    StringRef rest = StringRef(text).drop_front(close + 1).ltrim().ltrim('{').ltrim();
    if (!llvm::any_of(kExits, [&](const char *e) { return rest.starts_with(e); }))
      continue; // not an early exit
    StringRef cond = StringRef(text).slice(open + 1, close).trim();
    // Each disjunct of the condition exits on its own.
    SmallVector<StringRef> disj;
    {
      int d = 0;
      size_t from = 0;
      for (size_t i = 0; i + 1 < cond.size(); ++i) {
        d += cond[i] == '(' ? 1 : cond[i] == ')' ? -1 : 0;
        if (!d && cond[i] == '|' && cond[i + 1] == '|') {
          disj.push_back(cond.slice(from, i).trim());
          from = i + 2;
        }
      }
      disj.push_back(cond.drop_front(from).trim());
    }
    for (StringRef c : disj) {
      while (c.starts_with("(") && c.ends_with(")"))
        c = c.drop_front().drop_back().trim();
      if (debug)
        errs() << "cve:   condition '" << c << "'\n";
      // lhs OP rhs, or "!x" (x == 0). The operator at the top level
      // ("->" is not one).
      std::string lhsT, rhsT, op;
      if (c.starts_with("!") && !c.starts_with("!=")) {
        lhsT = c.drop_front().trim().str(), rhsT = "0", op = "==";
      } else {
        size_t opAt = StringRef::npos;
        int d = 0;
        for (size_t i = 0; i < c.size() && opAt == StringRef::npos; ++i) {
          d += c[i] == '(' ? 1 : c[i] == ')' ? -1 : 0;
          if (d)
            continue;
          if (c[i] == '-' && i + 1 < c.size() && c[i + 1] == '>') {
            ++i;
            continue;
          }
          for (const char *o : {">=", "<=", "==", "!=", ">", "<"})
            if (c.drop_front(i).starts_with(o) && !c.drop_front(i).starts_with(">>") &&
                !c.drop_front(i).starts_with("<<")) {
              opAt = i, op = o;
              break;
            }
        }
        if (opAt == StringRef::npos) {
          // A bare value: `if (c->closed)` means c->closed != 0.
          lhsT = c.str(), rhsT = "0", op = "!=";
        } else {
          lhsT = c.take_front(opAt).trim().str();
          rhsT = c.drop_front(opAt + op.size()).trim().str();
        }
      }
      auto operand = [&](StringRef t) -> std::optional<GuardOperand> {
        t = t.trim();
        while (t.starts_with("(") && t.ends_with(")") && t.count('(') == 1)
          t = t.drop_front().drop_back().trim();
        // A cast in front ("(size_t)len") is dropped.
        if (t.starts_with("(")) {
          size_t e = t.find(')');
          StringRef inner = e == StringRef::npos ? StringRef() : t.slice(1, e);
          if (!inner.empty() && llvm::all_of(inner, [](char ch) {
                return isAlnum(ch) || ch == '_' || ch == ' ' || ch == '*';
              }))
            t = t.drop_front(e + 1).ltrim();
        }
        GuardOperand o;
        o.text = t.str();
        if (t == "NULL" || t == "nullptr")
          return o; // the constant 0
        static const Regex kNum("^(0[xX][0-9a-fA-F]+|[0-9]+)[uUlL]*$");
        SmallVector<StringRef> m;
        if (kNum.match(t, &m)) {
          if (m[1].getAsInteger(0, o.value))
            return std::nullopt;
          return o;
        }
        // name, then ->member / .member steps
        size_t i = 0;
        auto ident = [&]() {
          size_t st = i;
          while (i < t.size() && (isAlnum(t[i]) || t[i] == '_'))
            ++i;
          return t.slice(st, i).str();
        };
        if (t.empty() || !(isAlpha(t[0]) || t[0] == '_'))
          return std::nullopt;
        std::string name = ident();
        while (i < t.size()) {
          PathStep step;
          if (t.drop_front(i).starts_with("->"))
            step.arrow = true, i += 2;
          else if (t[i] == '.')
            step.arrow = false, i += 1;
          else
            return std::nullopt; // an index, a call, arithmetic: not supported
          step.name = ident();
          if (step.name.empty())
            return std::nullopt;
          o.path.push_back(step);
        }
        for (size_t pi = 0; pi < params.size(); ++pi)
          if (params[pi].second == name) {
            o.param = int(pi);
            o.paramType = params[pi].first;
          }
        if (o.param < 0)
          return std::nullopt; // not a parameter: no register to look at
        if (o.path.empty()) {
          if (!intType(o.paramType))
            return std::nullopt;
          o.kind = GuardOperand::Param;
        } else {
          if (!o.path.front().arrow || !StringRef(o.paramType).contains('*'))
            return std::nullopt; // a struct passed by value
          o.kind = GuardOperand::Field;
        }
        return o;
      };
      // A side: terms split at top-level + and - ("->" is not a minus).
      auto side = [&](StringRef t) -> std::optional<GuardExpr> {
        GuardExpr e;
        e.text = t.trim().str();
        std::vector<std::pair<StringRef, int>> parts; // term text, sign
        {
          t = t.trim();
          int dp = 0, sign = 1;
          size_t from = 0;
          if (t.starts_with("-") && !t.starts_with("->")) {
            sign = -1;
            from = 1;
          }
          for (size_t i = from; i < t.size(); ++i) {
            dp += t[i] == '(' || t[i] == '[' ? 1 : t[i] == ')' || t[i] == ']' ? -1 : 0;
            if (dp)
              continue;
            bool minus = t[i] == '-' && !(i + 1 < t.size() && (t[i + 1] == '>' || t[i + 1] == '-'));
            if ((t[i] == '+' && !(i + 1 < t.size() && t[i + 1] == '+')) || minus) {
              if (i == from)
                return std::nullopt;
              parts.push_back({t.slice(from, i).trim(), sign});
              sign = t[i] == '-' ? -1 : 1;
              from = i + 1;
            }
          }
          parts.push_back({t.drop_front(from).trim(), sign});
        }
        for (auto [pt, sign] : parts) {
          int64_t coeff = sign;
          // k * x, x * k
          if (size_t star = pt.find('*'); star != StringRef::npos && star > 0 && star + 1 < pt.size()) {
            StringRef a = pt.take_front(star).trim(), b = pt.drop_front(star + 1).trim();
            uint64_t k;
            static const Regex kNum("^(0[xX][0-9a-fA-F]+|[0-9]+)[uUlL]*$");
            SmallVector<StringRef> m;
            if (kNum.match(a, &m) && !m[1].getAsInteger(0, k))
              coeff *= int64_t(k), pt = b;
            else if (kNum.match(b, &m) && !m[1].getAsInteger(0, k))
              coeff *= int64_t(k), pt = a;
          }
          // sizeof(param->field), sizeof(type)
          if (pt.starts_with("sizeof")) {
            StringRef inner = pt.drop_front(6).trim();
            if (inner.starts_with("(") && inner.ends_with(")"))
              inner = inner.drop_front().drop_back().trim();
            auto f = operand(inner);
            GuardOperand o;
            o.text = pt.str();
            if (f && f->kind == GuardOperand::Field) {
              o = *f;
              o.kind = GuardOperand::SizeofField;
              o.text = pt.str();
            } else if (!inner.contains("->") && !inner.contains('.')) {
              o.kind = GuardOperand::SizeofType;
              o.paramType = inner.str();
            } else {
              return std::nullopt;
            }
            e.terms.push_back({o, coeff});
            continue;
          }
          auto o = operand(pt);
          if (!o)
            return std::nullopt;
          if (o->kind == GuardOperand::Const)
            e.constant += coeff * int64_t(o->value);
          else
            e.terms.push_back({*o, coeff});
        }
        return e;
      };
      auto l = side(lhsT), r = side(rhsT);
      if (!l || !r || (l->isConst() && r->isConst()))
        continue;
      FixGuard g;
      g.text = c.str();
      g.op = op;
      g.lhs = *l;
      g.rhs = *r;
      if (g.lhs.isConst()) { // constants to the right
        std::swap(g.lhs, g.rhs);
        g.op = op == ">" ? "<" : op == "<" ? ">" : op == ">=" ? "<=" : op == "<=" ? ">=" : op;
      }
      out.push_back(std::move(g));
    }
  }
  return out;
}

//===----------------------------------------------------------------------===//
// Matching
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// The binary's package
//===----------------------------------------------------------------------===//

namespace {
/// dpkg's verrevcmp: non-digit runs by character (letters before
/// non-letters, '~' before everything, even the end), digit runs by value.
int dpkgPart(StringRef a, StringRef b) {
  auto order = [](int c) {
    if (isDigit(c))
      return 0;
    if (isAlpha(c))
      return c;
    if (c == '~')
      return -1;
    if (c)
      return c + 256;
    return 0;
  };
  size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    int diff = 0;
    while ((i < a.size() && !isDigit(a[i])) || (j < b.size() && !isDigit(b[j]))) {
      int ac = i < a.size() ? order(uint8_t(a[i])) : 0;
      int bc = j < b.size() ? order(uint8_t(b[j])) : 0;
      if (ac != bc)
        return ac < bc ? -1 : 1;
      ++i, ++j;
    }
    while (i < a.size() && a[i] == '0')
      ++i;
    while (j < b.size() && b[j] == '0')
      ++j;
    while (i < a.size() && isDigit(a[i]) && j < b.size() && isDigit(b[j])) {
      if (!diff)
        diff = a[i] - b[j];
      ++i, ++j;
    }
    if (i < a.size() && isDigit(a[i]))
      return 1;
    if (j < b.size() && isDigit(b[j]))
      return -1;
    if (diff)
      return diff < 0 ? -1 : 1;
  }
  return 0;
}
} // namespace

int service::compareDebianVersions(StringRef a, StringRef b) {
  auto split = [](StringRef v, unsigned long long &epoch, StringRef &up, StringRef &rev) {
    epoch = 0;
    if (size_t c = v.find(':'); c != StringRef::npos) {
      v.take_front(c).getAsInteger(10, epoch);
      v = v.drop_front(c + 1);
    }
    size_t d = v.rfind('-');
    up = d == StringRef::npos ? v : v.take_front(d);
    rev = d == StringRef::npos ? StringRef() : v.drop_front(d + 1);
  };
  unsigned long long ea, eb;
  StringRef ua, ub, ra, rb;
  split(a, ea, ua, ra);
  split(b, eb, ub, rb);
  if (ea != eb)
    return ea < eb ? -1 : 1;
  if (int c = dpkgPart(ua, ub))
    return c;
  return dpkgPart(ra, rb);
}

int service::compareRpmVersions(StringRef a, StringRef b) {
  // rpmvercmp: alphanumeric segments; digits beat letters; '~' sorts first.
  size_t i = 0, j = 0;
  while (i < a.size() || j < b.size()) {
    while (i < a.size() && !isAlnum(a[i]) && a[i] != '~')
      ++i;
    while (j < b.size() && !isAlnum(b[j]) && b[j] != '~')
      ++j;
    bool ta = i < a.size() && a[i] == '~', tb = j < b.size() && b[j] == '~';
    if (ta || tb) {
      if (!ta)
        return 1;
      if (!tb)
        return -1;
      ++i, ++j;
      continue;
    }
    if (i >= a.size() || j >= b.size())
      break;
    bool num = isDigit(a[i]);
    size_t i2 = i, j2 = j;
    while (i2 < a.size() && (num ? isDigit(a[i2]) : isAlpha(a[i2])))
      ++i2;
    while (j2 < b.size() && (num ? isDigit(b[j2]) : isAlpha(b[j2])))
      ++j2;
    if (j2 == j)
      return num ? 1 : -1; // a segment of the other kind
    StringRef sa = a.slice(i, i2), sb = b.slice(j, j2);
    if (num) {
      sa = sa.ltrim('0');
      sb = sb.ltrim('0');
      if (sa.size() != sb.size())
        return sa.size() < sb.size() ? -1 : 1;
    }
    if (int c = sa.compare(sb))
      return c < 0 ? -1 : 1;
    i = i2, j = j2;
  }
  bool ra = i < a.size(), rb = j < b.size();
  return ra == rb ? 0 : ra ? 1 : -1;
}

std::optional<InstalledPackage> service::installedPackage(StringRef file) {
  InstalledPackage pk;
  {
    const char *osr = getenv("KRAFTWERK_OS_RELEASE");
    if (auto buf = MemoryBuffer::getFile(osr ? osr : "/etc/os-release")) {
      SmallVector<StringRef> lines;
      (*buf)->getBuffer().split(lines, '\n');
      for (StringRef l : lines) {
        auto [k, v] = l.split('=');
        v = v.trim().trim('"');
        if (k == "ID")
          pk.distro = v.str();
        else if (k == "VERSION_ID")
          pk.distroVersion = v.str();
      }
    }
  }
  SmallString<256> real;
  if (sys::fs::real_path(file, real))
    real = file;
  // The same file under /usr and the merged / (usrmerge).
  std::vector<std::string> names = {real.str().str(), file.str()};
  for (std::string n : std::vector<std::string>(names))
    if (StringRef(n).starts_with("/usr/"))
      names.push_back(n.substr(4));
    else if (StringRef(n).starts_with("/"))
      names.push_back("/usr" + n);

  // dpkg: which info/*.list names the file; the version from status.
  const char *droot = getenv("KRAFTWERK_DPKG_ROOT");
  std::string dpkg = droot ? droot : "/var/lib/dpkg";
  std::error_code ec;
  for (sys::fs::directory_iterator it(dpkg + "/info", ec), end; !ec && it != end; it.increment(ec)) {
    StringRef f = it->path();
    if (!f.ends_with(".list"))
      continue;
    auto buf = MemoryBuffer::getFile(f);
    if (!buf)
      continue;
    SmallVector<StringRef> lines;
    (*buf)->getBuffer().split(lines, '\n');
    if (!llvm::any_of(lines, [&](StringRef l) { return llvm::is_contained(names, l.str()); }))
      continue;
    pk.manager = "dpkg";
    pk.package = sys::path::stem(f).split(':').first.str();
    if (auto st = MemoryBuffer::getFile(dpkg + "/status")) {
      SmallVector<StringRef> paras;
      (*st)->getBuffer().split(paras, "\n\n");
      for (StringRef para : paras) {
        SmallVector<StringRef> fl;
        para.split(fl, '\n');
        std::string name, version, source, status;
        for (StringRef l : fl) {
          auto [k, v] = l.split(':');
          v = v.trim();
          if (k == "Package") name = v.str();
          else if (k == "Version") version = v.str();
          else if (k == "Source") source = v.str();
          else if (k == "Status") status = v.str();
        }
        if (name != pk.package || !StringRef(status).ends_with("installed"))
          continue;
        pk.version = version;
        // "Source: openssl (1.1.1n-0+deb11u3)": the name (and its version).
        pk.source = StringRef(source).split(' ').first.str();
        if (pk.source.empty())
          pk.source = pk.package;
      }
    }
    return pk.version.empty() ? std::nullopt : std::optional<InstalledPackage>(pk);
  }

  // rpm and pacman through their query commands, if installed.
  auto run = [](StringRef prog, ArrayRef<StringRef> args) -> std::string {
    auto exe = sys::findProgramByName(prog);
    if (!exe)
      return {};
    SmallString<128> tmp;
    if (sys::fs::createTemporaryFile("kraftwerk-pkg", "txt", tmp))
      return {};
    SmallVector<StringRef> argv = {*exe};
    argv.append(args.begin(), args.end());
    std::optional<StringRef> redirects[] = {std::nullopt, StringRef(tmp), StringRef("")};
    int rc = sys::ExecuteAndWait(*exe, argv, std::nullopt, redirects, 20);
    auto buf = MemoryBuffer::getFile(tmp);
    sys::fs::remove(tmp);
    return rc == 0 && buf ? (*buf)->getBuffer().trim().str() : std::string();
  };
  if (!droot) {
    std::string q = run("rpm", {"-qf", "--qf", "%{NAME} %{EPOCHNUM}:%{VERSION}-%{RELEASE} %{SOURCERPM}\n", real});
    SmallVector<StringRef> f;
    StringRef(q).split(f, ' ');
    if (f.size() >= 2 && !q.empty() && !StringRef(q).contains("not owned")) {
      pk.manager = "rpm";
      pk.package = f[0].str();
      pk.version = StringRef(f[1]).starts_with("0:") ? f[1].drop_front(2).str() : f[1].str();
      // foo-1.2-3.el9.src.rpm -> foo
      StringRef srpm = f.size() > 2 ? f[2] : f[0];
      SmallVector<StringRef> parts;
      srpm.split(parts, '-');
      pk.source = parts.size() > 2 ? join(ArrayRef<StringRef>(parts).drop_back(2), "-") : pk.package;
      return pk;
    }
    std::string o = run("pacman", {"-Qo", real});
    // "/usr/lib/libz.so.1 is owned by zlib 1:1.3.1-2"
    if (size_t at = o.find(" is owned by "); at != std::string::npos) {
      SmallVector<StringRef> f2;
      StringRef(o).drop_front(at + 13).split(f2, ' ');
      if (f2.size() >= 2) {
        pk.manager = "pacman";
        pk.package = pk.source = f2[0].str();
        pk.version = f2[1].str();
        return pk;
      }
    }
  }
  return std::nullopt;
}

namespace {
/// Argument registers of the integer parameters, by convention.
std::vector<std::string> argumentRegisters(StringRef abi) {
  if (abi == "sysv")
    return {"rdi", "rsi", "rdx", "rcx", "r8", "r9"};
  if (abi == "win64")
    return {"rcx", "rdx", "r8", "r9"};
  if (abi == "aapcs64")
    return {"x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"};
  if (abi == "aapcs" || abi == "aapcs-vfp")
    return {"r0", "r1", "r2", "r3"};
  return {};
}

std::optional<uint64_t> addressOfLoc(mlir::Location loc) {
  if (auto f = mlir::dyn_cast<mlir::FusedLoc>(loc)) {
    for (mlir::Location l : f.getLocations())
      if (auto a = addressOfLoc(l))
        return a;
    return std::nullopt;
  }
  if (auto n = mlir::dyn_cast<mlir::NameLoc>(loc)) {
    StringRef t = n.getName().getValue();
    t.consume_front("0x");
    uint64_t a;
    if (!t.getAsInteger(16, a))
      return a;
  }
  return std::nullopt;
}

/// A guard operand, resolved for one binary: the C type it compares as and
/// where its value comes from (an argument register, a load chain).
struct ResolvedOperand {
  bool isConst = false;
  uint64_t value = 0;
  unsigned cWidth = 32;
  bool isSigned = true;
  std::string reg;                // Param, Field: the parameter's register
  std::vector<uint64_t> offsets;  // Field: the load chain from the register
  std::string assumed;            // Field: the #if choices of its layout
  unsigned loadBits = 0;          // Field: the field's width in bits
  unsigned bitOffset = 0;         // Field: a bitfield's first bit in its bytes
  unsigned inferDepth = 0;        // Field without a layout: loads to infer it from
  std::string text;               // Field: as written ("b->len")
  std::string desc;               // "b->len at +0xc (unsigned int, DWARF)"
};

/// One side of a guard, resolved: constant + sum of coeff * operand.
struct ResolvedExpr {
  std::vector<std::pair<ResolvedOperand, int64_t>> terms;
  int64_t constant = 0;
};

/// C's usual arithmetic conversions: the type two operands meet in (after
/// integer promotion: anything narrower than int becomes int).
std::pair<unsigned, bool> usualConversion(std::pair<unsigned, bool> a, std::pair<unsigned, bool> b) {
  auto promote = [](std::pair<unsigned, bool> t) {
    return t.first < 32 ? std::make_pair(32u, true) : t;
  };
  a = promote(a), b = promote(b);
  if (a.second == b.second)
    return {std::max(a.first, b.first), a.second};
  auto u = a.second ? b : a, sg = a.second ? a : b;
  if (u.first >= sg.first)
    return {u.first, false};
  return {sg.first, true};
}

std::pair<unsigned, bool> typeOfConstant(int64_t v) {
  return v >= INT32_MIN && v <= INT32_MAX ? std::make_pair(32u, true) : std::make_pair(64u, true);
}

std::pair<unsigned, bool> typeOfOperand(const ResolvedOperand &o) {
  if (o.isConst)
    return o.value <= 0x7fffffffull ? std::make_pair(32u, true)
           : o.value <= 0x7fffffffffffffffull ? std::make_pair(64u, true)
                                              : std::make_pair(64u, false);
  return {o.cWidth, o.isSigned};
}

/// The C type of a side: its terms and constant under the usual conversions.
std::pair<unsigned, bool> typeOfExpr(const ResolvedExpr &e) {
  std::pair<unsigned, bool> t = e.terms.empty() ? typeOfConstant(e.constant) : std::make_pair(32u, true);
  bool first = true;
  for (const auto &[o, k] : e.terms) {
    t = first ? usualConversion(typeOfOperand(o), {32, true}) : usualConversion(t, typeOfOperand(o));
    first = false;
  }
  if (!e.terms.empty() && e.constant)
    t = usualConversion(t, typeOfConstant(e.constant));
  return t;
}

/// Where the fix's guard is in a lifted function: a conditional branch
/// whose condition depends only on the guard's operands (argument
/// registers, field loads from them) and which, for every value satisfying
/// the guard (proven by Z3), goes to code that only exits (it may call a
/// reporting function; it rejoins the rest at most in blocks that just
/// return).
struct GuardResult {
  bool paramUsed = false;           // the function reads an operand (recognized)
  std::optional<uint64_t> at;       // the branch's instruction
};

/// The loads a function makes through its parameter register `reg`: each
/// as its load chain (offsets from the register, then from each loaded
/// pointer) and width in bits, with `depth` loads in the chain. Candidates
/// for a field whose layout is unknown.
std::vector<std::pair<std::vector<uint64_t>, unsigned>> fieldLoads(mlir::Operation *module, StringRef reg,
                                                                   unsigned depth) {
  std::vector<std::pair<std::vector<uint64_t>, unsigned>> out;
  mlir::func::FuncOp fn;
  module->walk([&](mlir::func::FuncOp f) {
    if (!fn && !f.getBody().empty())
      fn = f;
  });
  const common::ArchInfo *arch = fn ? common::archOf(fn) : nullptr;
  if (!arch)
    return out;
  mlir::Block &entry = fn.getBody().front();
  mlir::Value base;
  for (unsigned i = 0; i < entry.getNumArguments(); ++i)
    if (arch->valueName(i) == reg && mlir::isa<mlir::IntegerType>(entry.getArgument(i).getType()))
      base = entry.getArgument(i);
  if (!base)
    return out;
  std::function<std::optional<std::vector<uint64_t>>(mlir::Value, unsigned)> chainOf;
  chainOf = [&](mlir::Value addr, unsigned lvl) -> std::optional<std::vector<uint64_t>> {
    if (lvl > 4)
      return std::nullopt;
    mlir::Value b = addr;
    uint64_t off = 0;
    if (auto add = addr.getDefiningOp<mlir::arith::AddIOp>()) {
      llvm::APInt k;
      if (matchPattern(add.getRhs(), mlir::m_ConstantInt(&k)))
        b = add.getLhs(), off = k.getZExtValue();
      else if (matchPattern(add.getLhs(), mlir::m_ConstantInt(&k)))
        b = add.getRhs(), off = k.getZExtValue();
    }
    if (off > 0x10000)
      return std::nullopt;
    if (b == base)
      return std::vector<uint64_t>{off};
    if (auto ld = b.getDefiningOp<mach::LoadOp>())
      if (auto c = chainOf(ld.getAddr(), lvl + 1)) {
        c->push_back(off);
        return c;
      }
    return std::nullopt;
  };
  std::set<std::pair<std::vector<uint64_t>, unsigned>> seen;
  fn.walk([&](mach::LoadOp ld) {
    unsigned w = mlir::isa<mlir::IntegerType>(ld.getType()) ? ld.getType().getIntOrFloatBitWidth() : 0;
    if (!w || w > 64)
      return;
    if (auto c = chainOf(ld.getAddr(), 0); c && c->size() == depth && seen.insert({*c, w}).second)
      out.push_back({*c, w});
  });
  return out;
}

GuardResult findGuard(mlir::Operation *module, const FixGuard &g, const ResolvedExpr &le,
                      const ResolvedExpr &re) {
  GuardResult res;
  mlir::func::FuncOp fn;
  module->walk([&](mlir::func::FuncOp f) {
    if (!fn && !f.getBody().empty())
      fn = f;
  });
  if (!fn)
    return res;
  const common::ArchInfo *arch = common::archOf(fn);
  if (!arch)
    return res;
  mlir::Block &entry = fn.getBody().front();
  auto argOf = [&](StringRef reg) -> mlir::Value {
    for (unsigned i = 0; i < entry.getNumArguments(); ++i)
      if (arch->valueName(i) == reg && mlir::isa<mlir::IntegerType>(entry.getArgument(i).getType()))
        return entry.getArgument(i);
    return {};
  };
  // The inputs: one per operand that is not a constant.
  std::vector<mba::GuardInput> inputs;
  struct Matcher {
    mlir::Value base;                // the argument register
    bool field = false;
    std::vector<uint64_t> offsets;
    unsigned bits = 0;
    unsigned bitOffset = 0;          // a bitfield's first bit
  };
  std::vector<Matcher> matchers;
  bool failed = false;
  // One input per distinct operand (the same field twice is one input).
  auto addInput = [&](const ResolvedOperand &o) -> int {
    mlir::Value base = argOf(o.reg);
    if (!base) {
      failed = true;
      return -1;
    }
    for (size_t k = 0; k < matchers.size(); ++k)
      if (matchers[k].base == base && matchers[k].offsets == o.offsets &&
          matchers[k].bitOffset == o.bitOffset && (o.offsets.empty() || matchers[k].bits == o.loadBits))
        return int(k);
    Matcher m;
    m.base = base;
    unsigned bw = base.getType().getIntOrFloatBitWidth();
    mba::GuardInput gi;
    if (o.offsets.empty()) {
      gi.varWidth = bw;
      gi.cWidth = std::min(o.cWidth, bw);
      m.bits = bw;
    } else {
      m.field = true;
      m.offsets = o.offsets;
      m.bits = o.loadBits;
      m.bitOffset = o.bitOffset;
      gi.varWidth = gi.cWidth = o.loadBits;
    }
    gi.isSigned = o.isSigned;
    inputs.push_back(gi);
    matchers.push_back(m);
    return int(inputs.size()) - 1;
  };
  auto buildSide = [&](const ResolvedExpr &e) {
    mba::GuardSide sd;
    sd.constant = e.constant;
    for (const auto &[o, k] : e.terms) {
      if (o.isConst) {
        sd.constant += int64_t(o.value) * k;
        continue;
      }
      sd.terms.push_back({addInput(o), k});
    }
    auto [w, sg] = typeOfExpr(e);
    sd.width = w, sd.isSigned = sg;
    return sd;
  };
  mba::GuardSide lside = buildSide(le), rside = buildSide(re);
  if (failed || inputs.empty())
    return res;
  // Set below, once the classifier exists: every operand is seen read.
  // `a` = (the pointer of a field's last level) + k: k, else nullopt. The
  // first level's pointer is the argument register, a later level's the
  // value of the previous level's load.
  std::function<bool(mlir::Value, const Matcher &, int)> addrIs;
  auto split = [](mlir::Value a, mlir::Value &b, uint64_t &off) {
    b = a, off = 0;
    if (auto add = a.getDefiningOp<mlir::arith::AddIOp>()) {
      llvm::APInt k;
      if (matchPattern(add.getRhs(), mlir::m_ConstantInt(&k)))
        b = add.getLhs(), off = k.getZExtValue();
      else if (matchPattern(add.getLhs(), mlir::m_ConstantInt(&k)))
        b = add.getRhs(), off = k.getZExtValue();
    }
  };
  auto pointerIs = [&](mlir::Value b, const Matcher &m, int lvl) -> bool {
    if (lvl == 0)
      return b == m.base;
    auto ld = b.getDefiningOp<mach::LoadOp>();
    return ld && addrIs(ld.getAddr(), m, lvl - 1);
  };
  addrIs = [&](mlir::Value a, const Matcher &m, int lvl) -> bool {
    mlir::Value b;
    uint64_t off;
    split(a, b, off);
    return off == m.offsets[lvl] && pointerIs(b, m, lvl);
  };
  // The parts of a cone leaf that are operands: an argument register (or
  // its low bits), or a load covering whole fields (one field, or several
  // adjacent ones read at once).
  std::function<std::vector<mba::LeafPart>(mlir::Value)> classify;
  classify = [&](mlir::Value l) -> std::vector<mba::LeafPart> {
    std::vector<mba::LeafPart> parts;
    unsigned w = mlir::isa<mlir::IntegerType>(l.getType()) ? l.getType().getIntOrFloatBitWidth() : 0;
    if (!w)
      return parts;
    // A zero extension keeps the parts at their bits (a byte load widened
    // before a bitfield test).
    if (auto ext = l.getDefiningOp<mlir::arith::ExtUIOp>())
      return classify(ext.getIn());
    // A slice of a wide value (one load of adjacent fields, split): the
    // parts of the value inside the slice's window.
    if (auto sl = l.getDefiningOp<mach::SliceOp>()) {
      bool ofRegister = llvm::any_of(matchers, [&](const Matcher &m) {
        return !m.field && sl.getInput() == m.base;
      });
      if (!ofRegister) {
        // slice(x >> k, o) is slice(x, o + k) (a logical shift by a
        // constant, as long as the window stays inside x).
        unsigned lo = sl.getOffset();
        mlir::Value v = sl.getInput();
        while (auto sh = v.getDefiningOp<mlir::arith::ShRUIOp>()) {
          llvm::APInt k;
          if (!matchPattern(sh.getRhs(), mlir::m_ConstantInt(&k)))
            break;
          lo += unsigned(k.getZExtValue());
          v = sh.getLhs();
        }
        unsigned vw = mlir::isa<mlir::IntegerType>(v.getType()) ? v.getType().getIntOrFloatBitWidth() : 0;
        if (lo + w > vw)
          return parts;
        for (const mba::LeafPart &p : classify(v))
          if (p.leafBit >= lo && p.leafBit + p.bits <= lo + w)
            parts.push_back({p.input, p.leafBit - lo, p.bits});
        return parts;
      }
    }
    for (size_t k = 0; k < matchers.size(); ++k) {
      const Matcher &m = matchers[k];
      if (!m.field) {
        if (l == m.base)
          return {{int(k), 0, std::min(w, m.bits)}};
        if (auto sl = l.getDefiningOp<mach::SliceOp>())
          if (sl.getInput() == m.base && sl.getOffset() == 0)
            return {{int(k), 0, w}};
        continue;
      }
      auto ld = l.getDefiningOp<mach::LoadOp>();
      if (!ld)
        continue;
      mlir::Value b;
      uint64_t k0;
      split(ld.getAddr(), b, k0);
      int last = int(m.offsets.size()) - 1;
      uint64_t fieldOff = m.offsets[last];
      if (fieldOff < k0 || (fieldOff - k0) * 8 + m.bitOffset + m.bits > w || !pointerIs(b, m, last))
        continue;
      parts.push_back({int(k), unsigned((fieldOff - k0) * 8 + m.bitOffset), m.bits});
    }
    return parts;
  };
  // At least one operand must be read in a form the classifier recognizes
  // (then it works on this code; the vulnerable code may never read the
  // other one, e.g. the capacity it forgot to check). If none is, a guard
  // that seems missing may just be in a shape it does not know: not
  // checked, rather than called missing.
  {
    std::vector<bool> seen(matchers.size(), false);
    for (size_t k = 0; k < matchers.size(); ++k)
      if (!matchers[k].field && !matchers[k].base.use_empty())
        seen[k] = true;
    fn.walk([&](mlir::Operation *op) {
      if (!mlir::isa<mach::LoadOp, mach::SliceOp>(op))
        return;
      for (const mba::LeafPart &p : classify(op->getResult(0)))
        if (p.input >= 0 && size_t(p.input) < seen.size())
          seen[p.input] = true;
    });
    res.paramUsed = llvm::any_of(seen, [](bool b) { return b; });
  }
  auto [cw, csigned] = usualConversion({lside.width, lside.isSigned}, {rside.width, rside.isSigned});
  mba::GuardRelation rel;
  rel.width = cw;
  rel.lhs = lside;
  rel.rhs = rside;
  StringRef op = g.op;
  using K = mba::InputPredicate;
  rel.kind = op == ">"    ? (csigned ? K::SGT : K::UGT)
             : op == ">=" ? (csigned ? K::SGE : K::UGE)
             : op == "<"  ? (csigned ? K::SLT : K::ULT)
             : op == "<=" ? (csigned ? K::SLE : K::ULE)
             : op == "!=" ? K::NE
                          : K::EQ;
  // Blocks that only finish the function: a return, or no stores and calls
  // and only such successors.
  llvm::DenseMap<mlir::Block *, bool> pureExit;
  for (bool changed = true; changed;) {
    changed = false;
    for (mlir::Block &b : fn.getBody()) {
      if (pureExit.lookup(&b))
        continue;
      bool side = false;
      for (mlir::Operation &op : b)
        side |= mlir::isa<mach::StoreOp, mach::CallOp>(op);
      mlir::Operation *t = b.getTerminator();
      bool ok = mlir::isa<mlir::func::ReturnOp>(t) && !side;
      if (!ok && !side && t->getNumSuccessors()) {
        ok = true;
        for (mlir::Block *succ : t->getSuccessors())
          ok &= pureExit.lookup(succ);
      }
      if (ok) {
        pureExit[&b] = true;
        changed = true;
      }
    }
  }
  auto reach = [](mlir::Block *from) {
    llvm::DenseSet<mlir::Block *> seen;
    SmallVector<mlir::Block *> work{from};
    while (!work.empty()) {
      mlir::Block *b = work.pop_back_val();
      if (!seen.insert(b).second)
        continue;
      for (mlir::Block *s : b->getTerminator()->getSuccessors())
        work.push_back(s);
    }
    return seen;
  };
  // An address computed from the stack pointer (the sp state value, a
  // block argument at its index in every block, plus or minus constants).
  std::function<bool(mlir::Value, unsigned)> onStack = [&](mlir::Value v, unsigned depth) {
    if (depth > 16)
      return false;
    if (auto ba = mlir::dyn_cast<mlir::BlockArgument>(v))
      return ba.getArgNumber() == arch->spIdx;
    mlir::Operation *d = v.getDefiningOp();
    if (!d || !mlir::isa<mlir::arith::AddIOp, mlir::arith::SubIOp>(d))
      return false;
    for (mlir::Value o : d->getOperands())
      if (!matchPattern(o, mlir::m_Constant()) && onStack(o, depth + 1))
        return true;
    return false;
  };
  auto exitsOnly = [&](mlir::Block *guarded, mlir::Block *other) {
    if (guarded == other)
      return false;
    llvm::DenseSet<mlir::Block *> otherSide = reach(other);
    llvm::DenseSet<mlir::Block *> seen;
    SmallVector<mlir::Block *> work{guarded};
    bool exits = false;
    while (!work.empty()) {
      mlir::Block *b = work.pop_back_val();
      if (!seen.insert(b).second)
        continue;
      if (pureExit.lookup(b) || mlir::isa<mlir::func::ReturnOp>(b->getTerminator())) {
        exits = true;
        if (pureExit.lookup(b))
          continue;
      }
      if (otherSide.count(b))
        return false; // rejoins the main path
      if (mlir::isa<mach::JumpIndirectOp>(b->getTerminator()))
        return false;
      // An exit does no work: no stores (the copy the guard prevents) and
      // no loops; a call (reporting the error) is fine, and so are stores
      // to the stack (a call's return address, spills).
      for (mlir::Operation &op : *b)
        if (auto st = mlir::dyn_cast<mach::StoreOp>(op); st && !onStack(st.getAddr(), 0))
          return false;
      for (mlir::Block *s : b->getTerminator()->getSuccessors()) {
        if (seen.count(s) && !pureExit.lookup(s))
          return false; // a back edge: a loop
        work.push_back(s);
      }
    }
    return exits;
  };
  fn.walk([&](mlir::cf::CondBranchOp br) {
    if (res.at)
      return;
    mba::PathValue v = mba::conditionUnderRelation(br.getCondition(), inputs, classify, rel);
    mlir::Block *guarded = v == mba::PathValue::True    ? br.getTrueDest()
                           : v == mba::PathValue::False ? br.getFalseDest()
                                                        : nullptr;
    if (!guarded)
      return;
    mlir::Block *other = guarded == br.getTrueDest() ? br.getFalseDest() : br.getTrueDest();
    if (exitsOnly(guarded, other))
      res.at = addressOfLoc(br.getLoc()).value_or(0);
  });
  return res;
}
} // namespace

std::string service::matchCve(Session &s, const CveAdvisory &adv,
                              const std::vector<PatchHunk> &hunks,
                              const std::atomic<bool> *cancel, json::Object *out,
                              const CvePackageHint &hint) {
  std::string text;
  raw_string_ostream os(text);
  auto hex = [](uint64_t v) { return "0x" + utohexstr(v, true); };
  os << adv.id;
  if (!adv.aliases.empty())
    os << " (" << join(adv.aliases, ", ") << ")";
  os << ": " << (adv.summary.empty() ? StringRef(adv.details).take_front(200) : StringRef(adv.summary)) << "\n";
  std::vector<std::string> fixedVersions;
  for (const auto &aff : adv.affected) {
    os << "  affected: " << (aff.package.empty() ? "?" : aff.package);
    if (!aff.ecosystem.empty())
      os << " (" << aff.ecosystem << ")";
    if (!aff.fixed.empty())
      os << ", fixed in " << join(aff.fixed, ", ");
    os << "\n";
    // Upstream versions only: a distribution's ("Debian:12", "Ubuntu:...",
    // "Alpine:v3.18") are its package versions, for the package check.
    bool distribution = StringRef(aff.ecosystem).contains(':') ||
                        llvm::is_contained({"Debian", "Ubuntu", "Alpine", "Red Hat", "Rocky Linux",
                                            "AlmaLinux", "SUSE", "openSUSE", "Mageia", "Photon OS",
                                            "Wolfi", "Chainguard"},
                                           aff.ecosystem);
    if (!distribution)
      for (const std::string &f : aff.fixed)
        if (looksLikeVersion(f))
          fixedVersions.push_back(f);
  }

  std::vector<StringRefInfo> strs = s.strings();
  json::Array evidenceVersions;
  // Where a string literal is: the string scanner's runs can start earlier
  // (printable bytes before it, e.g. a constant), so the literal is found
  // inside a run and its own address taken (ASCII runs).
  auto stringAddresses = [&](const std::string &lit) {
    std::vector<uint64_t> at;
    for (const StringRefInfo &si : strs) {
      if (si.wide)
        continue;
      size_t p = si.text.find(lit);
      if (p != std::string::npos && p + lit.size() == si.text.size())
        at.push_back(si.addr + p); // the literal ends where the run ends (its NUL)
    }
    return at;
  };

  // 1. The package in the binary: its name next to version numbers.
  os << "\nlibrary:\n";
  bool versionVulnerable = false, versionFixed = false;
  std::set<std::string> names;
  for (const auto &aff : adv.affected) {
    StringRef n = aff.package;
    n = n.rsplit('/').second.empty() ? n : n.rsplit('/').second;
    n = n.rsplit(':').second.empty() ? n : n.rsplit(':').second;
    if (n.size() >= 3)
      names.insert(n.lower());
  }
  unsigned shown = 0;
  for (const StringRefInfo &si : strs) {
    std::string low = StringRef(si.text).lower();
    bool hit = llvm::any_of(names, [&](const std::string &n) { return StringRef(low).contains(n); });
    if (!hit)
      continue;
    std::vector<std::string> vs = versionsIn(si.text);
    if (vs.empty())
      continue;
    std::string verdict;
    for (const std::string &v : vs)
      for (const std::string &fx : fixedVersions) {
        // Only versions of the same series compare (1.2.x against 1.2.y).
        if (StringRef(v).split('.').first != StringRef(fx).split('.').first)
          continue;
        if (compareVersions(v, fx) < 0) {
          verdict = "below the fixed " + fx;
          versionVulnerable = true;
        } else {
          verdict = "at or above the fixed " + fx;
          versionFixed = true;
        }
      }
    if (shown++ < 6) {
      os << "  " << hex(si.addr) << "  \"" << StringRef(si.text).take_front(100) << "\""
         << (verdict.empty() ? "" : "  -> " + verdict) << "\n";
      evidenceVersions.push_back(json::Object{{"addr", hex(si.addr)}, {"text", si.text},
                                              {"verdict", verdict}});
    }
  }
  if (!shown)
    os << "  no version string of " << (names.empty() ? std::string("the package") : join(names, "/"))
       << " found\n";

  // 1b. The binary's package: its distribution's fixed version decides
  // (distributions backport fixes without changing the upstream version).
  std::string distroVerdict;
  json::Object jPackage;
  {
    std::optional<InstalledPackage> pk;
    if (!hint.version.empty()) {
      InstalledPackage g;
      g.manager = "given";
      g.package = g.source = hint.package;
      g.version = hint.version;
      StringRef eco = hint.ecosystem;
      g.distro = eco.split(':').first.lower();
      g.distroVersion = eco.split(':').second.split(':').first.str();
      pk = g;
    } else {
      pk = installedPackage(s.path());
    }
    os << "\npackage:\n";
    if (!pk) {
      os << "  not from an installed package (give package, package_version and ecosystem to "
            "use a distribution's fix data)\n";
    } else {
      os << "  " << pk->package;
      if (pk->source != pk->package)
        os << " (source " << pk->source << ")";
      os << " " << pk->version << " from " << pk->manager;
      if (!pk->distro.empty())
        os << ", " << pk->distro << " " << pk->distroVersion;
      os << "\n";
      jPackage = json::Object{{"manager", pk->manager}, {"package", pk->package},
                              {"source", pk->source}, {"version", pk->version},
                              {"distro", pk->distro + " " + pk->distroVersion}};
      // OSV ecosystems: "Debian:12", "Ubuntu:22.04:LTS", "Rocky Linux:9", ...
      static const char *kRpmDistros[] = {"red hat", "rhel", "rocky", "almalinux", "fedora",
                                          "centos", "opensuse", "suse", "sles", "mageia",
                                          "openeuler", "amazon"};
      bool rpmFamily = pk->manager == "rpm" ||
                       llvm::any_of(kRpmDistros, [&](const char *d) {
                         return StringRef(pk->distro).starts_with(d);
                       });
      auto ecoMatches = [&](StringRef eco) {
        std::string e = eco.lower(), d = pk->distro;
        if (d.empty())
          return false;
        StringRef name = StringRef(e).split(':').first;
        std::string dn = d == "rhel" ? "red hat" : d == "rocky" ? "rocky linux" : d;
        if (!StringRef(name).starts_with(dn))
          return false;
        std::string major = StringRef(pk->distroVersion).split('.').first.lower();
        return pk->distroVersion.empty() || StringRef(e).contains(":" + major);
      };
      bool matched = false;
      for (const auto &aff : adv.affected) {
        if (!ecoMatches(aff.ecosystem))
          continue;
        if (aff.package != pk->source && aff.package != pk->package)
          continue;
        matched = true;
        auto cmp = [&](StringRef a, StringRef b) {
          return rpmFamily ? compareRpmVersions(a, b) : compareDebianVersions(a, b);
        };
        std::string v;
        if (llvm::is_contained(aff.versions, pk->version)) {
          v = "vulnerable";
          os << "  " << aff.ecosystem << ": " << pk->version << " is listed as affected\n";
        } else if (!aff.fixed.empty()) {
          bool fixed = false;
          for (const std::string &fx : aff.fixed)
            fixed |= cmp(pk->version, fx) >= 0;
          v = fixed ? "patched" : "vulnerable";
          os << "  " << aff.ecosystem << ": fixed in " << join(aff.fixed, ", ") << " -> "
             << pk->version << (fixed ? " has the fix" : " is older") << "\n";
        } else {
          v = "vulnerable";
          os << "  " << aff.ecosystem << ": affected, no fixed version\n";
        }
        distroVerdict = v;
      }
      if (!matched)
        os << "  the advisory has no entry for " << pk->source << " on "
           << (pk->distro.empty() ? std::string("this distribution") : pk->distro + " " + pk->distroVersion)
           << "\n";
      jPackage["verdict"] = distroVerdict;
    }
  }

  // 2. Each changed function: where it is, what its lifted code contains.
  json::Array jHunks;
  unsigned patched = 0, vulnerable = 0, sure = 0, examined = 0;
  std::set<std::pair<std::string, uint64_t>> done;
  for (const PatchHunk &h : hunks) {
    if (cancel && cancel->load())
      break;
    Fingerprints fp = fingerprints(h);
    os << "\n" << h.file << ": " << (h.function.empty() ? "(no function in the hunk header)" : h.function) << "\n";
    auto list = [&](const char *what, const auto &set) {
      if (set.empty())
        return;
      os << "  " << what << ":";
      unsigned n = 0;
      for (const auto &x : set) {
        if (n++ == 8) {
          os << " ...";
          break;
        }
        if constexpr (std::is_same_v<std::decay_t<decltype(x)>, std::string>)
          os << " \"" << StringRef(x).take_front(40) << "\"";
        else
          os << " " << x;
      }
      os << "\n";
    };
    list("fix adds constants", fp.fixConsts);
    list("fix removes constants", fp.vulnConsts);
    list("fix adds strings", fp.fixStrings);
    list("fix removes strings", fp.vulnStrings);
    list("fix adds calls", fp.fixCalls);
    list("fix removes calls", fp.vulnCalls);
    // The fix's guards, resolved for this binary: parameters to argument
    // registers, fields to load chains (offsets from DWARF).
    std::vector<std::string> regs = argumentRegisters(s.defaultAbi());
    struct Resolved {
      FixGuard g;
      ResolvedExpr le, re;
      std::string layout; // the field layout it assumes (for the report)
      bool inferred = false; // the layout is inferred from the function's loads
      bool infer = false;    // some field needs inference (expanded per function)
    };
    std::vector<Resolved> resolvedGuards;
    for (const FixGuard &g : fixGuards(h)) {
      std::string why;
      // An operand's candidates: one, or one per layout a field may have
      // (computed from source with #if blocks). Fields: DWARF first, else
      // the layout computed from the fix commit's source (or source_dir).
      auto layoutsOf = [&](const GuardOperand &o) {
        std::vector<FieldLayout> layouts;
        std::string dwarfWhy;
        if (auto fl = fieldLayout(s.path(), h.function, unsigned(o.param), o.paramType, o.path, dwarfWhy))
          layouts.push_back(*fl);
        if (layouts.empty() && (!hint.sourceDir.empty() || !h.fixUrl.empty())) {
          std::string srcWhy;
          layouts = sourceFieldLayouts(sourceProviderFor(h.fixUrl, hint.sourceDir), h.file, o.paramType,
                                       o.path, dataModelFor(*s.image()), srcWhy);
          if (layouts.empty())
            why = o.text + ": " + dwarfWhy + "; from the source: " + srcWhy;
        } else if (layouts.empty()) {
          why = o.text + ": " + dwarfWhy + "; no source to compute it from (give source_dir)";
        }
        return layouts;
      };
      auto resolve = [&](const GuardOperand &o) -> std::vector<ResolvedOperand> {
        ResolvedOperand r;
        if (o.kind == GuardOperand::Const) {
          r.isConst = true;
          r.value = o.value;
          r.desc = o.text;
          return {r};
        }
        if (o.kind == GuardOperand::SizeofType) {
          // sizeof a basic type, from the target's data model
          DataModel dm = dataModelFor(*s.image());
          StringRef t = StringRef(o.paramType).trim();
          uint64_t sz = t.contains('*') ? dm.pointer
                        : t == "char" || t == "unsigned char" || t == "signed char" ? 1
                        : t == "short" || t == "unsigned short" ? 2
                        : t == "int" || t == "unsigned" || t == "unsigned int" || t == "float" ? 4
                        : t == "long" || t == "unsigned long" ? dm.long_
                        : t == "long long" || t == "unsigned long long" || t == "double" ? 8
                        : t == "size_t" || t == "ssize_t" || t == "uintptr_t" || t == "intptr_t" ? dm.pointer
                                                                                             : 0;
          if (auto it = intType(t); !sz && it)
            sz = it->first / 8;
          if (!sz) {
            why = "unknown size: " + o.text;
            return {};
          }
          r.isConst = true;
          r.value = sz;
          r.desc = o.text + " = " + std::to_string(sz);
          return {r};
        }
        if (o.param < 0 || size_t(o.param) >= regs.size()) {
          why = "parameter " + std::to_string(o.param + 1) + " is not in a register under " +
                std::string(s.defaultAbi());
          return {};
        }
        r.reg = regs[o.param];
        if (o.kind == GuardOperand::Param) {
          auto it = intType(o.paramType);
          if (!it) {
            why = "unknown type '" + o.paramType + "'";
            return {};
          }
          r.cWidth = it->first, r.isSigned = it->second;
          r.desc = o.text + " = parameter " + std::to_string(o.param + 1) + " (" + r.reg + ", " +
                   o.paramType + ")";
          return {r};
        }
        std::vector<ResolvedOperand> out;
        std::vector<FieldLayout> layouts = layoutsOf(o);
        if (layouts.empty() && o.kind == GuardOperand::Field) {
          // No layout: inferred per function from its loads.
          ResolvedOperand f = r;
          unsigned depth = 0;
          for (const PathStep &st : o.path)
            depth += st.arrow;
          f.inferDepth = depth;
          f.text = o.text;
          f.desc = o.text + ": layout inferred from the function's loads through " + f.reg + " (" + why + ")";
          why.clear();
          return {f};
        }
        for (const FieldLayout &fl : layouts) {
          std::string chain;
          for (size_t k = 0; k < fl.offsets.size(); ++k)
            chain += (k ? " -> +" : "+") + ("0x" + utohexstr(fl.offsets[k], true));
          if (o.kind == GuardOperand::SizeofField) {
            if (!fl.totalBytes)
              continue;
            ResolvedOperand c;
            c.isConst = true;
            c.value = fl.totalBytes;
            c.assumed = fl.assumed;
            c.desc = o.text + " = " + std::to_string(fl.totalBytes) + " (" + fl.source + ")";
            out.push_back(std::move(c));
            continue;
          }
          if (!fl.bytes)
            continue; // an aggregate: not a value
          ResolvedOperand f = r;
          f.offsets = fl.offsets;
          f.loadBits = fl.bits ? fl.bits : fl.bytes * 8;
          f.bitOffset = fl.bits ? fl.bitOffset : 0;
          f.cWidth = f.loadBits;
          f.isSigned = fl.isSigned;
          f.assumed = fl.assumed;
          std::string what = fl.bits ? fl.type + ":" + std::to_string(fl.bits) + " bitfield at bit " +
                                           std::to_string(fl.bitOffset)
                                     : fl.type + ", " + std::to_string(fl.bytes) + " bytes";
          f.desc = o.text + " at " + chain + " from parameter " + std::to_string(o.param + 1) + " (" +
                   f.reg + "; " + what + ", " + fl.source + ")";
          out.push_back(std::move(f));
        }
        if (out.empty() && why.empty())
          why = o.text + ": no usable layout";
        return out;
      };
      // A side's candidates: one per combination of its terms' candidates
      // (fields of one struct from one choice of its #if blocks).
      auto consistent = [](const ResolvedExpr &e, const ResolvedOperand &o) {
        if (o.assumed.empty())
          return true;
        for (const auto &t : e.terms)
          if (!t.first.assumed.empty() && t.first.assumed != o.assumed)
            return false;
        return true;
      };
      auto resolveExpr = [&](const GuardExpr &e, std::vector<ResolvedExpr> &out) {
        ResolvedExpr base;
        base.constant = e.constant;
        out = {base};
        for (const auto &[op, k] : e.terms) {
          std::vector<ResolvedOperand> cs = resolve(op);
          if (cs.empty())
            return false;
          std::vector<ResolvedExpr> next;
          for (const ResolvedExpr &x : out)
            for (const ResolvedOperand &c : cs)
              if (consistent(x, c) && next.size() < 16) {
                ResolvedExpr y = x;
                y.terms.push_back({c, k});
                next.push_back(std::move(y));
              }
          out = std::move(next);
          if (out.empty())
            return false;
        }
        return true;
      };
      std::vector<ResolvedExpr> ls, rs;
      bool ok = resolveExpr(g.lhs, ls) && resolveExpr(g.rhs, rs);
      os << "  fix adds guard: " << g.text << " -> exit";
      if (ok) {
        os << "\n";
        std::set<std::string> shown;
        for (const auto *side : {&ls, &rs})
          for (const ResolvedExpr &e : *side)
            for (const auto &t : e.terms)
              // operands (and resolved sizeofs, "sizeof(b->name) = 32")
              if (!t.first.desc.empty() &&
                  (!t.first.isConst || t.first.desc.find(" = ") != std::string::npos) &&
                  shown.insert(t.first.desc).second)
                os << "    " << t.first.desc << "\n";
        for (const ResolvedExpr &l : ls)
          for (const ResolvedExpr &r : rs) {
            bool same = true;
            for (const auto &t : r.terms)
              same &= consistent(l, t.first);
            if (!same || resolvedGuards.size() >= 16)
              continue;
            std::string layout;
            for (const auto *e : {&l, &r})
              for (const auto &t : e->terms)
                if (!t.first.offsets.empty() && layout.empty())
                  layout = t.first.desc;
            bool infer = false;
            for (const auto *e : {&l, &r})
              for (const auto &t : e->terms)
                infer |= t.first.inferDepth > 0;
            resolvedGuards.push_back({g, l, r, layout, false, infer});
          }
      } else {
        os << " (not checked: " << why << ")\n";
      }
    }

    // Where: the symbol, else functions referencing the hunk's strings.
    std::map<uint64_t, std::string> cands; // address -> how found
    if (!h.function.empty())
      if (auto a = s.addressOf(h.function); a && s.functionContaining(*a) == *a)
        cands[*a] = "symbol " + h.function;
    if (cands.empty()) {
      std::map<uint64_t, unsigned> votes;
      for (const std::string &lit : fp.strings)
        for (uint64_t at : stringAddresses(lit))
          for (const Xref &x : s.xrefsTo(at))
            if (auto f = s.functionContaining(x.from))
              ++votes[*f];
      std::vector<std::pair<unsigned, uint64_t>> ranked;
      for (auto [f, n] : votes)
        ranked.push_back({n, f});
      std::sort(ranked.rbegin(), ranked.rend());
      for (size_t i = 0; i < ranked.size() && i < 3; ++i)
        cands[ranked[i].second] = formatv("references {0} of the hunk's strings", ranked[i].first).str();
      // A small function using the strings is often an error helper (or a
      // copy the compiler specialized for one call site); the checks the
      // fix adds are in its callers.
      std::map<uint64_t, std::string> callers;
      std::vector<FunctionInfo> all = s.functions();
      for (const auto &cand : cands) {
        uint64_t f = cand.first;
        auto fi = llvm::find_if(all, [&](const FunctionInfo &x) { return x.addr == f; });
        if (fi == all.end() || fi->instructions >= 40)
          continue;
        for (const Xref &x : s.xrefsTo(f))
          if (x.kind != XrefKind::Data && callers.size() < 3)
            if (auto c = s.functionContaining(x.from); c && !cands.count(*c))
              callers[*c] = "calls " + s.displayName(f) + ", which uses the hunk's strings";
      }
      cands.insert(callers.begin(), callers.end());
    }
    json::Object jh{{"file", h.file}, {"function", h.function}};
    {
      json::Array added, removed, context;
      for (const auto &l : h.added)
        added.push_back(l);
      for (const auto &l : h.removed)
        removed.push_back(l);
      for (const auto &l : h.context)
        context.push_back(l);
      jh["added"] = std::move(added);
      jh["removed"] = std::move(removed);
      jh["context"] = std::move(context);
      json::Array ordered;
      for (const auto &l : h.lines)
        ordered.push_back(l);
      jh["lines"] = std::move(ordered);
    }
    std::string hv = "unknown";
    if (cands.empty()) {
      os << "  not found in the binary (no symbol; none of its strings is referenced)\n";
    }
    json::Array jc;
    for (const auto &[addr, how] : cands) {
      if (cancel && cancel->load())
        break;
      if (!done.insert({h.function + h.file, addr}).second)
        continue;
      ++examined;
      LiftRequest req;
      req.addr = addr;
      req.name = s.displayName(addr);
      req.abi = s.defaultAbi();
      req.resolve = true;
      req.wantLLVMOpt = true;
      req.returnRax = !req.abi.empty();
      req.cancel = cancel;
      Session *sp = &s;
      req.nameOf = [sp](uint64_t t) { return sp->nameAt(t); };
      // The fix's guards, checked on the lifted function itself.
      std::vector<std::pair<const Resolved *, GuardResult>> guardResults;
      std::deque<Resolved> inferredGuards; // concrete layouts tried per function
      if (!resolvedGuards.empty())
        req.inspectMach = [&](mlir::Operation *module) {
          for (const Resolved &rg : resolvedGuards) {
            if (!rg.infer) {
              guardResults.push_back({&rg, findGuard(module, rg.g, rg.le, rg.re)});
              continue;
            }
            // Fields without a layout: every assignment of distinct loads
            // the function makes to them (at most 64), unsigned and signed.
            std::vector<const ResolvedOperand *> keys;
            for (const auto *e : {&rg.le, &rg.re})
              for (const auto &t : e->terms)
                if (t.first.inferDepth &&
                    llvm::none_of(keys, [&](const ResolvedOperand *k) { return k->text == t.first.text; }))
                  keys.push_back(&t.first);
            std::vector<std::vector<std::pair<std::vector<uint64_t>, unsigned>>> cands;
            for (const ResolvedOperand *k : keys)
              cands.push_back(fieldLoads(module, k->reg, k->inferDepth));
            std::vector<size_t> pick(keys.size());
            size_t tried = 0;
            std::function<void(size_t)> assign = [&](size_t i) {
              if (tried >= 64)
                return;
              if (i == keys.size()) {
                for (bool sgn : {false, true}) {
                  Resolved c = rg;
                  c.infer = false;
                  c.inferred = true;
                  std::string layout;
                  for (auto *e : {&c.le, &c.re})
                    for (auto &t : e->terms) {
                      if (!t.first.inferDepth)
                        continue;
                      size_t ki = 0;
                      while (keys[ki]->text != t.first.text)
                        ++ki;
                      const auto &[chain, w] = cands[ki][pick[ki]];
                      t.first.inferDepth = 0;
                      t.first.offsets = chain;
                      t.first.loadBits = t.first.cWidth = w;
                      t.first.isSigned = sgn;
                    }
                  for (size_t ki = 0; ki < keys.size(); ++ki) {
                    const auto &[chain, w] = cands[ki][pick[ki]];
                    std::string ch;
                    for (size_t j = 0; j < chain.size(); ++j)
                      ch += (j ? " -> +" : "+") + ("0x" + utohexstr(chain[j], true));
                    layout += (ki ? ", " : "") + keys[ki]->text + " at " + ch + " (" + (sgn ? "int" : "uint") +
                              std::to_string(w) + ")";
                  }
                  c.layout = layout;
                  inferredGuards.push_back(std::move(c));
                  guardResults.push_back({&inferredGuards.back(),
                                          findGuard(module, rg.g, inferredGuards.back().le,
                                                    inferredGuards.back().re)});
                }
                ++tried;
                return;
              }
              for (size_t j = 0; j < cands[i].size(); ++j) {
                bool clash = false; // distinct fields of one struct: distinct loads
                for (size_t q = 0; q < i; ++q)
                  clash |= keys[q]->reg == keys[i]->reg && cands[q][pick[q]].first == cands[i][j].first;
                if (clash)
                  continue;
                pick[i] = j;
                assign(i + 1);
              }
            };
            assign(0);
            if (!tried) { // the function reads no candidate: not checked
              inferredGuards.push_back(rg);
              inferredGuards.back().inferred = true;
              guardResults.push_back({&inferredGuards.back(), GuardResult()});
            }
          }
        };
      LiftResult r = runLift(*s.image(), req);
      os << "  " << hex(addr) << " " << s.displayName(addr) << " (" << how << ")";
      if (!r.ok) {
        os << ": lift failed: " << r.error << "\n";
        continue;
      }
      LiftedFacts facts = factsOf(r.llvmOpt.text);
      std::vector<std::string> fixHits, vulnHits;
      auto constHit = [&](int64_t v) -> std::string {
        if (facts.consts.count(v))
          return std::to_string(v);
        if (facts.consts.count(v - 1) || facts.consts.count(v + 1))
          return "~" + std::to_string(v); // a comparison off by one
        return "";
      };
      for (int64_t v : fp.fixConsts)
        if (auto h2 = constHit(v); !h2.empty())
          fixHits.push_back("constant " + h2);
      for (int64_t v : fp.vulnConsts)
        if (auto h2 = constHit(v); !h2.empty())
          vulnHits.push_back("constant " + h2);
      auto hasString = [&](const std::string &x) { return !stringAddresses(x).empty(); };
      for (const std::string &x : fp.fixStrings)
        if (hasString(x))
          fixHits.push_back("string \"" + StringRef(x).take_front(40).str() + "\"");
      for (const std::string &x : fp.vulnStrings)
        if (hasString(x))
          vulnHits.push_back("string \"" + StringRef(x).take_front(40).str() + "\"");
      for (const std::string &x : fp.fixCalls)
        if (facts.calls.count(x))
          fixHits.push_back("call " + x);
      for (const std::string &x : fp.vulnCalls)
        if (facts.calls.count(x))
          vulnHits.push_back("call " + x);
      // Guards: proven present is evidence of the fix; missing counts only
      // where the function was found by its own symbol (else the parameter
      // registers may belong to a caller with the code inlined).
      std::vector<std::string> missing, unchecked;
      bool bySymbol = StringRef(how).starts_with("symbol");
      bool guardPresent = false, guardLikely = false, missingSure = false, missingLikely = false;
      // One guard may have several candidate layouts: present if proven
      // under one of them, missing only if missing under all.
      std::map<std::string, std::vector<std::pair<const Resolved *, GuardResult>>> byGuard;
      for (const auto &[rg, gr] : guardResults)
        byGuard[rg->g.text].push_back({rg, gr});
      for (const auto &[text, results] : byGuard) {
        std::string desc = "guard `" + text + "`";
        const std::pair<const Resolved *, GuardResult> *hit = nullptr;
        // A candidate layout whose operands the binary never reads is not
        // the one it was built with: it drops out.
        bool anyRecognized = false;
        for (const auto &rr : results) {
          if (rr.second.at && !hit)
            hit = &rr;
          anyRecognized |= rr.second.paramUsed;
        }
        bool allRecognized = anyRecognized;
        bool inferred = !results.empty() && results.front().first->inferred;
        if (inferred) {
          // A layout inferred from the loads: weaker evidence ("likely").
          size_t proven = 0;
          for (const auto &rr : results)
            proven += rr.second.at.has_value();
          if (hit) {
            fixHits.push_back(desc + ": a branch exits early for every such value, proven at " +
                              hex(*hit->second.at) + " under an inferred layout (" + hit->first->layout + ")" +
                              (proven > 1 ? "; " + std::to_string(proven) + " of " +
                                                std::to_string(results.size()) + " layouts tried prove it"
                                          : std::string()));
            guardLikely = true;
          } else if (bySymbol && anyRecognized && results.front().first->g.text.find("!=") == std::string::npos &&
                     results.front().first->g.op == "!=") {
            // `if (c->closed)`: the field may be a bitfield, which whole
            // loads cannot show.
            unchecked.push_back(desc + ": no layout, and a flag may be a bitfield the loads do not show");
          } else if (bySymbol && anyRecognized) {
            missing.push_back(desc + ": no branch exits for those values under any of the " +
                              std::to_string(results.size()) + " layouts the function's loads allow");
            missingLikely = true;
          } else if (bySymbol) {
            unchecked.push_back(desc + ": the function reads no field its layout could be inferred from");
          }
          continue;
        }
        if (hit) {
          std::string layout;
          if (results.size() > 1 && !hit->first->layout.empty())
            layout = " (with " + hit->first->layout + ")";
          fixHits.push_back(desc + ": a branch exits early for every such value, proven at " +
                            hex(*hit->second.at) + layout);
          guardPresent = true;
        } else if (bySymbol && allRecognized) {
          missing.push_back(desc + ": no branch exits for those values" +
                            (results.size() > 1 ? " (under any of its " + std::to_string(results.size()) +
                                                      " candidate layouts)"
                                                : std::string()));
          missingSure = true;
        } else if (bySymbol) {
          unchecked.push_back(desc + ": its operands are not read in a form recognized here");
        }
      }
      // A guard decided by Z3 outweighs fingerprints (constants one apart
      // match both versions of an off-by-one fix).
      std::string v;
      if (guardPresent)
        v = "patched";
      else if (missingSure)
        v = "vulnerable";
      else if (guardLikely && vulnHits.empty())
        v = "likely patched";
      else if (missingLikely && fixHits.empty())
        v = "likely vulnerable";
      else if (!fixHits.empty() && vulnHits.empty())
        v = "patched";
      else if (fixHits.empty() && !vulnHits.empty())
        v = "vulnerable";
      else if (!fixHits.empty())
        v = "unclear";
      else if (!fp.fixConsts.empty() || !fp.fixStrings.empty() || !fp.fixCalls.empty())
        v = "likely vulnerable";
      else
        v = "unknown";
      os << ": " << v << "\n";
      if (!fixHits.empty())
        os << "    fix fingerprints present: " << join(fixHits, ", ") << "\n";
      if (!vulnHits.empty())
        os << "    vulnerable fingerprints present: " << join(vulnHits, ", ") << "\n";
      if (!missing.empty())
        os << "    fix missing: " << join(missing, ", ") << "\n";
      if (!unchecked.empty())
        os << "    not checked: " << join(unchecked, ", ") << "\n";
      if (fixHits.empty() && vulnHits.empty() && missing.empty())
        os << "    none of the fingerprints is in its lifted code\n";
      if (v == "patched" || hv == "unknown" || hv == "likely vulnerable")
        hv = v;
      json::Array jf, jv;
      for (auto &x : fixHits)
        jf.push_back(x);
      for (auto &x : vulnHits)
        jv.push_back(x);
      // Where the evidence is, for the UI's markers: the instruction of
      // each IR line that has a fingerprint constant or call, each
      // instruction that loads a fingerprint string, and the function's
      // entry (the place the fix belongs).
      json::Array marks;
      std::set<std::tuple<uint64_t, std::string, std::string>> seen;
      auto mark = [&](uint64_t at, StringRef side, std::string what) {
        if (at && seen.insert({at, side.str(), what}).second)
          marks.push_back(json::Object{{"addr", hex(at)}, {"side", side}, {"what", what}});
      };
      mark(addr, "site", "the fix changes " + (h.function.empty() ? std::string("this code") : h.function));
      {
        SmallVector<StringRef> irLines;
        StringRef(r.llvmOpt.text).split(irLines, '\n');
        for (size_t li = 0; li < irLines.size() && li < r.llvmOpt.lineAddrs.size(); ++li) {
          uint64_t at = r.llvmOpt.lineAddrs[li];
          if (!at)
            continue;
          LiftedFacts lf = factsOf(irLines[li]);
          auto near = [&](int64_t v) {
            return lf.consts.count(v) || lf.consts.count(v - 1) || lf.consts.count(v + 1);
          };
          for (int64_t v : fp.fixConsts)
            if (near(v))
              mark(at, "fix", "constant " + std::to_string(v) + " (added by the fix)");
          for (int64_t v : fp.vulnConsts)
            if (near(v))
              mark(at, "vulnerable", "constant " + std::to_string(v) + " (removed by the fix)");
          for (const std::string &c : fp.fixCalls)
            if (lf.calls.count(c))
              mark(at, "fix", "call " + c + " (added by the fix)");
          for (const std::string &c : fp.vulnCalls)
            if (lf.calls.count(c))
              mark(at, "vulnerable", "call " + c + " (removed by the fix)");
        }
      }
      auto markStrings = [&](const std::set<std::string> &set, StringRef side, StringRef why) {
        for (const std::string &lit : set)
          for (uint64_t at : stringAddresses(lit))
            for (const Xref &x : s.xrefsTo(at))
              mark(x.from, side, "string \"" + StringRef(lit).take_front(40).str() + "\" (" + why.str() + ")");
      };
      for (const auto &[rg, gr] : guardResults)
        if (gr.at && *gr.at)
          mark(*gr.at, "fix", "guard `" + rg->g.text + "`: exits early for every such value (proven by Z3" +
                                  (rg->inferred ? ", under an inferred layout: " + rg->layout : std::string()) + ")");
      markStrings(fp.fixStrings, "fix", "added by the fix");
      markStrings(fp.vulnStrings, "vulnerable", "removed by the fix");
      jc.push_back(json::Object{{"addr", hex(addr)}, {"name", s.displayName(addr)},
                                {"found", how}, {"verdict", v},
                                {"fix", std::move(jf)}, {"vulnerable", std::move(jv)},
                                {"marks", std::move(marks)}});
    }
    patched += hv == "patched" || hv == "likely patched";
    vulnerable += hv == "vulnerable" || hv == "likely vulnerable";
    sure += hv == "patched" || hv == "vulnerable";
    jh["verdict"] = hv;
    jh["candidates"] = std::move(jc);
    jHunks.push_back(std::move(jh));
  }

  std::string overall;
  std::string code = patched && !vulnerable ? "patched"
                     : vulnerable && !patched ? "vulnerable"
                     : patched && vulnerable  ? "unclear"
                                              : "";
  if (!code.empty() && !distroVerdict.empty() && code != distroVerdict && code != "unclear")
    overall = "unclear (the code says " + code + ", the distribution's package data " + distroVerdict + ")";
  else if (!code.empty())
    overall = (sure || code == "unclear" ? "" : "likely ") + code;
  else if (!distroVerdict.empty())
    overall = distroVerdict + " by the distribution's package data";
  else if (versionVulnerable && !versionFixed)
    overall = "vulnerable by version (no code evidence)";
  else if (versionFixed && !versionVulnerable)
    overall = "patched by version (no code evidence)";
  else
    overall = "unknown";
  os << "\nverdict: " << overall;
  if (hunks.empty())
    os << " (no fix diff)";
  os << "\n; " << examined << " function(s) lifted; version strings are evidence, "
        "not proof (distributions backport fixes)\n";
  if (out) {
    (*out)["id"] = adv.id;
    (*out)["summary"] = adv.summary;
    (*out)["verdict"] = overall;
    (*out)["versions"] = std::move(evidenceVersions);
    (*out)["package"] = std::move(jPackage);
    (*out)["hunks"] = std::move(jHunks);
  }
  return text;
}
