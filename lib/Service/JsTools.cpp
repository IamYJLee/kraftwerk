//===- JsTools.cpp - Agent tools for JavaScript sessions ------------------===//

#include "kraftwerk/Service/JsTools.h"
#include "kraftwerk/JS/Semantics.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"

#include <algorithm>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::service;
using namespace kraftwerk::js;

namespace {

struct JsTool {
  std::string name, description;
  json::Value parameters;
  std::function<std::string(JsToolContext &, const json::Object &)> run;
};

struct Err {
  std::string message;
};

json::Object prop(StringRef type, StringRef desc) { return json::Object{{"type", type}, {"description", desc}}; }

json::Value schema(std::initializer_list<std::pair<const char *, json::Object>> list,
                   std::vector<std::string> required) {
  json::Object props;
  for (auto &[k, v] : list)
    props[k] = json::Object(v);
  json::Array req;
  for (auto &r : required)
    req.push_back(r);
  return json::Object{{"type", "object"}, {"properties", std::move(props)}, {"required", std::move(req)}};
}

std::string argStr(const json::Object &a, StringRef k, StringRef def = "") {
  if (auto s = a.getString(k))
    return s->str();
  return def.str();
}
int64_t argInt(const json::Object &a, StringRef k, int64_t def) {
  if (auto i = a.getInteger(k))
    return *i;
  return def;
}

/// Lines [from, to] (1-based) of the view, numbered.
std::string viewLines(const PrintResult &v, unsigned from, unsigned to) {
  std::string out;
  unsigned line = 1;
  size_t pos = 0;
  while (pos <= v.text.size() && line <= to) {
    size_t nl = v.text.find('\n', pos);
    if (nl == std::string::npos)
      nl = v.text.size();
    if (line >= from)
      out += formatv("{0,6}  ", line).str() + v.text.substr(pos, nl - pos) + "\n";
    if (nl >= v.text.size())
      break;
    pos = nl + 1;
    ++line;
  }
  return out;
}

unsigned lineCount(const PrintResult &v) { return unsigned(std::count(v.text.begin(), v.text.end(), '\n')); }

/// The function a name or "line N" means.
const JsSession::Function &findFunction(const std::vector<JsSession::Function> &fs, StringRef which) {
  unsigned line;
  if (which.consume_front("line ") && !which.trim().getAsInteger(10, line)) {
    const JsSession::Function *best = nullptr;
    for (const auto &f : fs)
      if (f.line <= line && (!best || f.line >= best->line))
        best = &f;
    if (best)
      return *best;
    throw Err{"no function at or before that line"};
  }
  std::vector<const JsSession::Function *> hits;
  for (const auto &f : fs)
    if (f.label == which)
      hits.push_back(&f);
  if (hits.size() == 1)
    return *hits[0];
  if (hits.empty())
    throw Err{"no function '" + which.str() + "' (list_functions shows them; or give \"line N\")"};
  std::string msg = "several functions are called '" + which.str() + "'; give \"line N\":";
  for (auto *h : hits)
    msg += formatv(" line {0}", h->line).str();
  throw Err{msg};
}

/// The last view line of a function (its closing line, by indentation).
unsigned functionEnd(const PrintResult &v, unsigned startLine) {
  SmallVector<StringRef, 0> lines;
  StringRef(v.text).split(lines, '\n');
  if (startLine == 0 || startLine > lines.size())
    return startLine;
  StringRef first = lines[startLine - 1];
  size_t indent = first.size() - first.ltrim().size();
  if (!first.rtrim().ends_with("{"))
    return startLine;
  for (size_t i = startLine; i < lines.size(); ++i) {
    StringRef l = lines[i];
    size_t ind = l.size() - l.ltrim().size();
    if (ind == indent && l.ltrim().starts_with("}"))
      return unsigned(i + 1);
  }
  return unsigned(lines.size());
}

const std::vector<JsTool> &jsTools() {
  static const std::vector<JsTool> t = [] {
    std::vector<JsTool> t;
    t.push_back({"view_code",
                 "The formatted JavaScript (with the names given so far), numbered lines. Give a function (name "
                 "from list_functions, or \"line N\" for the function around line N) or a line range.",
                 schema({{"function", prop("string", "function name or \"line N\"")},
                         {"from_line", prop("integer", "first line (default 1)")},
                         {"to_line", prop("integer", "last line (default from_line + 150)")},
                         {"deobfuscate", prop("boolean", "switch to deobfuscated (true) or original (false) view")}},
                        {}),
                 [](JsToolContext &c, const json::Object &a) {
                   if (auto d = a.getBoolean("deobfuscate"))
                     c.session.setDeobfuscated(*d);
                   auto v = c.session.view();
                   unsigned from, to;
                   if (auto fn = a.getString("function")) {
                     const auto &f = findFunction(c.session.functions(), *fn);
                     from = f.line;
                     to = std::min(functionEnd(*v, f.line), f.line + 400);
                   } else {
                     from = unsigned(std::max<int64_t>(argInt(a, "from_line", 1), 1));
                     to = unsigned(std::max<int64_t>(argInt(a, "to_line", from + 150), from));
                     to = std::min(to, from + 400);
                   }
                   if (c.emit)
                     c.emit("goto_line", json::Object{{"line", int64_t(from)}});
                   return viewLines(*v, from, to) +
                          formatv("; lines {0}..{1} of {2}\n", from, std::min(to, lineCount(*v)), lineCount(*v)).str();
                 }});
    t.push_back({"deobfuscate",
                 "Enable or disable the deobfuscated view (string arrays, proxy objects, unflattening, "
                 "self-defending/debug protection removal, eval unpacking, int32 MBA & opaque predicates, constant "
                 "folding) and report what changed.",
                 schema({{"enabled", prop("boolean", "true to switch to deobfuscated view, false for original")}}, {}),
                 [](JsToolContext &c, const json::Object &a) {
                   bool on = a.getBoolean("enabled").value_or(true);
                   c.session.setDeobfuscated(on);
                   auto v = c.session.view();
                   if (c.emit)
                     c.emit("annotate", json::Object{{"js", true}});
                   return std::string(on ? "deobfuscated view active: " : "original view active: ") +
                          c.session.deobfSummary() +
                          formatv("\n; {0} lines, {1} functions\n", lineCount(*v), c.session.functions().size()).str();
                 }});
    t.push_back({"list_functions", "Functions with the line they start on and their parameter count.",
                 schema({{"filter", prop("string", "substring of the name")},
                         {"limit", prop("integer", "at most this many, default 300")}},
                        {}),
                 [](JsToolContext &c, const json::Object &a) {
                   std::string f = argStr(a, "filter");
                   size_t limit = size_t(std::clamp<int64_t>(argInt(a, "limit", 300), 1, 5000));
                   std::string out;
                   size_t n = 0, total = 0;
                   for (const auto &fn : c.session.functions()) {
                     if (!f.empty() && !StringRef(fn.label).contains_insensitive(f))
                       continue;
                     ++total;
                     if (n++ < limit)
                       out += formatv("line {0,6}  {1} ({2} params)\n", fn.line, fn.label, fn.params).str();
                   }
                   return out + formatv("; {0} of {1} functions\n", std::min(n, limit), total).str();
                 }});
    t.push_back({"variables",
                 "The variables (parameters and locals) declared in a function, or the globals of the file: kind, "
                 "current name, declaration line, number of uses, and whether they can be renamed.",
                 schema({{"function", prop("string", "function name or \"line N\"; omit for top-level")}}, {}),
                 [](JsToolContext &c, const json::Object &a) {
                   auto v = c.session.view();
                   const Node *fnNode = nullptr;
                   if (auto fn = a.getString("function"))
                     fnNode = findFunction(c.session.functions(), *fn).node;
                   // the view line of each binding's declaration
                   std::map<const Node *, unsigned> declLine;
                   {
                     unsigned line = 1;
                     size_t pos = 0;
                     for (const auto &n : v->names) {
                       while (pos < n.offset) {
                         size_t nl = v->text.find('\n', pos);
                         if (nl == std::string::npos || nl >= n.offset)
                           break;
                         pos = nl + 1;
                         ++line;
                       }
                       declLine.emplace(n.ident, line);
                     }
                   }
                   std::string out;
                   for (const Binding &b : c.session.scopes().allBindings()) {
                     if (b.kind == Binding::Arguments)
                       continue;
                     const Scope *s = b.scope;
                     // the function a binding belongs to: its scope's function node
                     const Scope *fs = s;
                     while (fs && fs->kind != Scope::Function && fs->kind != Scope::Global &&
                            fs->kind != Scope::Module)
                       fs = fs->parent;
                     const Node *owner = fs && fs->kind == Scope::Function ? fs->node : nullptr;
                     if (owner != fnNode)
                       continue;
                     unsigned line = b.decls.empty() ? 0 : declLine[b.decls.front()];
                     std::string why = b.dynamic    ? "not renamable: reachable by name (eval/with)"
                                       : b.exported ? "not renamable: exported under this name"
                                                    : "";
                     out += formatv("{0,-16} {1,-24} line {2,6}  {3} uses{4}{5}\n", bindingKindName(b.kind),
                                    c.session.nameOf(&b), line, b.refs.size(), why.empty() ? "" : "  ", why)
                                .str();
                   }
                   return out.empty() ? "; no variables\n" : out;
                 }});
    t.push_back({"rename",
                 "Give variables meaningful names: each entry names the variable written as `name` on view line "
                 "`line` (its declaration or any use). Renaming is checked: a name that would clash with or "
                 "change what another identifier refers to is refused. Saved in the project; later views show "
                 "the names.",
                 schema({{"renames",
                          json::Object{{"type", "array"},
                                       {"description", "[{line, name, new_name}, ...]"},
                                       {"items", json::Object{{"type", "object"},
                                                              {"properties",
                                                               json::Object{{"line", prop("integer", "view line")},
                                                                            {"name", prop("string", "current name")},
                                                                            {"new_name", prop("string", "new name")}}},
                                                              {"required", json::Array{"line", "name", "new_name"}}}}}}},
                        {"renames"}),
                 [](JsToolContext &c, const json::Object &a) {
                   const json::Array *rs = a.getArray("renames");
                   if (!rs || rs->empty())
                     throw Err{"renames: give [{line, name, new_name}]"};
                   std::string out, errors;
                   for (const json::Value &rv : *rs) {
                     const json::Object *r = rv.getAsObject();
                     if (!r)
                       continue;
                     unsigned line = unsigned(argInt(*r, "line", 0));
                     std::string name = argStr(*r, "name"), to = argStr(*r, "new_name");
                     const Binding *b = c.session.bindingOnLine(line, name);
                     if (!b) {
                       errors += formatv("line {0}: no variable '{1}' there\n", line, name).str();
                       continue;
                     }
                     if (Error e = c.session.rename(b, to)) {
                       errors += formatv("line {0}: {1}: {2}\n", line, name, toString(std::move(e))).str();
                       continue;
                     }
                     out += name + " -> " + to + "\n";
                   }
                   if (!out.empty() && c.emit)
                     c.emit("annotate", json::Object{{"js", true}});
                   if (out.empty())
                     throw Err{errors};
                   return "renamed:\n" + out + (errors.empty() ? "" : "not renamed:\n" + errors);
                 }});
    t.push_back({"comment",
                 "Set or clear a comment shown above a function (saved in the project database).",
                 schema({{"function", prop("string", "function name or \"line N\"")},
                         {"comment", prop("string", "comment text (empty removes it)")}},
                        {"function", "comment"}),
                 [](JsToolContext &c, const json::Object &a) {
                   std::string which = argStr(a, "function");
                   std::string text = argStr(a, "comment");
                   const auto &f = findFunction(c.session.functions(), which);
                   c.session.setComment(f.node, text);
                   if (c.emit)
                     c.emit("annotate", json::Object{{"js", true}});
                   return text.empty() ? "removed comment on " + f.label + "\n"
                                       : "commented " + f.label + ": " + text + "\n";
                 }});
    t.push_back({"strings",
                 "String literals in the current view (including decoded string-array entries when deobfuscated), "
                 "with the line where each appears.",
                 schema({{"filter", prop("string", "substring filter")},
                         {"limit", prop("integer", "at most this many, default 200")},
                         {"deobfuscate", prop("boolean", "switch to deobfuscated (true) or original (false) view")}},
                        {}),
                 [](JsToolContext &c, const json::Object &a) {
                   if (auto d = a.getBoolean("deobfuscate"))
                     c.session.setDeobfuscated(*d);
                   std::string filter = argStr(a, "filter");
                   size_t limit = size_t(std::clamp<int64_t>(argInt(a, "limit", 200), 1, 2000));
                   std::string out;
                   size_t n = 0, total = 0;
                   for (const auto &s : c.session.strings()) {
                     if (!filter.empty() && !StringRef(s.value).contains_insensitive(filter))
                       continue;
                     ++total;
                     if (n++ < limit) {
                       std::string shown = s.value.size() > 120 ? s.value.substr(0, 120) + "..." : s.value;
                       out += formatv("line {0,6}  {1}\n", s.line, quoteJSString(toU16(shown))).str();
                     }
                   }
                   return out + formatv("; {0} of {1} strings\n", std::min(n, limit), total).str();
                 }});
    t.push_back({"xrefs",
                 "Cross-references: declarations, references, and property uses matching a variable or property name.",
                 schema({{"name", prop("string", "variable name (current or original) or property name")},
                         {"limit", prop("integer", "at most this many, default 200")},
                         {"deobfuscate", prop("boolean", "switch to deobfuscated (true) or original (false) view")}},
                        {"name"}),
                 [](JsToolContext &c, const json::Object &a) {
                   if (auto d = a.getBoolean("deobfuscate"))
                     c.session.setDeobfuscated(*d);
                   std::string name = argStr(a, "name");
                   if (name.empty())
                     throw Err{"name is required"};
                   size_t limit = size_t(std::clamp<int64_t>(argInt(a, "limit", 200), 1, 2000));
                   auto xs = c.session.xrefs(name);
                   std::string out;
                   for (size_t i = 0; i < std::min(xs.size(), limit); ++i)
                     out += formatv("line {0,6}  [{1,-4}]  {2}\n", xs[i].line, xs[i].kind, xs[i].snippet).str();
                   return out + formatv("; {0} of {1} references\n", std::min(xs.size(), limit), xs.size()).str();
                 }});
    t.push_back({"evaluate",
                 "Evaluate a self-contained JavaScript expression in the sandboxed interpreter (no host access, "
                 "strict step and allocation budgets) and return its exact primitive value.",
                 schema({{"expression", prop("string", "JavaScript expression to evaluate")}}, {"expression"}),
                 [](JsToolContext &c, const json::Object &a) {
                   std::string expr = argStr(a, "expression");
                   if (expr.empty())
                     throw Err{"expression is required"};
                   auto r = c.session.evaluateExpression(expr);
                   if (!r)
                     throw Err{toString(r.takeError())};
                   return *r + "\n";
                 }});
    t.push_back({"libraries",
                 "Identify recognized bundler wrappers (webpack, Browserify, UMD, Parcel), compiler helpers, "
                 "cryptographic/hash constants (SHA-256, SHA-1, MD5, AES, CRC32, FNV-1a, Base64), and libraries.",
                 schema({{"deobfuscate", prop("boolean", "switch to deobfuscated (true) or original (false) view")}}, {}),
                 [](JsToolContext &c, const json::Object &a) {
                   if (auto d = a.getBoolean("deobfuscate"))
                     c.session.setDeobfuscated(*d);
                   auto libs = c.session.libraries();
                   if (libs.empty())
                     return std::string("; no recognized bundles, helpers, or libraries\n");
                   std::string out;
                   for (const auto &m : libs)
                     out += formatv("{0,-8} {1,-24} {2}\n", m.kind, m.name, m.detail).str();
                   return out + formatv("; {0} matches\n", libs.size()).str();
                 }});
    t.push_back({"read_result", "Read more of an earlier tool result that was cut (result#N).",
                 schema({{"id", prop("integer", "the N of result#N")},
                         {"offset", prop("integer", "character offset, default 0")},
                         {"length", prop("integer", "characters, default 6000")}},
                        {"id"}),
                 [](JsToolContext &c, const json::Object &a) {
                   unsigned id = unsigned(argInt(a, "id", 0));
                   auto it = c.store.results.find(id);
                   if (it == c.store.results.end())
                     throw Err{"no result#" + std::to_string(id)};
                   size_t off = size_t(std::max<int64_t>(argInt(a, "offset", 0), 0));
                   size_t len = size_t(std::clamp<int64_t>(argInt(a, "length", 6000), 100, 20000));
                   const std::string &s = it->second;
                   if (off >= s.size())
                     return "; end of result (" + std::to_string(s.size()) + " characters)\n";
                   std::string part = s.substr(off, len);
                   return part + formatv("\n; characters {0}..{1} of {2}\n", off, off + part.size(), s.size()).str();
                 }});
    return t;
  }();
  return t;
}

} // namespace

json::Array service::jsToolSchemas() {
  json::Array out;
  for (const JsTool &t : jsTools())
    out.push_back(json::Object{{"type", "function"},
                               {"function", json::Object{{"name", t.name},
                                                         {"description", t.description},
                                                         {"parameters", t.parameters}}}});
  return out;
}

std::string service::runJsTool(JsToolContext &ctx, StringRef name, StringRef argumentsJson) {
  const JsTool *tool = nullptr;
  for (const JsTool &t : jsTools())
    if (t.name == name)
      tool = &t;
  if (!tool)
    return "error: unknown tool " + name.str();
  json::Object args;
  if (!argumentsJson.trim().empty()) {
    auto v = json::parse(argumentsJson);
    if (!v) {
      consumeError(v.takeError());
      return "error: arguments are not valid JSON";
    }
    if (auto *o = v->getAsObject())
      args = std::move(*o);
    else
      return "error: arguments must be a JSON object";
  }
  try {
    return json::fixUTF8(tool->run(ctx, args));
  } catch (const Err &e) {
    return "error: " + json::fixUTF8(e.message);
  }
}

std::string service::jsAgentSystemPrompt(JsSession &session) {
  std::string s = R"(You are a reverse-engineering assistant inside Kraftwerk Studio, here working on a JavaScript file, possibly minified or obfuscated (short or hex names like _0x3a1f, a string array read through a decoder function, proxy objects, flattened switch loops, split numeric constants).

You work through tools. Prefer facts from tools over guesses and say when something is a hypothesis. Cite places as "line N" of the formatted view (the user sees the same lines). Keep answers short and concrete.

How to work:
- `deobfuscate` switches to the deobfuscated view (decoding string arrays, inlining proxies, unflattening dispatch loops, disarming self-defending/debug protection, unpacking eval/Function, simplifying int32 MBA & opaque predicates) and summarizes what changed.
- `list_functions` and `strings` to find your way, `view_code` with a function or a line range to read the formatted code.
- `variables` lists a function's parameters and locals (or the top level's); `xrefs` finds all uses of a variable or property name.
- `evaluate` runs a self-contained JavaScript expression in the sandboxed interpreter (no host execution).
- `rename` and `comment` record what you found: once you know what a variable or function holds or does, give it a meaningful name and comment. Names show in later views; renames that would change the program's meaning are refused with the reason.
- Tool results longer than a few thousand characters are cut; use `read_result` for more.
)";
  auto v = session.view();
  s += formatv("\nThe file: {0} ({1}, {2}), {3} lines formatted, {4} functions.\n", session.path(),
               session.isModule() ? "ES module" : "script", session.isDeobfuscated() ? "deobfuscated" : "original",
               lineCount(*v), session.functions().size())
           .str();
  return json::fixUTF8(s);
}
