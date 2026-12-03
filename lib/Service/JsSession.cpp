//===- JsSession.cpp - An open JavaScript file in Studio ------------------===//

#include "kraftwerk/Service/JsSession.h"
#include "kraftwerk/JS/Interpreter.h"
#include "kraftwerk/JS/Parser.h"
#include "kraftwerk/JS/Semantics.h"

#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <sqlite3.h>

#include <algorithm>
#include <functional>
#include <set>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::service;
using namespace kraftwerk::js;

bool JsSession::looksLikeJs(StringRef path) {
  StringRef ext = sys::path::extension(path);
  return ext.equals_insensitive(".js") || ext.equals_insensitive(".mjs") || ext.equals_insensitive(".cjs") ||
         ext.equals_insensitive(".html") || ext.equals_insensitive(".htm");
}

Expected<std::unique_ptr<JsSession>> JsSession::open(const std::string &path) {
  auto buf = MemoryBuffer::getFile(path, /*IsText=*/false);
  if (!buf)
    return createStringError(buf.getError(), "cannot read " + path);
  std::unique_ptr<JsSession> s(new JsSession());
  s->filePath = path;
  StringRef rawSrc = (*buf)->getBuffer();
  std::string extractedHtml;
  StringRef ext = sys::path::extension(path);
  bool isHtml = ext.equals_insensitive(".html") || ext.equals_insensitive(".htm");
  if (isHtml)
    extractedHtml = extractHTMLScripts(rawSrc);
  StringRef src = isHtml ? StringRef(extractedHtml) : rawSrc;
  ParseOptions po;
  po.module = sys::path::extension(path).equals_insensitive(".mjs") || looksLikeModule(src);
  Expected<std::unique_ptr<AST>> parsed = createStringError("not parsed");
  runWithLargeStack([&] {
    consumeError(parsed.takeError());
    parsed = parse(src, po);
    if (!parsed && !po.module) { // a script that turns out to be a module
      consumeError(parsed.takeError());
      po.module = true;
      parsed = parse(src, po);
    }
  });
  if (!parsed)
    return parsed.takeError();
  s->module = po.module;
  s->orig.tree = std::move(*parsed);
  runWithLargeStack([&] { s->orig.scopeInfo = analyzeScopes(*s->orig.tree); });
  s->openDatabase();
  return std::move(s);
}

JsSession::~JsSession() {
  if (db)
    sqlite3_close(db);
}

std::string JsSession::name() const { return sys::path::filename(filePath).str(); }

void JsSession::applyDatabaseTo(ViewState &vs) {
  if (!db || !vs.tree || !vs.scopeInfo)
    return;
  // Names: applied where the declaration at that offset still has its
  // original name; the checks run as for a new rename.
  std::map<uint32_t, const Binding *> byDecl;
  for (const Binding &b : vs.scopeInfo->allBindings())
    if (!b.decls.empty())
      byDecl.emplace(b.decls.front()->start, &b);
  sqlite3_stmt *st = nullptr;
  sqlite3_prepare_v2(db, "SELECT decl, original, name FROM js_names", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW) {
    uint32_t decl = uint32_t(sqlite3_column_int64(st, 0));
    const unsigned char *origName = sqlite3_column_text(st, 1), *nm = sqlite3_column_text(st, 2);
    auto it = byDecl.find(decl);
    if (!origName || !nm || it == byDecl.end() || it->second->name != reinterpret_cast<const char *>(origName))
      continue;
    consumeError(vs.scopeInfo->rename(it->second, reinterpret_cast<const char *>(nm)));
  }
  sqlite3_finalize(st);
  // Comments: by the function's source offset.
  std::map<uint32_t, const Node *> fnAt;
  std::function<void(const Node *)> findFns = [&](const Node *n) {
    if (n->is(NodeType::FunctionDeclaration) || n->is(NodeType::FunctionExpression) ||
        n->is(NodeType::ArrowFunctionExpression))
      fnAt.emplace(n->start, n);
    forEachChild(n, [&](Node *c) { findFns(c); });
  };
  runWithLargeStack([&] { findFns(vs.tree->root); });
  sqlite3_prepare_v2(db, "SELECT fn, text FROM js_comments", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW) {
    auto it = fnAt.find(uint32_t(sqlite3_column_int64(st, 0)));
    const unsigned char *t = sqlite3_column_text(st, 1);
    if (it != fnAt.end() && t)
      vs.comments[it->second] = reinterpret_cast<const char *>(t);
  }
  sqlite3_finalize(st);
}

void JsSession::openDatabase() {
  dbPath = filePath + ".kraftwerk.db";
  if (sqlite3_open(dbPath.c_str(), &db) != SQLITE_OK) {
    errs() << dbPath << ": " << sqlite3_errmsg(db) << "\n";
    sqlite3_close(db);
    db = nullptr;
    return;
  }
  sqlite3_busy_timeout(db, 5000);
  char *err = nullptr;
  if (sqlite3_exec(db,
                   "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;"
                   "CREATE TABLE IF NOT EXISTS js_names(decl INTEGER PRIMARY KEY, original TEXT, name TEXT);"
                   "CREATE TABLE IF NOT EXISTS js_comments(fn INTEGER PRIMARY KEY, text TEXT);"
                   "CREATE TABLE IF NOT EXISTS extra(key TEXT PRIMARY KEY, json TEXT);",
                   nullptr, nullptr, &err) != SQLITE_OK) {
    errs() << dbPath << ": " << (err ? err : "error") << "\n";
    sqlite3_free(err);
    sqlite3_close(db);
    db = nullptr;
    return;
  }
  applyDatabaseTo(orig);
  sqlite3_stmt *st = nullptr;
  sqlite3_prepare_v2(db, "SELECT key, json FROM extra", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW) {
    const unsigned char *k = sqlite3_column_text(st, 0), *v = sqlite3_column_text(st, 1);
    if (k && v)
      extras[reinterpret_cast<const char *>(k)] = reinterpret_cast<const char *>(v);
  }
  sqlite3_finalize(st);
}

void JsSession::ensureDeobfuscated() {
  if (deobfBuilt)
    return;
  deobfBuilt = true;
  ParseOptions po;
  po.module = module;
  Expected<std::unique_ptr<AST>> parsed = createStringError("not parsed");
  runWithLargeStack([&] {
    consumeError(parsed.takeError());
    parsed = parse(orig.tree->source, po);
  });
  if (!parsed) {
    consumeError(parsed.takeError());
    return;
  }
  deobf.tree = std::move(*parsed);
  runWithLargeStack([&] {
    stats = deobfuscate(*deobf.tree, {}, &irText);
    deobf.scopeInfo = analyzeScopes(*deobf.tree);
  });
  applyDatabaseTo(deobf);
}

void JsSession::setDeobfuscated(bool on) {
  std::lock_guard<std::mutex> g(mu);
  if (on)
    ensureDeobfuscated();
  deobfMode = on;
}

const DeobfuscateStats &JsSession::deobfStats() {
  std::lock_guard<std::mutex> g(mu);
  ensureDeobfuscated();
  return stats;
}

std::string JsSession::deobfSummary() {
  std::lock_guard<std::mutex> g(mu);
  ensureDeobfuscated();
  std::vector<std::string> parts;
  if (stats.decoded)
    parts.push_back(std::to_string(stats.decoded) + " strings decoded");
  if (stats.proxyUses)
    parts.push_back(std::to_string(stats.proxyUses) + " proxies inlined");
  if (stats.unflattened)
    parts.push_back(std::to_string(stats.unflattened) + " loops unflattened");
  if (stats.protections)
    parts.push_back(std::to_string(stats.protections) + " protections disarmed");
  if (stats.unpacked)
    parts.push_back(std::to_string(stats.unpacked) + " unpacked");
  if (stats.mbaSimplified)
    parts.push_back(std::to_string(stats.mbaSimplified) + " MBA simplified");
  if (stats.opaqueProved)
    parts.push_back(std::to_string(stats.opaqueProved) + " opaque predicates");
  if (stats.vmDevirtualized)
    parts.push_back(std::to_string(stats.vmDevirtualized) + " VMs devirtualised (" + std::to_string(stats.vmInsns) +
                    " insns)");
  if (stats.deadBranches)
    parts.push_back(std::to_string(stats.deadBranches) + " dead branches");
  if (stats.folded)
    parts.push_back(std::to_string(stats.folded) + " folded");
  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i)
      out += " · ";
    out += parts[i];
  }
  return out.empty() ? "no obfuscation changes" : out;
}

std::string JsSession::jsIR() {
  std::lock_guard<std::mutex> g(mu);
  ensureDeobfuscated();
  return irText;
}

std::shared_ptr<const PrintResult> JsSession::view() {
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  if (!vs.cachedView) {
    PrintOptions po;
    po.names = vs.scopeInfo.get();
    po.comments = &vs.comments;
    PrintResult r;
    runWithLargeStack([&] { r = printJS(vs.tree->root, po); });
    vs.cachedView = std::make_shared<const PrintResult>(std::move(r));
  }
  return vs.cachedView;
}

std::string JsSession::nameOf(const Binding *b) {
  std::lock_guard<std::mutex> g(mu);
  return active().scopeInfo->nameOf(b);
}

std::vector<JsSession::Function> JsSession::functions() {
  auto v = view();
  {
    std::lock_guard<std::mutex> g(mu);
    ViewState &vs = active();
    if (vs.functionsFor == v.get())
      return vs.cachedFunctions;
  }
  // A label for each function from where it sits: its own name, the
  // variable / property / method it is assigned to, else its line.
  std::map<const Node *, std::string> labels;
  {
    std::lock_guard<std::mutex> g(mu);
    ViewState &vs = active();
    std::function<void(const Node *, const std::string &)> walk = [&](const Node *n, const std::string &cls) {
      if (!n)
        return;
      auto name = [&](const Node *id) {
        return id->is(NodeType::Identifier) ? vs.scopeInfo->nameOf(id) : std::string();
      };
      auto keyText = [](const Node *k) {
        return k->is(NodeType::Identifier)                                       ? k->str
               : k->is(NodeType::PrivateIdentifier)                              ? "#" + k->str
               : k->is(NodeType::Literal) && k->literalKind() == LiteralKind::String ? toUTF8(k->ustr)
                                                                                     : std::string();
      };
      switch (n->type) {
      case NodeType::FunctionDeclaration:
      case NodeType::FunctionExpression:
        if (n->a)
          labels[n] = name(n->a);
        break;
      case NodeType::VariableDeclarator:
        if (n->b && n->a->is(NodeType::Identifier) &&
            (n->b->is(NodeType::FunctionExpression) || n->b->is(NodeType::ArrowFunctionExpression)) && !n->b->a)
          labels[n->b] = name(n->a);
        break;
      case NodeType::AssignmentExpression:
        if (n->b->is(NodeType::FunctionExpression) || n->b->is(NodeType::ArrowFunctionExpression)) {
          if (n->a->is(NodeType::Identifier))
            labels[n->b] = name(n->a);
          else if (n->a->is(NodeType::MemberExpression) && !n->a->has(kComputed))
            labels[n->b] = n->a->b->str;
        }
        break;
      case NodeType::Property:
        if (!n->has(kComputed) && (n->b->is(NodeType::FunctionExpression) || n->b->is(NodeType::ArrowFunctionExpression)))
          labels[n->b] = keyText(n->a);
        break;
      case NodeType::MethodDefinition:
        if (!n->has(kComputed))
          labels[n->b] = (cls.empty() ? "" : cls + ".") + keyText(n->a);
        break;
      case NodeType::ClassDeclaration:
      case NodeType::ClassExpression: {
        std::string c = n->a ? name(n->a) : cls;
        forEachChild(n, [&](Node *ch) { walk(ch, c); });
        return;
      }
      default:
        break;
      }
      forEachChild(n, [&](Node *ch) { walk(ch, cls); });
    };
    runWithLargeStack([&] { walk(vs.tree->root, ""); });
  }
  std::vector<Function> out;
  for (const auto &[fn, line] : v->functions) {
    auto it = labels.find(fn);
    std::string label = it != labels.end() && !it->second.empty() ? it->second
                                                                    : formatv("anonymous (line {0})", line).str();
    out.push_back({label, line, unsigned(fn->list.size()), fn});
  }
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  vs.cachedFunctions = out;
  vs.functionsFor = v.get();
  return out;
}

std::vector<JsSession::StringLit> JsSession::strings() {
  auto v = view();
  // Walk the printed text line by line? Better: walk the AST and also match
  // string literals with their line in the printed view via a lightweight
  // parse of the printed view so line numbers are exact 1-based view lines!
  ParseOptions po;
  po.module = module;
  std::vector<StringLit> out;
  runWithLargeStack([&] {
    auto parsed = parse(v->text, po);
    if (!parsed) {
      consumeError(parsed.takeError());
      return;
    }
    const AST &va = **parsed;
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::Literal) && n->literalKind() == LiteralKind::String && !n->ustr.empty()) {
        out.push_back({toUTF8(n->ustr), va.lineColumn(n->start).first});
      } else if (n->is(NodeType::TemplateLiteral) && n->list2.empty() && n->list.size() == 1 &&
                 !n->list[0]->has(kCookedInvalid) && !n->list[0]->ustr.empty()) {
        out.push_back({toUTF8(n->list[0]->ustr), va.lineColumn(n->start).first});
      }
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    walk(va.root);
  });
  return out;
}

std::vector<JsSession::Xref> JsSession::xrefs(StringRef query) {
  auto v = view();
  SmallVector<StringRef, 0> lines;
  StringRef(v->text).split(lines, '\n');
  auto lineText = [&](unsigned line) -> std::string {
    if (line < 1 || line > lines.size())
      return "";
    return lines[line - 1].trim().substr(0, 120).str();
  };
  std::vector<Xref> out;
  std::set<std::pair<unsigned, std::string>> seen;
  auto add = [&](unsigned line, const char *kind) {
    if (seen.insert({line, kind}).second)
      out.push_back({line, kind, lineText(line)});
  };

  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  // 1. Variable declarations & references (from PrintResult::names)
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
    StringRef shown = StringRef(v->text).substr(n.offset, n.length);
    const Binding *b = vs.scopeInfo->bindingOf(n.ident);
    bool match = shown == query || (b && b->name == query);
    if (!match)
      continue;
    bool isDecl = b && std::find(b->decls.begin(), b->decls.end(), n.ident) != b->decls.end();
    add(line, isDecl ? "decl" : "ref");
  }
  // 2. Property accesses & object property definitions matching `query`
  ParseOptions po;
  po.module = module;
  runWithLargeStack([&] {
    auto parsed = parse(v->text, po);
    if (!parsed) {
      consumeError(parsed.takeError());
      return;
    }
    const AST &va = **parsed;
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (!n)
        return;
      if (n->is(NodeType::MemberExpression)) {
        bool hit = (!n->has(kComputed) && n->b->is(NodeType::Identifier) && n->b->str == query) ||
                   (n->has(kComputed) && n->b->is(NodeType::Literal) && n->b->literalKind() == LiteralKind::String &&
                    toUTF8(n->b->ustr) == query);
        if (hit)
          add(va.lineColumn(n->b->start).first, "prop");
      } else if (n->is(NodeType::Property) || n->is(NodeType::MethodDefinition) ||
                 n->is(NodeType::PropertyDefinition)) {
        bool hit = (!n->has(kComputed) && n->a->is(NodeType::Identifier) && n->a->str == query) ||
                   (n->a->is(NodeType::Literal) && n->a->literalKind() == LiteralKind::String &&
                    toUTF8(n->a->ustr) == query);
        if (hit)
          add(va.lineColumn(n->a->start).first, "prop");
      }
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    walk(va.root);
  });
  std::sort(out.begin(), out.end(), [](const Xref &a, const Xref &b) {
    return a.line != b.line ? a.line < b.line : a.kind < b.kind;
  });
  return out;
}

std::vector<LibraryMatch> JsSession::libraries() {
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  return identifyLibraries(*vs.tree, *vs.scopeInfo);
}

Expected<std::string> JsSession::evaluateExpression(StringRef exprSource) {
  std::string wrapped = "(" + exprSource.str() + ");";
  Expected<std::string> res = createStringError("not evaluated");
  runWithLargeStack([&] {
    consumeError(res.takeError());
    ParseOptions po;
    po.module = false;
    auto parsed = parse(wrapped, po);
    if (!parsed) {
      res = parsed.takeError();
      return;
    }
    AST &a = **parsed;
    if (a.root->list.size() != 1 || !a.root->list[0]->is(NodeType::ExpressionStatement)) {
      res = createStringError("expected a single JavaScript expression");
      return;
    }
    auto sc = analyzeScopes(a);
    InterpreterBudget budget;
    budget.steps = 10'000'000;
    budget.totalSteps = 10'000'000;
    budget.allocations = 200'000;
    Interpreter interp(a, *sc, budget);
    auto v = interp.evaluate(a.root->list[0]->a);
    if (!v) {
      res = v.takeError();
      return;
    }
    switch (v->kind) {
    case JsValue::Undefined: res = "undefined"; break;
    case JsValue::Null: res = "null"; break;
    case JsValue::Boolean: res = v->boolean ? "true" : "false"; break;
    case JsValue::Number: res = numberToString(v->number); break;
    case JsValue::String: res = quoteJSString(v->string); break;
    }
  });
  return res;
}

const Binding *JsSession::bindingAtView(unsigned line, unsigned byteColumn) {
  auto v = view();
  uint32_t off = 0;
  for (unsigned l = 1; l < line; ++l) {
    size_t nl = v->text.find('\n', off);
    if (nl == std::string::npos)
      return nullptr;
    off = uint32_t(nl + 1);
  }
  off += byteColumn - 1;
  auto it = std::upper_bound(v->names.begin(), v->names.end(), off,
                             [](uint32_t o, const PrintResult::Name &n) { return o < n.offset; });
  if (it == v->names.begin())
    return nullptr;
  const PrintResult::Name &n = *std::prev(it);
  if (off > n.offset + n.length)
    return nullptr;
  std::lock_guard<std::mutex> g(mu);
  return active().scopeInfo->bindingOf(n.ident);
}

const Binding *JsSession::bindingOnLine(unsigned line, StringRef name) {
  auto v = view();
  uint32_t start = 0;
  for (unsigned l = 1; l < line; ++l) {
    size_t nl = v->text.find('\n', start);
    if (nl == std::string::npos)
      return nullptr;
    start = uint32_t(nl + 1);
  }
  size_t e = v->text.find('\n', start);
  uint32_t end = uint32_t(e == std::string::npos ? v->text.size() : e);
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  for (const PrintResult::Name &n : v->names)
    if (n.offset >= start && n.offset < end && StringRef(v->text).substr(n.offset, n.length) == name)
      if (const Binding *b = vs.scopeInfo->bindingOf(n.ident))
        return b;
  return nullptr;
}

Error JsSession::rename(const Binding *b, const std::string &newName) {
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  if (Error e = vs.scopeInfo->rename(b, newName))
    return e;
  vs.cachedView.reset();
  // Mirror to the other view (by declaration start offset & original name)
  ViewState &other = (&vs == &deobf) ? orig : deobf;
  if (other.scopeInfo && !b->decls.empty()) {
    uint32_t declStart = b->decls.front()->start;
    for (const Binding &ob : other.scopeInfo->allBindings()) {
      if (!ob.decls.empty() && ob.decls.front()->start == declStart && ob.name == b->name) {
        consumeError(other.scopeInfo->rename(&ob, newName));
        other.cachedView.reset();
        break;
      }
    }
  }
  if (db && !b->decls.empty()) {
    std::string now = vs.scopeInfo->nameOf(b);
    sqlite3_stmt *st = nullptr;
    if (now == b->name) {
      sqlite3_prepare_v2(db, "DELETE FROM js_names WHERE decl=?", -1, &st, nullptr);
      sqlite3_bind_int64(st, 1, b->decls.front()->start);
    } else {
      sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO js_names VALUES(?,?,?)", -1, &st, nullptr);
      sqlite3_bind_int64(st, 1, b->decls.front()->start);
      sqlite3_bind_text(st, 2, b->name.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_bind_text(st, 3, now.c_str(), -1, SQLITE_TRANSIENT);
    }
    sqlite3_step(st);
    sqlite3_finalize(st);
  }
  return Error::success();
}

std::string JsSession::extra(const std::string &key) {
  std::lock_guard<std::mutex> g(mu);
  auto it = extras.find(key);
  return it == extras.end() ? std::string() : it->second;
}

void JsSession::setExtra(const std::string &key, const std::string &json) {
  std::lock_guard<std::mutex> g(mu);
  if (json.empty())
    extras.erase(key);
  else
    extras[key] = json;
  if (!db)
    return;
  sqlite3_stmt *st = nullptr;
  if (json.empty()) {
    sqlite3_prepare_v2(db, "DELETE FROM extra WHERE key=?", -1, &st, nullptr);
    sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
  } else {
    sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO extra VALUES(?,?)", -1, &st, nullptr);
    sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(st, 2, json.c_str(), -1, SQLITE_TRANSIENT);
  }
  sqlite3_step(st);
  sqlite3_finalize(st);
}

void JsSession::setComment(const Node *fn, const std::string &text) {
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  if (text.empty())
    vs.comments.erase(fn);
  else
    vs.comments[fn] = text;
  vs.cachedView.reset();
  // Mirror to the other view (by function start offset)
  ViewState &other = (&vs == &deobf) ? orig : deobf;
  if (other.tree) {
    uint32_t fnStart = fn->start;
    std::function<void(const Node *)> sync = [&](const Node *n) {
      if ((n->is(NodeType::FunctionDeclaration) || n->is(NodeType::FunctionExpression) ||
           n->is(NodeType::ArrowFunctionExpression)) &&
          n->start == fnStart) {
        if (text.empty())
          other.comments.erase(n);
        else
          other.comments[n] = text;
        other.cachedView.reset();
        return;
      }
      forEachChild(n, [&](Node *c) { sync(c); });
    };
    runWithLargeStack([&] { sync(other.tree->root); });
  }
  if (!db)
    return;
  sqlite3_stmt *st = nullptr;
  if (text.empty()) {
    sqlite3_prepare_v2(db, "DELETE FROM js_comments WHERE fn=?", -1, &st, nullptr);
    sqlite3_bind_int64(st, 1, fn->start);
  } else {
    sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO js_comments VALUES(?,?)", -1, &st, nullptr);
    sqlite3_bind_int64(st, 1, fn->start);
    sqlite3_bind_text(st, 2, text.c_str(), -1, SQLITE_TRANSIENT);
  }
  sqlite3_step(st);
  sqlite3_finalize(st);
}

std::string JsSession::comment(const Node *fn) {
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  auto it = vs.comments.find(fn);
  return it == vs.comments.end() ? std::string() : it->second;
}

void JsSession::buildParents(ViewState &vs) {
  if (!vs.parentFunction.empty())
    return;
  std::function<void(const Node *, const Node *)> walk = [&](const Node *n, const Node *fn) {
    bool isFn = n->is(NodeType::FunctionDeclaration) || n->is(NodeType::FunctionExpression) ||
                n->is(NodeType::ArrowFunctionExpression);
    if (isFn)
      vs.parentFunction[n] = fn;
    forEachChild(n, [&](Node *c) { walk(c, isFn ? n : fn); });
  };
  runWithLargeStack([&] { walk(vs.tree->root, nullptr); });
  vs.parentFunction[nullptr] = nullptr;
}

unsigned JsSession::functionDepth(const Node *fn) {
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  buildParents(vs);
  unsigned d = 0;
  for (auto it = vs.parentFunction.find(fn); it != vs.parentFunction.end() && it->second;
       it = vs.parentFunction.find(it->second))
    ++d;
  return d;
}

const Binding *JsSession::functionBinding(const Node *fn) {
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  if ((fn->is(NodeType::FunctionDeclaration) || fn->is(NodeType::FunctionExpression)) && fn->a)
    return vs.scopeInfo->bindingOf(fn->a);
  if (vs.assignedTo.empty()) {
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (n->is(NodeType::VariableDeclarator) && n->b && n->a->is(NodeType::Identifier))
        vs.assignedTo.emplace(n->b, vs.scopeInfo->bindingOf(n->a));
      if (n->is(NodeType::AssignmentExpression) && n->str == "=" && n->a->is(NodeType::Identifier))
        vs.assignedTo.emplace(n->b, vs.scopeInfo->bindingOf(n->a));
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    runWithLargeStack([&] { walk(vs.tree->root); });
    vs.assignedTo.emplace(nullptr, nullptr);
  }
  auto it = vs.assignedTo.find(fn);
  return it == vs.assignedTo.end() ? nullptr : it->second;
}

std::vector<const Binding *> JsSession::functionVariables(const Node *fn) {
  std::lock_guard<std::mutex> g(mu);
  ViewState &vs = active();
  std::vector<const Binding *> out;
  const Scope *fs = nullptr;
  for (const Scope &s : vs.scopeInfo->scopes)
    if (s.node == fn && s.kind == Scope::Function)
      fs = &s;
  if (!fs)
    return out;
  std::function<void(const Scope *)> collect = [&](const Scope *s) {
    for (const auto &[name, b] : s->bindings)
      if (b->scope == s && b->kind != Binding::Arguments)
        out.push_back(b);
    for (const Scope *c : s->children)
      if (c->kind == Scope::Block || c->kind == Scope::Catch)
        collect(c);
  };
  collect(fs);
  return out;
}
