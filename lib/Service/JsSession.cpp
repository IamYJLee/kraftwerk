//===- JsSession.cpp - An open JavaScript file in Studio ------------------===//

#include "kraftwerk/Service/JsSession.h"
#include "kraftwerk/JS/Parser.h"

#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <sqlite3.h>

#include <algorithm>
#include <functional>

using namespace llvm;
using namespace kraftwerk;
using namespace kraftwerk::service;
using namespace kraftwerk::js;

bool JsSession::looksLikeJs(StringRef path) {
  StringRef ext = sys::path::extension(path);
  return ext.equals_insensitive(".js") || ext.equals_insensitive(".mjs") || ext.equals_insensitive(".cjs");
}

Expected<std::unique_ptr<JsSession>> JsSession::open(const std::string &path) {
  auto buf = MemoryBuffer::getFile(path, /*IsText=*/false);
  if (!buf)
    return createStringError(buf.getError(), "cannot read " + path);
  std::unique_ptr<JsSession> s(new JsSession());
  s->filePath = path;
  StringRef src = (*buf)->getBuffer();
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
  s->tree = std::move(*parsed);
  runWithLargeStack([&] { s->scopeInfo = analyzeScopes(*s->tree); });
  s->openDatabase();
  return std::move(s);
}

JsSession::~JsSession() {
  if (db)
    sqlite3_close(db);
}

std::string JsSession::name() const { return sys::path::filename(filePath).str(); }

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
  // Names: applied where the declaration at that offset still has its
  // original name; the checks run as for a new rename.
  std::map<uint32_t, const Binding *> byDecl;
  for (const Binding &b : scopeInfo->allBindings())
    if (!b.decls.empty())
      byDecl.emplace(b.decls.front()->start, &b);
  sqlite3_stmt *st = nullptr;
  sqlite3_prepare_v2(db, "SELECT decl, original, name FROM js_names", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW) {
    uint32_t decl = uint32_t(sqlite3_column_int64(st, 0));
    const unsigned char *orig = sqlite3_column_text(st, 1), *nm = sqlite3_column_text(st, 2);
    auto it = byDecl.find(decl);
    if (!orig || !nm || it == byDecl.end() || it->second->name != reinterpret_cast<const char *>(orig))
      continue;
    consumeError(scopeInfo->rename(it->second, reinterpret_cast<const char *>(nm)));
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
  runWithLargeStack([&] { findFns(tree->root); });
  sqlite3_prepare_v2(db, "SELECT fn, text FROM js_comments", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW) {
    auto it = fnAt.find(uint32_t(sqlite3_column_int64(st, 0)));
    const unsigned char *t = sqlite3_column_text(st, 1);
    if (it != fnAt.end() && t)
      comments[it->second] = reinterpret_cast<const char *>(t);
  }
  sqlite3_finalize(st);
  sqlite3_prepare_v2(db, "SELECT key, json FROM extra", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW) {
    const unsigned char *k = sqlite3_column_text(st, 0), *v = sqlite3_column_text(st, 1);
    if (k && v)
      extras[reinterpret_cast<const char *>(k)] = reinterpret_cast<const char *>(v);
  }
  sqlite3_finalize(st);
}

std::shared_ptr<const PrintResult> JsSession::view() {
  std::lock_guard<std::mutex> g(mu);
  if (!cachedView) {
    PrintOptions po;
    po.names = scopeInfo.get();
    po.comments = &comments;
    PrintResult r;
    runWithLargeStack([&] { r = printJS(tree->root, po); });
    cachedView = std::make_shared<const PrintResult>(std::move(r));
  }
  return cachedView;
}

std::string JsSession::nameOf(const Binding *b) {
  std::lock_guard<std::mutex> g(mu);
  return scopeInfo->nameOf(b);
}

std::vector<JsSession::Function> JsSession::functions() {
  auto v = view();
  {
    std::lock_guard<std::mutex> g(mu);
    if (functionsFor == v.get())
      return cachedFunctions;
  }
  // A label for each function from where it sits: its own name, the
  // variable / property / method it is assigned to, else its line.
  std::map<const Node *, std::string> labels;
  std::function<void(const Node *, const std::string &)> walk = [&](const Node *n, const std::string &cls) {
    if (!n)
      return;
    auto name = [&](const Node *id) {
      return id->is(NodeType::Identifier) ? scopeInfo->nameOf(id) : std::string();
    };
    auto keyText = [](const Node *k) {
      return k->is(NodeType::Identifier) ? k->str
             : k->is(NodeType::PrivateIdentifier) ? "#" + k->str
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
  {
    std::lock_guard<std::mutex> g(mu);
    runWithLargeStack([&] { walk(tree->root, ""); });
  }
  std::vector<Function> out;
  for (const auto &[fn, line] : v->functions) {
    auto it = labels.find(fn);
    std::string label = it != labels.end() && !it->second.empty() ? it->second
                                                                    : formatv("anonymous (line {0})", line).str();
    out.push_back({label, line, unsigned(fn->list.size()), fn});
  }
  std::lock_guard<std::mutex> g(mu);
  cachedFunctions = out;
  functionsFor = v.get();
  return out;
}

const Binding *JsSession::bindingAtView(unsigned line, unsigned byteColumn) {
  auto v = view();
  // the byte offset of that line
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
  if (off > n.offset + n.length) // the end of the name still counts (cursor after it)
    return nullptr;
  return scopeInfo->bindingOf(n.ident);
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
  for (const PrintResult::Name &n : v->names)
    if (n.offset >= start && n.offset < end && StringRef(v->text).substr(n.offset, n.length) == name)
      if (const Binding *b = scopeInfo->bindingOf(n.ident))
        return b;
  return nullptr;
}

Error JsSession::rename(const Binding *b, const std::string &newName) {
  std::lock_guard<std::mutex> g(mu);
  if (Error e = scopeInfo->rename(b, newName))
    return e;
  cachedView.reset();
  if (db && !b->decls.empty()) {
    std::string now = scopeInfo->nameOf(b);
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
  if (text.empty())
    comments.erase(fn);
  else
    comments[fn] = text;
  cachedView.reset();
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
  auto it = comments.find(fn);
  return it == comments.end() ? std::string() : it->second;
}

void JsSession::buildParents() {
  // under mu
  if (!parentFunction.empty())
    return;
  std::function<void(const Node *, const Node *)> walk = [&](const Node *n, const Node *fn) {
    bool isFn = n->is(NodeType::FunctionDeclaration) || n->is(NodeType::FunctionExpression) ||
                n->is(NodeType::ArrowFunctionExpression);
    if (isFn)
      parentFunction[n] = fn;
    forEachChild(n, [&](Node *c) { walk(c, isFn ? n : fn); });
  };
  runWithLargeStack([&] { walk(tree->root, nullptr); });
  parentFunction[nullptr] = nullptr; // built (also for files without functions)
}

unsigned JsSession::functionDepth(const Node *fn) {
  std::lock_guard<std::mutex> g(mu);
  buildParents();
  unsigned d = 0;
  for (auto it = parentFunction.find(fn); it != parentFunction.end() && it->second; it = parentFunction.find(it->second))
    ++d;
  return d;
}

const Binding *JsSession::functionBinding(const Node *fn) {
  if ((fn->is(NodeType::FunctionDeclaration) || fn->is(NodeType::FunctionExpression)) && fn->a)
    return scopeInfo->bindingOf(fn->a);
  std::lock_guard<std::mutex> g(mu);
  if (assignedTo.empty()) {
    // var f = function () {}, f = () => {}: the variable it is assigned to
    std::function<void(const Node *)> walk = [&](const Node *n) {
      if (n->is(NodeType::VariableDeclarator) && n->b && n->a->is(NodeType::Identifier))
        assignedTo.emplace(n->b, scopeInfo->bindingOf(n->a));
      if (n->is(NodeType::AssignmentExpression) && n->str == "=" && n->a->is(NodeType::Identifier))
        assignedTo.emplace(n->b, scopeInfo->bindingOf(n->a));
      forEachChild(n, [&](Node *c) { walk(c); });
    };
    runWithLargeStack([&] { walk(tree->root); });
    assignedTo.emplace(nullptr, nullptr); // built
  }
  auto it = assignedTo.find(fn);
  return it == assignedTo.end() ? nullptr : it->second;
}

std::vector<const Binding *> JsSession::functionVariables(const Node *fn) {
  std::vector<const Binding *> out;
  const Scope *fs = nullptr;
  for (const Scope &s : scopeInfo->scopes)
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
