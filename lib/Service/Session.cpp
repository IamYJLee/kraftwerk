//===- Session.cpp - A loaded binary for the UI and the agent -------------===//

#include "kraftwerk/Service/Session.h"
#include "kraftwerk/Support/Copyright.h"
#include <atomic>
#include "llvm/Support/FileSystem.h"
#include "kraftwerk/Service/Prototypes.h"
#include "kraftwerk/Target/X86/Lifter.h"
#include "kraftwerk/Service/JNI.h"
#include "kraftwerk/Service/DexSession.h"
#include "llvm/Support/FileSystem.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <sqlite3.h>

#include <algorithm>

using namespace kraftwerk;
using namespace kraftwerk::service;

namespace {
/// i386 import pop counts from the Windows prototypes: WINAPI functions
/// are stdcall (they pop their arguments), the C runtime and variadic
/// functions cdecl.
unsigned win32ImportPops(llvm::StringRef import) {
  // (A StringRef to lower()'s temporary would dangle.)
  std::string d = import.split('!').first.lower();
  if (llvm::StringRef(d).starts_with("msvcr") ||
      llvm::StringRef(d).starts_with("ucrtbase") ||
      llvm::StringRef(d).starts_with("api-ms-win-crt") ||
      llvm::StringRef(d).starts_with("vcruntime") || !import.contains('!'))
    return 0;
  auto p = PrototypeDB::forConvention(x86::Convention::Win64).function(import);
  if (!p || p->variadic)
    return 0;
  unsigned bytes = 0;
  for (auto &[n, t] : p->params) {
    unsigned size = t.pointer ? 4 : t.size;
    if (!size)
      return 0; // unknown: better none than a wrong count
    bytes += (size + 3) / 4 * 4;
  }
  return bytes;
}
} // namespace

static std::atomic<bool> openAsSnapshot{false};
void Session::setOpenAsSnapshot(bool v) { openAsSnapshot = v; }

llvm::Expected<std::unique_ptr<Session>>
Session::open(const std::string &path) {
  static std::once_flag popsOnce;
  std::call_once(popsOnce,
                 [] { x86::setImportPopsHook(win32ImportPops); });
  auto img = BinaryImage::load(path);
  if (!img)
    return img.takeError();
  if (img->arch() != BinaryImage::Arch::X86_64 &&
      img->arch() != BinaryImage::Arch::X86_32 &&
      img->arch() != BinaryImage::Arch::ARM &&
      img->arch() != BinaryImage::Arch::AArch64)
    return llvm::createStringError(
        "only x86-64, i386 and AArch64 binaries are supported");
  std::unique_ptr<Session> s(new Session());
  s->filePath = path;
  s->snapshotOpen = openAsSnapshot;
  img->setSnapshot(openAsSnapshot);
  if (auto buf = llvm::MemoryBuffer::getFile(path, /*IsText=*/false,
                                             /*RequiresNullTerminator=*/false))
    s->pe = (*buf)->getBufferSize() > 2 && (*buf)->getBuffer().starts_with("MZ");
  s->original = std::move(*img);
  // Android native libraries: functions registered with RegisterNatives
  // get names and JNI prototypes; a library extracted from an APK
  // (APK.kraftwerk-libs/lib/<abi>/x.so) also gets its Java_* exports typed
  // from the app's native method declarations.
  service::addJNIEntryPoints(s->original);
  if (size_t at = path.find(".kraftwerk-libs/"); at != std::string::npos) {
    std::string apk = path.substr(0, at);
    if (llvm::sys::fs::exists(apk)) {
      if (auto d = DexSession::open(apk))
        service::registerDexNatives(**d);
      else
        llvm::consumeError(d.takeError());
    }
  }
  s->current = std::make_shared<const BinaryImage>(s->original);
  s->openDatabase();
  return s;
}

std::shared_ptr<const BinaryImage> Session::image() const {
  std::lock_guard<std::mutex> g(mu);
  return current;
}

std::optional<LoaderRun> Session::loaderRun() const {
  std::lock_guard<std::mutex> g(mu);
  return loader;
}

uint64_t Session::imageBase() const {
  auto img = image();
  if (uint64_t b = img->imageBase())
    return b;
  return img->segments().empty() ? 0
                                 : img->segments().front().addr & ~0xFFFFull;
}

llvm::Expected<LoaderRun> Session::runLoader(const EmulateOptions &opts,
                                             bool anyway) {
  auto run = emulateLoader(original, opts);
  if (!run)
    return run.takeError();
  if (run->handedOver || anyway) {
    auto img = std::make_shared<BinaryImage>(original);
    applyLoaderRun(*img, *run);
    std::lock_guard<std::mutex> g(mu);
    current = std::move(img);
    loader = *run;
    imageState = 1; // summaries of the emulated state are kept apart
  }
  std::lock_guard<std::mutex> g(indexMu);
  functionsBuilt = xrefsBuilt = stringsBuilt = false;
  return run;
}

//===----------------------------------------------------------------------===//
// Annotations
//===----------------------------------------------------------------------===//

std::string Session::nameAt(uint64_t addr) const {
  {
    std::lock_guard<std::mutex> g(mu);
    auto it = userNames.find(addr);
    if (it != userNames.end())
      return it->second;
  }
  auto img = image();
  if (auto s = img->symbolAt(addr))
    return *s;
  if (auto imp = img->importAt(addr))
    return "__imp_" + *imp;
  return "";
}

std::string Session::displayName(uint64_t addr) const {
  std::string n = nameAt(addr);
  return n.empty() ? "sub_" + llvm::utohexstr(addr, /*LowerCase=*/true) : n;
}

std::optional<uint64_t> Session::addressOf(const std::string &s) const {
  llvm::StringRef r = llvm::StringRef(s).trim();
  uint64_t a = 0;
  llvm::StringRef hex = r;
  if (hex.consume_front("0x") || hex.consume_front("0X")) {
    if (!hex.getAsInteger(16, a))
      return a;
    return std::nullopt;
  }
  if (r.consume_front("sub_") || r.consume_front("loc_")) {
    if (!r.getAsInteger(16, a))
      return a;
    return std::nullopt;
  }
  {
    std::lock_guard<std::mutex> g(mu);
    for (auto &[addr, name] : userNames)
      if (name == s)
        return addr;
  }
  if (auto a2 = image()->symbolAddress(s))
    return *a2;
  // Win32 decorations: _name (cdecl), _name@N (stdcall), @name@N
  // (fastcall).
  {
    auto img = image();
    for (uint64_t f : img->functions())
      if (auto sym = img->symbolAt(f)) {
        llvm::StringRef n = *sym;
        if (!n.consume_front("_") && !n.consume_front("@"))
          continue;
        size_t at = n.rfind('@');
        unsigned bytes;
        if (at != llvm::StringRef::npos &&
            !n.drop_front(at + 1).getAsInteger(10, bytes))
          n = n.take_front(at);
        if (n == s)
          return f;
      }
  }
  // Bare hex without a prefix.
  if (!llvm::StringRef(s).getAsInteger(16, a))
    return a;
  return std::nullopt;
}

void Session::setName(uint64_t addr, const std::string &name) {
  std::string oldName = displayName(addr);
  {
    std::lock_guard<std::mutex> g(mu);
    if (name.empty())
      userNames.erase(addr);
    else
      userNames[addr] = name;
  }
  {
    std::lock_guard<std::mutex> g(indexMu);
    bool found = false;
    for (FunctionInfo &f : funcs)
      if (f.addr == addr) {
        f.name = displayName(addr);
        found = true;
      }
    // A newly named address in code becomes a function (rebuilt lazily).
    if (!found && !name.empty() && image()->isExecutable(addr))
      functionsBuilt = xrefsBuilt = false;
  }
  {
    std::lock_guard<std::mutex> g(dbMu);
    if (!db)
      return;
    sqlite3_stmt *st = nullptr;
    if (name.empty()) {
      sqlite3_prepare_v2(db, "DELETE FROM names WHERE addr=?", -1, &st, nullptr);
      sqlite3_bind_int64(st, 1, int64_t(addr));
    } else {
      sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO names VALUES(?,?)", -1,
                         &st, nullptr);
      sqlite3_bind_int64(st, 1, int64_t(addr));
      sqlite3_bind_text(st, 2, name.c_str(), -1, SQLITE_TRANSIENT);
    }
    sqlite3_step(st);
    sqlite3_finalize(st);
  }
  renameInLifts(addr, oldName, name.empty() ? displayName(addr) : name);
}

std::map<std::string, std::string> Session::varNames(uint64_t func) const {
  std::lock_guard<std::mutex> g(mu);
  auto it = userVarNames.find(func);
  return it == userVarNames.end() ? std::map<std::string, std::string>() : it->second;
}

void Session::setVarName(uint64_t func, const std::string &var, const std::string &name) {
  {
    std::lock_guard<std::mutex> g(mu);
    if (name.empty()) {
      auto it = userVarNames.find(func);
      if (it != userVarNames.end()) {
        it->second.erase(var);
        if (it->second.empty())
          userVarNames.erase(it);
      }
    } else {
      userVarNames[func][var] = name;
    }
  }
  std::lock_guard<std::mutex> g(dbMu);
  if (!db)
    return;
  sqlite3_stmt *st = nullptr;
  if (name.empty()) {
    sqlite3_prepare_v2(db, "DELETE FROM var_names WHERE func=? AND var=?", -1, &st, nullptr);
  } else {
    sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO var_names VALUES(?,?,?)", -1, &st, nullptr);
    sqlite3_bind_text(st, 3, name.c_str(), -1, SQLITE_TRANSIENT);
  }
  sqlite3_bind_int64(st, 1, int64_t(func));
  sqlite3_bind_text(st, 2, var.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_step(st);
  sqlite3_finalize(st);
}

namespace {
bool identChar(char c) {
  return std::isalnum((unsigned char)c) || c == '_' || c == '$' || c == '.' ||
         c == '@' || c == ':';
}
/// Replaces whole identifiers `from` by `to`; the number replaced.
unsigned replaceIdent(std::string &text, const std::string &from,
                      const std::string &to) {
  if (from.empty() || from == to)
    return 0;
  unsigned n = 0;
  size_t pos = 0;
  while ((pos = text.find(from, pos)) != std::string::npos) {
    bool left = pos == 0 || !identChar(text[pos - 1]);
    size_t end = pos + from.size();
    bool right = end >= text.size() || !identChar(text[end]);
    if (left && right) {
      text.replace(pos, from.size(), to);
      pos += to.size();
      ++n;
    } else {
      pos = end;
    }
  }
  return n;
}
} // namespace

void Session::renameInLifts(uint64_t addr, const std::string &from,
                            const std::string &to) {
  if (from == to)
    return;
  std::lock_guard<std::mutex> g(dbMu);
  if (!db)
    return;
  std::vector<std::tuple<std::string, std::string, std::string>> rows;
  sqlite3_stmt *st = nullptr;
  sqlite3_prepare_v2(db, "SELECT key, deps, json FROM lifts", -1, &st, nullptr);
  std::string want = "," + std::to_string(addr) + ",";
  auto col = [&](int i) {
    const unsigned char *t = sqlite3_column_text(st, i);
    return t ? std::string(reinterpret_cast<const char *>(t)) : std::string();
  };
  while (sqlite3_step(st) == SQLITE_ROW) {
    std::string deps = col(1);
    if (deps.find(want) != std::string::npos)
      rows.push_back({col(0), deps, col(2)});
  }
  sqlite3_finalize(st);
  for (auto &[key, deps, json] : rows) {
    if (replaceIdent(json, from, to)) {
      sqlite3_prepare_v2(db, "UPDATE lifts SET json=? WHERE key=?", -1, &st,
                         nullptr);
      sqlite3_bind_text(st, 1, json.c_str(), -1, SQLITE_TRANSIENT);
    } else {
      // The old name is not in the text as such (printed transformed):
      // lift again next time.
      sqlite3_prepare_v2(db, "DELETE FROM lifts WHERE key=?", -1, &st, nullptr);
      sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_step(st);
      sqlite3_finalize(st);
      continue;
    }
    sqlite3_bind_text(st, 2, key.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(st);
    sqlite3_finalize(st);
  }
}

std::optional<std::string> Session::cachedLift(const std::string &key) const {
  std::lock_guard<std::mutex> g(dbMu);
  if (!db)
    return std::nullopt;
  sqlite3_stmt *st = nullptr;
  sqlite3_prepare_v2(db, "SELECT json FROM lifts WHERE key=?", -1, &st, nullptr);
  sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
  std::optional<std::string> out;
  if (sqlite3_step(st) == SQLITE_ROW)
    if (const unsigned char *t = sqlite3_column_text(st, 0))
      out = std::string(reinterpret_cast<const char *>(t));
  sqlite3_finalize(st);
  return out;
}

void Session::storeLift(const std::string &key, uint64_t addr,
                        const std::set<uint64_t> &deps,
                        const std::string &json) {
  std::string d = ",";
  for (uint64_t a : deps)
    d += std::to_string(a) + ",";
  std::lock_guard<std::mutex> g(dbMu);
  if (!db)
    return;
  sqlite3_stmt *st = nullptr;
  sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO lifts VALUES(?,?,?,?)", -1, &st,
                     nullptr);
  sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_int64(st, 2, int64_t(addr));
  sqlite3_bind_text(st, 3, d.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_text(st, 4, json.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_step(st);
  sqlite3_finalize(st);
}

void Session::clearLifts() {
  std::lock_guard<std::mutex> g(dbMu);
  if (db)
    dbExec("DELETE FROM lifts;");
}

void Session::setDataType(uint64_t addr, unsigned size) {
  if (size == kStringType) {
    // UTF-16 when it starts like one ("a\0b\0").
    auto img = image();
    for (const auto &sg : img->segments())
      if (addr >= sg.addr && addr + 4 <= sg.addr + sg.bytes.size()) {
        const uint8_t *p = sg.bytes.data() + (addr - sg.addr);
        if (p[0] >= 0x20 && p[0] < 0x7f && p[1] == 0 && p[2] >= 0x20 &&
            p[2] < 0x7f && p[3] == 0)
          size = kWideStringType;
      }
  }
  if (size != 0 && size != 1 && size != 2 && size != 4 && size != 8 &&
      size != kStringType && size != kWideStringType)
    return;
  {
    std::lock_guard<std::mutex> g(mu);
    if (!size)
      userDataTypes.erase(addr);
    else
      userDataTypes[addr] = size;
  }
  std::lock_guard<std::mutex> g(dbMu);
  if (!db)
    return;
  sqlite3_stmt *st = nullptr;
  if (!size) {
    sqlite3_prepare_v2(db, "DELETE FROM data_types WHERE addr=?", -1, &st,
                       nullptr);
    sqlite3_bind_int64(st, 1, int64_t(addr));
  } else {
    sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO data_types VALUES(?,?)",
                       -1, &st, nullptr);
    sqlite3_bind_int64(st, 1, int64_t(addr));
    sqlite3_bind_int64(st, 2, int64_t(size));
  }
  sqlite3_step(st);
  sqlite3_finalize(st);
}

std::optional<unsigned> Session::dataTypeAt(uint64_t addr) const {
  std::lock_guard<std::mutex> g(mu);
  auto it = userDataTypes.find(addr);
  if (it == userDataTypes.end())
    return std::nullopt;
  return it->second;
}

void Session::setComment(uint64_t addr, const std::string &text) {
  {
    std::lock_guard<std::mutex> g(mu);
    if (text.empty())
      userComments.erase(addr);
    else
      userComments[addr] = text;
  }
  std::lock_guard<std::mutex> g(dbMu);
  if (!db)
    return;
  sqlite3_stmt *st = nullptr;
  if (text.empty()) {
    sqlite3_prepare_v2(db, "DELETE FROM comments WHERE addr=?", -1, &st,
                       nullptr);
    sqlite3_bind_int64(st, 1, int64_t(addr));
  } else {
    sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO comments VALUES(?,?)", -1,
                       &st, nullptr);
    sqlite3_bind_int64(st, 1, int64_t(addr));
    sqlite3_bind_text(st, 2, text.c_str(), -1, SQLITE_TRANSIENT);
  }
  sqlite3_step(st);
  sqlite3_finalize(st);
}

std::map<uint64_t, std::string> Session::names() const {
  std::lock_guard<std::mutex> g(mu);
  return userNames;
}

std::map<uint64_t, std::string> Session::comments() const {
  std::lock_guard<std::mutex> g(mu);
  return userComments;
}

std::string Session::extra(const std::string &key) const {
  std::lock_guard<std::mutex> g(mu);
  auto it = extras.find(key);
  return it == extras.end() ? "" : it->second;
}

void Session::setExtra(const std::string &key, const std::string &json) {
  {
    std::lock_guard<std::mutex> g(mu);
    extras[key] = json;
  }
  std::lock_guard<std::mutex> g(dbMu);
  if (!db)
    return;
  sqlite3_stmt *st = nullptr;
  sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO extra VALUES(?,?)", -1, &st,
                     nullptr);
  sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_bind_text(st, 2, json.c_str(), -1, SQLITE_TRANSIENT);
  sqlite3_step(st);
  sqlite3_finalize(st);
}

//===----------------------------------------------------------------------===//
// Project database
//===----------------------------------------------------------------------===//

Session::~Session() {
  std::lock_guard<std::mutex> g(dbMu);
  if (db)
    sqlite3_close(db);
}

bool Session::dbExec(const char *sql) const {
  char *err = nullptr;
  if (sqlite3_exec(db, sql, nullptr, nullptr, &err) != SQLITE_OK) {
    llvm::errs() << "database: " << (err ? err : "error") << "\n";
    sqlite3_free(err);
    return false;
  }
  return true;
}

void Session::openDatabase() {
  dbPath = filePath + ".kraftwerk.db";
  bool fresh = !llvm::sys::fs::exists(dbPath);
  if (sqlite3_open(dbPath.c_str(), &db) != SQLITE_OK) {
    llvm::errs() << dbPath << ": " << sqlite3_errmsg(db) << "\n";
    sqlite3_close(db);
    db = nullptr;
    return;
  }
  sqlite3_busy_timeout(db, 5000);
  dbExec("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;"
         "CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);"
         "CREATE TABLE IF NOT EXISTS names(addr INTEGER PRIMARY KEY, name TEXT);"
         "CREATE TABLE IF NOT EXISTS comments(addr INTEGER PRIMARY KEY, text TEXT);"
         "CREATE TABLE IF NOT EXISTS var_names(func INTEGER, var TEXT, name TEXT,"
         " PRIMARY KEY(func, var));"
         "CREATE TABLE IF NOT EXISTS data_types(addr INTEGER PRIMARY KEY, size INTEGER);"
         "CREATE TABLE IF NOT EXISTS user_functions(addr INTEGER PRIMARY KEY);"
         "CREATE TABLE IF NOT EXISTS lifts(key TEXT PRIMARY KEY, addr INTEGER,"
         " deps TEXT, json TEXT);"
         "CREATE TABLE IF NOT EXISTS extra(key TEXT PRIMARY KEY, json TEXT);"
         "CREATE TABLE IF NOT EXISTS summaries(conv INTEGER, state INTEGER,"
         " addr INTEGER, int_args INTEGER, fp_args INTEGER, stack_args INTEGER,"
         " returns_rax INTEGER, complete INTEGER, source TEXT,"
         " PRIMARY KEY(conv, state, addr));");
  // Derived data (summaries, stored lifts) belongs to the exact bytes and
  // to the Kraftwerk build that computed it: drop it when either changed.
  // User annotations (names, comments, types, functions) stay.
  auto stampOf = [](const std::string &path) {
    llvm::sys::fs::file_status stat;
    if (llvm::sys::fs::status(path, stat))
      return std::string();
    return std::to_string(stat.getSize()) + ":" +
           std::to_string(stat.getLastModificationTime()
                              .time_since_epoch()
                              .count());
  };
  // Stored lifts and summaries stay valid while the binary, the Kraftwerk
  // version and the format of stored lifts stay the same (not tied to the
  // executable: a rebuild must not throw away every stored lift; F5 lifts
  // again). Bump kLiftFormat when lifter output changes in a way stored
  // results must not survive.
  constexpr int kLiftFormat = 1;
  std::string stamp = stampOf(filePath) + "|" + kraftwerk::kVersion + "|lift-format " + std::to_string(kLiftFormat);
  std::string old;
  {
    sqlite3_stmt *st = nullptr;
    sqlite3_prepare_v2(db, "SELECT value FROM meta WHERE key='file'", -1, &st,
                       nullptr);
    if (sqlite3_step(st) == SQLITE_ROW)
      old = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
    sqlite3_finalize(st);
  }
  if (!old.empty() && old != stamp)
    dbExec("DELETE FROM summaries; DELETE FROM lifts;");
  {
    sqlite3_stmt *st = nullptr;
    sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO meta VALUES('file', ?)", -1,
                       &st, nullptr);
    sqlite3_bind_text(st, 1, stamp.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(st);
    sqlite3_finalize(st);
  }

  auto text = [](sqlite3_stmt *st, int i) {
    const unsigned char *t = sqlite3_column_text(st, i);
    return t ? std::string(reinterpret_cast<const char *>(t)) : std::string();
  };
  sqlite3_stmt *st = nullptr;
  sqlite3_prepare_v2(db, "SELECT addr, name FROM names", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW)
    userNames[uint64_t(sqlite3_column_int64(st, 0))] = text(st, 1);
  sqlite3_finalize(st);
  sqlite3_prepare_v2(db, "SELECT addr, text FROM comments", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW)
    userComments[uint64_t(sqlite3_column_int64(st, 0))] = text(st, 1);
  sqlite3_finalize(st);
  sqlite3_prepare_v2(db, "SELECT func, var, name FROM var_names", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW)
    userVarNames[uint64_t(sqlite3_column_int64(st, 0))][text(st, 1)] = text(st, 2);
  sqlite3_finalize(st);
  sqlite3_prepare_v2(db, "SELECT addr FROM user_functions", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW)
    userFunctions.insert(uint64_t(sqlite3_column_int64(st, 0)));
  sqlite3_finalize(st);
  sqlite3_prepare_v2(db, "SELECT addr, size FROM data_types", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW)
    userDataTypes[uint64_t(sqlite3_column_int64(st, 0))] =
        unsigned(sqlite3_column_int64(st, 1));
  sqlite3_finalize(st);
  sqlite3_prepare_v2(db, "SELECT key, json FROM extra", -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW)
    extras[text(st, 0)] = text(st, 1);
  sqlite3_finalize(st);
  sqlite3_prepare_v2(db,
                     "SELECT conv, state, addr, int_args, fp_args, stack_args,"
                     " returns_rax, complete, source FROM summaries",
                     -1, &st, nullptr);
  while (sqlite3_step(st) == SQLITE_ROW) {
    CallSummary c;
    c.intArgs = unsigned(sqlite3_column_int(st, 3));
    c.fpArgs = unsigned(sqlite3_column_int(st, 4));
    c.stackArgs = unsigned(sqlite3_column_int(st, 5));
    // returns_rax: 0 nothing, 1 rax, 2 a 64-bit pair (r0:r1, eax:edx),
    // 32/64 float/double in xmm0.
    int ret = sqlite3_column_int(st, 6);
    c.returnsRax = ret == 1 || ret == 2;
    c.returnsPair = ret == 2;
    c.returnsFP = ret == 32 || ret == 64 ? unsigned(ret) : 0;
    c.complete = sqlite3_column_int(st, 7);
    c.source = text(st, 8);
    sums[{sqlite3_column_int(st, 0), sqlite3_column_int(st, 1)}]
        [uint64_t(sqlite3_column_int64(st, 2))] = c;
  }
  sqlite3_finalize(st);
  if (fresh)
    importLegacyJson();
}

/// Names and comments from the JSON sidecar of earlier versions.
void Session::importLegacyJson() {
  auto buf = llvm::MemoryBuffer::getFile(filePath + ".kraftwerk.json");
  if (!buf)
    return;
  auto v = llvm::json::parse((*buf)->getBuffer());
  if (!v) {
    llvm::consumeError(v.takeError());
    return;
  }
  const llvm::json::Object *root = v->getAsObject();
  if (!root)
    return;
  auto readMap = [&](llvm::StringRef key, bool names) {
    if (const llvm::json::Object *o = root->getObject(key))
      for (auto &[k, val] : *o) {
        uint64_t a;
        llvm::StringRef ks = k;
        ks.consume_front("0x");
        if (!ks.getAsInteger(16, a))
          if (auto str = val.getAsString()) {
            if (names)
              setName(a, str->str());
            else
              setComment(a, str->str());
          }
      }
  };
  readMap("names", true);
  readMap("comments", false);
  if (const llvm::json::Object *o = root->getObject("extra"))
    for (auto &[k, val] : *o) {
      std::string t;
      llvm::raw_string_ostream os(t);
      os << val;
      setExtra(k.str(), t);
    }
}

std::optional<CallSummary> Session::summary(x86::Convention conv,
                                            uint64_t addr) const {
  std::lock_guard<std::mutex> g(mu);
  auto it = sums.find({int(conv), imageState});
  if (it == sums.end())
    return std::nullopt;
  auto s = it->second.find(addr);
  if (s == it->second.end())
    return std::nullopt;
  return s->second;
}

std::map<uint64_t, CallSummary> Session::summaries(x86::Convention conv) const {
  std::lock_guard<std::mutex> g(mu);
  auto it = sums.find({int(conv), imageState});
  return it == sums.end() ? std::map<uint64_t, CallSummary>{} : it->second;
}

void Session::setSummaries(
    x86::Convention conv,
    const std::vector<std::pair<uint64_t, CallSummary>> &list) {
  int state;
  {
    std::lock_guard<std::mutex> g(mu);
    state = imageState;
    auto &m = sums[{int(conv), state}];
    for (auto &[a, c] : list)
      m[a] = c;
  }
  std::lock_guard<std::mutex> g(dbMu);
  if (!db || list.empty())
    return;
  dbExec("BEGIN;");
  sqlite3_stmt *st = nullptr;
  sqlite3_prepare_v2(db,
                     "INSERT OR REPLACE INTO summaries VALUES(?,?,?,?,?,?,?,?,?)",
                     -1, &st, nullptr);
  for (auto &[a, c] : list) {
    sqlite3_bind_int(st, 1, int(conv));
    sqlite3_bind_int(st, 2, state);
    sqlite3_bind_int64(st, 3, int64_t(a));
    sqlite3_bind_int(st, 4, int(c.intArgs));
    sqlite3_bind_int(st, 5, int(c.fpArgs));
    sqlite3_bind_int(st, 6, int(c.stackArgs));
    sqlite3_bind_int(st, 7, c.returnsRax ? (c.returnsPair ? 2 : 1)
                                         : int(c.returnsFP));
    sqlite3_bind_int(st, 8, c.complete);
    sqlite3_bind_text(st, 9, c.source.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(st);
    sqlite3_reset(st);
  }
  sqlite3_finalize(st);
  dbExec("COMMIT;");
}

void Session::clearSummaries() {
  {
    std::lock_guard<std::mutex> g(mu);
    sums.erase({0, imageState});
    sums.erase({1, imageState});
    sums.erase({2, imageState});
  }
  std::lock_guard<std::mutex> g(dbMu);
  if (db)
    dbExec("DELETE FROM summaries;");
}

//===----------------------------------------------------------------------===//
// Indexes
//===----------------------------------------------------------------------===//

void Session::buildFunctions() {
  if (functionsBuilt)
    return;
  auto img = image();
  funcs.clear();
  for (uint64_t a : img->functions()) {
    FunctionExtent ext = disasm.walk(*img, a, 5000);
    FunctionInfo f;
    f.addr = a;
    f.size = ext.end - a;
    f.instructions = ext.instructions.size();
    f.name = displayName(a);
    funcs.push_back(std::move(f));
  }
  // User-named addresses and functions the user defined (p) that are not
  // known starts count as functions.
  std::set<uint64_t> extra;
  for (auto &[a, n] : names())
    extra.insert(a);
  {
    std::lock_guard<std::mutex> g(mu);
    extra.insert(userFunctions.begin(), userFunctions.end());
  }
  for (uint64_t a : extra)
    if (img->isExecutable(a) &&
        !std::binary_search(img->functions().begin(), img->functions().end(),
                            a)) {
      FunctionExtent ext = disasm.walk(*img, a, 5000);
      funcs.push_back({a, ext.end - a, unsigned(ext.instructions.size()),
                       displayName(a)});
    }
  // Direct call targets are functions too (stripped binaries know only
  // their entry point): closed over the call graph from the known starts.
  {
    std::set<uint64_t> known;
    for (const FunctionInfo &f : funcs)
      known.insert(f.addr);
    std::vector<uint64_t> work(known.begin(), known.end());
    while (!work.empty() && funcs.size() < 500000) {
      uint64_t a = work.back();
      work.pop_back();
      FunctionExtent ext = disasm.walk(*img, a, 5000);
      for (uint64_t c : ext.calls) {
        if (!img->isExecutable(c) || !known.insert(c).second)
          continue;
        FunctionExtent ce = disasm.walk(*img, c, 5000);
        funcs.push_back({c, ce.end - c, unsigned(ce.instructions.size()),
                         displayName(c)});
        work.push_back(c);
      }
    }
  }
  llvm::sort(funcs, [](auto &x, auto &y) { return x.addr < y.addr; });
  functionsBuilt = true;
}

std::optional<FunctionInfo> Session::createFunction(uint64_t addr) {
  auto img = image();
  if (!img->isExecutable(addr))
    return std::nullopt;
  {
    std::lock_guard<std::mutex> g(mu);
    userFunctions.insert(addr);
  }
  {
    std::lock_guard<std::mutex> g(dbMu);
    if (db) {
      sqlite3_stmt *st = nullptr;
      sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO user_functions VALUES(?)",
                         -1, &st, nullptr);
      sqlite3_bind_int64(st, 1, int64_t(addr));
      sqlite3_step(st);
      sqlite3_finalize(st);
    }
  }
  std::lock_guard<std::mutex> g(indexMu);
  functionsBuilt = xrefsBuilt = false;
  buildFunctions();
  for (const FunctionInfo &f : funcs)
    if (f.addr == addr)
      return f;
  return std::nullopt;
}

std::vector<FunctionInfo> Session::functions() {
  std::lock_guard<std::mutex> g(indexMu);
  buildFunctions();
  return funcs;
}

std::optional<uint64_t> Session::functionContaining(uint64_t addr) {
  std::lock_guard<std::mutex> g(indexMu);
  buildFunctions();
  auto it = std::upper_bound(
      funcs.begin(), funcs.end(), addr,
      [](uint64_t a, const FunctionInfo &f) { return a < f.addr; });
  // Walk back a few entries: extents can overlap (shared tails).
  for (int i = 0; i < 8 && it != funcs.begin(); ++i) {
    --it;
    if (addr >= it->addr && addr < it->addr + std::max<uint64_t>(it->size, 1))
      return it->addr;
  }
  return std::nullopt;
}

void Session::buildXrefs() {
  if (xrefsBuilt)
    return;
  buildFunctions();
  auto img = image();
  xrefs.clear();
  bool a64 = img->arch() == BinaryImage::Arch::AArch64;
  auto mapped = [&](uint64_t t) { return !img->bytesAt(t).empty(); };
  for (const FunctionInfo &f : funcs) {
    FunctionExtent ext = disasm.walk(*img, f.addr, 5000);
    // AArch64: adrp gives a page; the add / ldr / str with an offset on the
    // same register that follows gives the address (string and global
    // references). Per function, in address order: an index for xrefs, not
    // a data-flow analysis.
    std::map<std::string, uint64_t> pages;
    for (uint64_t a : ext.instructions) {
      Insn in = disasm.decode(*img, a);
      if (in.target) {
        XrefKind k = in.kind == Insn::Kind::Call ? XrefKind::Call
                                                 : XrefKind::Jump;
        xrefs[*in.target].push_back({a, f.addr, k});
      }
      if (a64) {
        llvm::StringRef t = in.text;
        llvm::StringRef mn = t.split(' ').first;
        llvm::SmallVector<llvm::StringRef, 4> ops;
        t.split(' ').second.split(ops, ',');
        for (llvm::StringRef &o : ops)
          o = o.trim();
        auto num = [](llvm::StringRef x, uint64_t &v) {
          x = x.trim().ltrim('#').rtrim(']');
          return !x.getAsInteger(0, v);
        };
        if (mn == "adrp" && in.memRef && !ops.empty()) {
          pages[ops[0].str()] = *in.memRef;
          continue;
        }
        uint64_t off;
        if (mn == "add" && ops.size() == 3) {
          if (auto it = pages.find(ops[1].str()); it != pages.end() && num(ops[2], off)) {
            uint64_t r = it->second + off;
            if (mapped(r))
              xrefs[r].push_back({a, f.addr, XrefKind::Data});
          }
        } else if ((mn.starts_with("ldr") || mn.starts_with("str")) && ops.size() >= 3 &&
                   ops[1].starts_with("[")) {
          llvm::StringRef base = ops[1].drop_front();
          if (auto it = pages.find(base.str()); it != pages.end() && num(ops[2], off)) {
            uint64_t r = it->second + off;
            if (mapped(r))
              xrefs[r].push_back({a, f.addr, XrefKind::Data});
          }
        }
        if (!ops.empty() && mn != "str" && !mn.starts_with("st") && !mn.starts_with("b") &&
            !mn.starts_with("cmp") && !mn.starts_with("tst"))
          pages.erase(ops[0].str()); // the register was overwritten
        if (in.memRef && mn != "adrp")
          xrefs[*in.memRef].push_back({a, f.addr, XrefKind::Data});
        continue;
      }
      if (in.memRef)
        xrefs[*in.memRef].push_back({a, f.addr, XrefKind::Data});
      if (in.absRef && mapped(*in.absRef))
        xrefs[*in.absRef].push_back({a, f.addr, XrefKind::Data});
    }
  }
  for (auto &[t, v] : xrefs) {
    llvm::sort(v, [](auto &x, auto &y) { return x.from < y.from; });
    v.erase(std::unique(v.begin(), v.end(),
                        [](auto &x, auto &y) { return x.from == y.from; }),
            v.end());
  }
  xrefsBuilt = true;
}

std::vector<Xref> Session::xrefsTo(uint64_t addr) {
  std::lock_guard<std::mutex> g(indexMu);
  buildXrefs();
  auto it = xrefs.find(addr);
  return it == xrefs.end() ? std::vector<Xref>{} : it->second;
}

std::vector<StringRefInfo> Session::strings() {
  std::lock_guard<std::mutex> g(indexMu);
  if (stringsBuilt)
    return strs;
  strs.clear();
  auto img = image();
  auto printable = [](uint8_t c) {
    return (c >= 0x20 && c < 0x7f) || c == '\t' || c == '\n' || c == '\r';
  };
  for (const auto &seg : img->segments()) {
    const auto &b = seg.bytes;
    // ASCII
    for (size_t i = 0; i < b.size();) {
      size_t j = i;
      while (j < b.size() && printable(b[j]))
        ++j;
      if (j - i >= 5 && (j == b.size() || b[j] == 0))
        strs.push_back(
            {seg.addr + i, std::string(b.begin() + i, b.begin() + j), false});
      i = j + 1;
    }
    // UTF-16LE (ASCII range)
    for (size_t i = 0; i + 1 < b.size();) {
      size_t j = i;
      while (j + 1 < b.size() && printable(b[j]) && b[j + 1] == 0)
        j += 2;
      if ((j - i) / 2 >= 5) {
        std::string t;
        for (size_t k = i; k < j; k += 2)
          t += char(b[k]);
        strs.push_back({seg.addr + i, std::move(t), true});
        i = j;
      } else {
        i += 2;
      }
    }
  }
  llvm::sort(strs, [](auto &x, auto &y) { return x.addr < y.addr; });
  strIndex.clear();
  for (size_t i = 0; i < strs.size(); ++i)
    strIndex.emplace(strs[i].addr, i);
  stringsBuilt = true;
  return strs;
}

std::optional<StringRefInfo> Session::stringAt(uint64_t addr) {
  strings();
  std::lock_guard<std::mutex> g(indexMu);
  auto it = strIndex.find(addr);
  if (it == strIndex.end())
    return std::nullopt;
  return strs[it->second];
}

bool Session::hasDataRef(uint64_t addr) {
  std::lock_guard<std::mutex> g(indexMu);
  buildXrefs();
  auto it = xrefs.find(addr);
  if (it == xrefs.end())
    return false;
  for (const Xref &x : it->second)
    if (x.kind == XrefKind::Data)
      return true;
  return false;
}

namespace {
std::string quoteForListing(llvm::StringRef s) {
  std::string out = "\"";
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
  return out + "\"";
}
} // namespace

std::vector<Insn> Session::listingBefore(uint64_t addr, unsigned count) {
  auto img = image();
  const auto &segs = img->segments();
  // The segment the items end in: the one holding addr - 1.
  const BinaryImage::Segment *seg = nullptr;
  for (const auto &sg : segs)
    if (addr > sg.addr && addr <= sg.addr + sg.bytes.size())
      seg = &sg;
  if (!seg) {
    // addr starts a segment (or lies in a gap): the end of the segment
    // before it.
    for (const auto &sg : segs)
      if (sg.addr + sg.bytes.size() <= addr &&
          (!seg || sg.addr > seg->addr))
        seg = &sg;
    if (!seg)
      return {};
    addr = seg->addr + seg->bytes.size();
  }
  uint64_t span = std::max<uint64_t>(64, uint64_t(count) * (seg->executable ? 6 : 8));
  for (unsigned grow = 0; grow < 4; ++grow, span *= 4) {
    uint64_t base = addr - std::min<uint64_t>(span, addr - seg->addr);
    // Variable-length code: some start lines up (x86 resynchronizes within
    // a few instructions); 4-byte code and data need one try.
    unsigned tries = base == seg->addr ? 1 : 16;
    for (unsigned t = 0; t < tries && base + t < addr; ++t) {
      auto items = listing(base + t, 1u << 20, addr);
      if (items.empty())
        continue;
      const Insn &last = items.back();
      if (last.addr + last.length != addr)
        continue;
      if (items.size() > count)
        items.erase(items.begin(), items.end() - count);
      if (items.size() >= count || base == seg->addr)
        return items;
      break; // too few items: look further back
    }
    if (base == seg->addr)
      break;
  }
  return {};
}

std::vector<Insn> Session::listing(uint64_t addr, unsigned count,
                                   uint64_t stop) {
  auto img = image();
  strings(); // build the string index before taking the lock below
  std::vector<Insn> out;
  const BinaryImage::Segment *seg = nullptr;
  auto segFor = [&](uint64_t a) -> const BinaryImage::Segment * {
    for (const auto &s : img->segments())
      if (a >= s.addr && a < s.addr + s.bytes.size())
        return &s;
    return nullptr;
  };
  // Next string start or user-defined data item at or after `a` (to stop
  // folding runs before it).
  auto nextString = [&](uint64_t a) -> uint64_t {
    uint64_t next = ~0ull;
    {
      std::lock_guard<std::mutex> g(indexMu);
      auto it = strIndex.lower_bound(a);
      if (it != strIndex.end())
        next = it->first;
    }
    std::lock_guard<std::mutex> g(mu);
    auto it = userDataTypes.lower_bound(a);
    if (it != userDataTypes.end())
      next = std::min(next, it->first);
    return next;
  };
  // A user-defined item starts in (lo, hi): automatic items give way.
  auto userItemIn = [&](uint64_t lo, uint64_t hi) {
    std::lock_guard<std::mutex> g(mu);
    auto it = userDataTypes.upper_bound(lo);
    return it != userDataTypes.end() && it->first < hi;
  };
  uint64_t a = addr;
  while (out.size() < count && a < stop) {
    if (!seg || a < seg->addr || a >= seg->addr + seg->bytes.size())
      seg = segFor(a);
    if (!seg) {
      // An unmapped gap: go on with the next segment.
      const BinaryImage::Segment *next = nullptr;
      for (const auto &sg : img->segments())
        if (sg.addr > a && !sg.bytes.empty() && (!next || sg.addr < next->addr))
          next = &sg;
      if (!next || next->addr >= stop)
        break;
      a = next->addr;
      seg = next;
    }
    uint64_t segEnd = std::min(seg->addr + seg->bytes.size(), stop);
    const uint8_t *p = seg->bytes.data() + (a - seg->addr);
    uint64_t avail = segEnd - a;

    // A string the user defined (a), up to its terminator.
    if (auto ty = dataTypeAt(a);
        ty && !seg->executable && (*ty == kStringType || *ty == kWideStringType)) {
      bool wide = *ty == kWideStringType;
      unsigned unit = wide ? 2 : 1;
      std::string text;
      uint64_t len = 0;
      bool term = false;
      while (len + unit <= avail && len < 0x10000) {
        uint32_t ch = p[len] | (wide ? uint32_t(p[len + 1]) << 8 : 0);
        len += unit;
        if (!ch) {
          term = true;
          break;
        }
        text += ch < 0x80 ? char(ch) : '?';
      }
      Insn d;
      d.addr = a;
      d.kind = Insn::Kind::Data;
      d.length = unsigned(len);
      d.mnemonic = wide ? "du" : "db";
      d.text = d.mnemonic + " " + quoteForListing(text) + (term ? ", 0" : "");
      d.bytes.assign(p, p + std::min<uint64_t>(len, 16));
      out.push_back(std::move(d));
      a += len;
      continue;
    }
    // A data item the user defined (d cycles db/dw/dd/dq, u undefines).
    if (auto size = dataTypeAt(a); size && !seg->executable && *size <= avail) {
      Insn d;
      d.addr = a;
      d.kind = Insn::Kind::Data;
      d.length = *size;
      uint64_t v = 0;
      for (unsigned j = 0; j < *size; ++j)
        v |= uint64_t(p[j]) << (8 * j);
      static const char *const kNames[] = {"", "db", "dw", "", "dd",
                                           "", "",   "", "dq"};
      d.mnemonic = kNames[*size];
      d.text = llvm::formatv("{0} {1:x}", d.mnemonic, v).str();
      if (*size == 8 && v && segFor(v))
        d.memRef = v;
      else if (*size == 1 && p[0] >= 0x20 && p[0] < 0x7f)
        d.text += std::string("    ; '") + char(p[0]) + "'";
      d.bytes.assign(p, p + *size);
      out.push_back(std::move(d));
      a += *size;
      continue;
    }
    // A detected string (in code only where referenced or asked for).
    if (auto str = stringAt(a);
        str && (!seg->executable || a == addr || hasDataRef(a)) &&
        (str->wide ? 2 : 1) * str->text.size() <= avail &&
        !userItemIn(a, a + (str->wide ? 2 : 1) * (str->text.size() + 1))) {
      Insn d;
      d.addr = a;
      d.kind = Insn::Kind::Data;
      uint64_t n = str->text.size();
      uint64_t len = str->wide ? 2 * n : n;
      bool term = len + (str->wide ? 2 : 1) <= avail &&
                  p[len] == 0 && (!str->wide || p[len + 1] == 0);
      if (term)
        len += str->wide ? 2 : 1;
      d.length = unsigned(len);
      d.mnemonic = str->wide ? "du" : "db";
      d.text = d.mnemonic + " " + quoteForListing(str->text) + (term ? ", 0" : "");
      d.bytes.assign(p, p + std::min<uint64_t>(len, 16));
      out.push_back(std::move(d));
      a += len;
      continue;
    }
    if (seg->executable) {
      Insn in = disasm.decode(*img, a);
      a += in.length;
      out.push_back(std::move(in));
      continue;
    }
    Insn d;
    d.addr = a;
    d.kind = Insn::Kind::Data;
    // Pointer into the image.
    if (a % 8 == 0 && avail >= 8 && !userItemIn(a, a + 8)) {
      uint64_t v = 0;
      for (int j = 0; j < 8; ++j)
        v |= uint64_t(p[j]) << (8 * j);
      if (v && segFor(v)) {
        d.length = 8;
        d.mnemonic = "dq";
        d.text = llvm::formatv("dq {0:x}", v).str();
        d.memRef = v;
        d.bytes.assign(p, p + 8);
        out.push_back(std::move(d));
        a += 8;
        continue;
      }
    }
    // Aligned 32-bit value: an RVA into the image (PE tables), or a small
    // integer (upper byte zero).
    if (a % 4 == 0 && avail >= 4 && (p[0] | p[1] | p[2] | p[3]) &&
        !userItemIn(a, a + 4)) {
      uint32_t v = uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 |
                   uint32_t(p[3]) << 24;
      uint64_t base = imageBase();
      bool rva = pe && base && v >= 0x1000 && segFor(base + v);
      if (rva || p[3] == 0) {
        d.length = 4;
        d.mnemonic = "dd";
        if (rva) {
          d.text = llvm::formatv("dd rva {0:x}", base + v).str();
          d.memRef = base + v;
        } else {
          d.text = llvm::formatv("dd {0:x}", v).str();
        }
        d.bytes.assign(p, p + 4);
        out.push_back(std::move(d));
        a += 4;
        continue;
      }
    }
    // Run of zeros, folded up to the next string or the end of the segment.
    if (p[0] == 0) {
      uint64_t stop = std::min(segEnd, nextString(a + 1));
      uint64_t n = 1;
      while (a + n < stop && p[n] == 0 && n < 0x100000)
        ++n;
      if (n >= 4) {
        // Keep pointers visible: end the run at an 8-aligned non-zero qword.
        d.length = unsigned(n);
        d.mnemonic = "db";
        d.text = llvm::formatv("db {0:x} dup(0)", n).str();
        d.bytes.assign(p, p + std::min<uint64_t>(n, 8));
        out.push_back(std::move(d));
        a += n;
        continue;
      }
    }
    d.length = 1;
    d.mnemonic = "db";
    d.text = llvm::formatv("db 0x{0:x-2}", p[0]).str();
    if (p[0] >= 0x20 && p[0] < 0x7f)
      d.text += std::string("    ; '") + char(p[0]) + "'";
    d.bytes = {p[0]};
    out.push_back(std::move(d));
    a += 1;
  }
  return out;
}
