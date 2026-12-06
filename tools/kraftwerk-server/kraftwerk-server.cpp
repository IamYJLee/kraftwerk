//===- kraftwerk-server.cpp - Kraftwerk Studio backend ---------------------===//
//
//   kraftwerk-server [BINARY] [--port=8765] [--web=web/dist]
//                    [--llm=http://127.0.0.1:8080/v1] [--model=NAME]
//
// Serves the web UI (docs/webui.md) and its JSON API on 127.0.0.1: binary
// browsing, lift jobs and the agent loop against a local OpenAI-compatible
// LLM endpoint (llama.cpp's llama-server).
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Service/Analysis.h"
#include "kraftwerk/Support/Copyright.h"
#include "kraftwerk/Service/DexSession.h"
#include "kraftwerk/Service/DexTools.h"
#include "kraftwerk/Service/JsSession.h"
#include "kraftwerk/Service/JsTools.h"
#include "kraftwerk/Service/WasmSession.h"
#include "kraftwerk/Service/WasmTools.h"
#include "kraftwerk/Service/VarNames.h"
#include "kraftwerk/Service/JNI.h"
#include "kraftwerk/Service/Disassembler.h"
#include "kraftwerk/Service/LiftPipeline.h"
#include "kraftwerk/Service/Patcher.h"
#include "kraftwerk/Service/Session.h"
#include "kraftwerk/Service/CVE.h"
#include "kraftwerk/Service/Tools.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include "httplib.h"
#ifdef _WIN32
#undef pascal
#undef small
#endif
#include "llvm/Demangle/Demangle.h"
#include "kraftwerk/Service/Prototypes.h"

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

using namespace kraftwerk;
using namespace kraftwerk::service;
namespace json = llvm::json;
using llvm::formatv;

static llvm::cl::opt<std::string> inputFile(llvm::cl::Positional,
                                            llvm::cl::Optional,
                                            llvm::cl::desc("[binary]"));
static llvm::cl::opt<unsigned> port("port", llvm::cl::init(8765),
                                    llvm::cl::desc("port on 127.0.0.1"));
static llvm::cl::opt<std::string> host(
    "host", llvm::cl::init("127.0.0.1"),
    llvm::cl::desc("address to listen on (keep it local: the API reads and "
                   "writes files)"));
static llvm::cl::opt<std::string> webDir(
    "web", llvm::cl::init(""),
    llvm::cl::desc("directory of the built frontend (web/dist)"));
static llvm::cl::opt<std::string> llmEndpoint(
    "llm", llvm::cl::init("http://127.0.0.1:8080/v1"),
    llvm::cl::desc("OpenAI-compatible endpoint (llama-server)"));
static llvm::cl::opt<std::string> llmModel("model", llvm::cl::init(""),
                                           llvm::cl::desc("model name"));
// One-shot modes (tests, scripts): run, print, exit without serving.
static llvm::cl::opt<std::string> oneTool(
    "tool", llvm::cl::desc("run one agent tool on BINARY and print its output"));
static llvm::cl::opt<std::string> oneToolArgs(
    "tool-args", llvm::cl::init("{}"),
    llvm::cl::desc("JSON arguments for --tool"));
static llvm::cl::opt<std::string> oneCfg(
    "cfg", llvm::cl::desc("print the graph view's basic blocks of this "
                          "function (address or name) as JSON and exit"));
static llvm::cl::opt<bool> snapshotOpt(
    "snapshot",
    llvm::cl::desc("treat binaries as memory snapshots (dumps): memory a "
                   "function does not write keeps the image's bytes, "
                   "writable or not"));
static llvm::cl::opt<std::string> sliceOpt(
    "slice", llvm::cl::desc("universal (fat) Mach-O files: the slice to load (arm64, arm64e, x86_64, ...); default arm64, then arm64e, then x86_64"));
static llvm::cl::opt<bool> oneCfgResolve(
    "cfg-resolve", llvm::cl::desc("with --cfg: lift with resolution first "
                                  "and include its decisions"));
static llvm::cl::opt<bool> oneCfgMBA(
    "cfg-mba", llvm::cl::desc("with --cfg-resolve: prove opaque predicates"));
static llvm::cl::opt<bool> oneNameAll(
    "name-all",
    llvm::cl::desc("run the agent naming job (DEX: classes and methods; "
                   "options as JSON in --tool-args) and print what was named"));
static llvm::cl::opt<bool> oneAnalyze(
    "analyze", llvm::cl::desc("analyze every function of BINARY and print "
                              "the signatures"));
static llvm::cl::opt<std::string> onePatch(
    "patch", llvm::cl::desc("comma-separated functions (names or 0x...) to "
                            "recompile into a patched copy of BINARY"));
static llvm::cl::opt<bool> onePatchWipe(
    "patch-wipe", llvm::cl::desc("with --patch: wipe the original code"));
static llvm::cl::opt<std::string> onePatchOut(
    "patch-out", llvm::cl::desc("with --patch: output path"));

namespace {

std::string hex(uint64_t v) { return formatv("{0:x}", v).str(); }

std::optional<uint64_t> parseAddr(llvm::StringRef s) {
  s = s.trim();
  uint64_t a;
  if (s.consume_front("0x") || s.consume_front("0X")) {
    if (!s.getAsInteger(16, a))
      return a;
    return std::nullopt;
  }
  if (!s.getAsInteger(16, a))
    return a;
  return std::nullopt;
}

void sendJson(httplib::Response &res, json::Value v, int status = 200) {
  std::string s;
  llvm::raw_string_ostream os(s);
  os << v;
  res.status = status;
  res.set_content(s, "application/json");
}

void sendError(httplib::Response &res, const std::string &msg,
               int status = 400) {
  sendJson(res, json::Object{{"error", msg}}, status);
}

std::optional<json::Object> parseBody(const httplib::Request &req,
                                      httplib::Response &res) {
  auto v = json::parse(req.body.empty() ? "{}" : req.body);
  if (!v) {
    sendError(res, "invalid JSON: " + llvm::toString(v.takeError()));
    return std::nullopt;
  }
  if (auto *o = v->getAsObject())
    return std::move(*o);
  sendError(res, "expected a JSON object");
  return std::nullopt;
}

/// Resolution decisions of a lift, for the graph view.
json::Object resolutionJson(const x86::ResolveStats &st) {
  json::Array branches, indirect;
  for (auto &[at, taken] : st.branchTaken)
    branches.push_back(json::Object{{"at", hex(at)},
                                    {"taken", hex(taken)},
                                    {"proven", st.branchProven.count(at) > 0}});
  for (auto &[at, targets] : st.indirectTargets) {
    json::Array t;
    for (uint64_t x : targets)
      t.push_back(hex(x));
    indirect.push_back(json::Object{{"at", hex(at)}, {"targets", std::move(t)}});
  }
  return json::Object{{"branches", std::move(branches)},
                      {"indirect", std::move(indirect)}};
}

json::Value viewJson(const TextView &v) {
  json::Array addrs;
  for (uint64_t a : v.lineAddrs)
    addrs.push_back(a ? hex(a) : std::string());
  return json::Object{{"text", v.text}, {"addrs", std::move(addrs)}};
}

json::Value insnJson(Session &s, const Insn &in,
                     const std::map<uint64_t, std::string> &comments) {
  static const char *kinds[] = {"other", "jump",  "cjump", "call",
                                "ret",   "ijump", "icall", "invalid", "trap", "data"};
  json::Object o{{"addr", hex(in.addr)},
                 {"len", in.length},
                 {"bytes", llvm::toHex(in.bytes, /*LowerCase=*/true)},
                 {"text", in.text},
                 {"mnemonic", in.mnemonic},
                 {"kind", kinds[int(in.kind)]}};
  if (in.target) {
    o["target"] = hex(*in.target);
    std::string n = s.nameAt(*in.target);
    if (!n.empty())
      o["targetName"] = n;
  }
  if (in.memRef) {
    o["ref"] = hex(*in.memRef);
    std::string n = s.nameAt(*in.memRef);
    if (!n.empty())
      o["refName"] = n;
  }
  std::string label = s.nameAt(in.addr);
  if (!label.empty())
    o["label"] = label;
  auto c = comments.find(in.addr);
  if (c != comments.end()) {
    o["comment"] = c->second;
  } else {
    // Calls and jumps through an import slot, or to an import thunk (a
    // function that is only `jmp [slot]`): the import's prototype.
    std::optional<std::string> imp;
    if (in.memRef)
      imp = s.image()->importAt(*in.memRef);
    if (!imp && in.target) {
      auto &th = s.image()->importThunks();
      if (auto it = th.find(*in.target); it != th.end())
        imp = it->second;
    }
    if (imp) {
      x86::Convention conv =
          s.defaultConvention();
      if (auto p = PrototypeDB::forConvention(conv).function(*imp))
        o["comment"] = p->text();
    }
  }
  return o;
}

//===----------------------------------------------------------------------===//
// Server state
//===----------------------------------------------------------------------===//

struct Job {
  std::atomic<bool> cancel{false};
  AnalysisProgress callees; // callee summaries before the lift
  std::atomic<bool> done{false};
  uint64_t addr = 0;
  std::chrono::steady_clock::time_point started;
  LiftResult result;
  /// The finished response, from the project database (a stored lift).
  std::string stored;
  /// The lift's key (address and options): a second request for a running
  /// key joins this job. The function's name for the jobs list.
  std::string key, name;
};

json::Object liftResultJson(const Job &job);

struct AgentConfig {
  std::string endpoint;
  std::string model;
  double temperature = 0.2;
  unsigned maxSteps = 24;
  unsigned maxToolChars = 8000;
  std::string apiKey;
};

struct State {
  std::mutex mu;
  std::shared_ptr<Session> session;
  std::shared_ptr<DexSession> dex; // a DEX/APK instead of a native binary
  std::shared_ptr<JsSession> js;   // a JavaScript file
  std::shared_ptr<WasmSession> wasm; // a WebAssembly module
  std::map<std::string, std::shared_ptr<Job>> jobs;
  std::deque<std::string> jobOrder;
  unsigned nextJob = 1;
  AgentConfig agent;
  ResultStore results;
  std::atomic<bool> agentCancel{false};
  std::shared_ptr<AnalysisProgress> analysis; // whole-binary analysis
  std::shared_ptr<struct NamingJob> naming;   // agent naming of all functions
  std::shared_ptr<struct PatchJob> patch;      // recompiling into the binary
  x86::Convention analysisConv = x86::Convention::Win64;

  std::shared_ptr<Session> current() {
    std::lock_guard<std::mutex> g(mu);
    return session;
  }
  std::shared_ptr<DexSession> currentDex() {
    std::lock_guard<std::mutex> g(mu);
    return dex;
  }
  std::shared_ptr<JsSession> currentJs() {
    std::lock_guard<std::mutex> g(mu);
    return js;
  }
  std::shared_ptr<WasmSession> currentWasm() {
    std::lock_guard<std::mutex> g(mu);
    return wasm;
  }
};

State state;

json::Value sessionJson(Session &s) {
  auto img = s.image();
  json::Array segs;
  for (const auto &seg : img->segments())
    segs.push_back(json::Object{{"addr", hex(seg.addr)},
                                {"name", seg.name},
                                {"size", int64_t(seg.bytes.size())},
                                {"exec", seg.executable},
                                {"write", seg.writable}});
  auto loader = s.loaderRun();
  json::Object o{{"path", s.path()},
                 {"name", llvm::sys::path::filename(s.path()).str()},
                 {"format", s.isPE() ? "PE" : img->isMachO() ? "Mach-O" : "ELF"},
                 {"abi", s.defaultAbi()},
                 {"entry", hex(img->entryPoint())},
                 {"base", hex(s.imageBase())},
                 {"functions", int64_t(img->functions().size())},
                 {"imports", int64_t(img->importSlots().size())},
                 {"snapshot", img->isSnapshot()},
                 {"segments", std::move(segs)}};
  {
    json::Array notes;
    for (const std::string &n : img->loadNotes())
      notes.push_back(n);
    o["notes"] = std::move(notes);
  }
  if (loader)
    o["loader"] = json::Object{{"stopReason", loader->stopReason},
                               {"stoppedAt", hex(loader->stoppedAt)},
                               {"apiCalls", int64_t(loader->apiLog.size())},
                               {"slots", int64_t(loader->resolvedSlots.size())}};
  else
    o["loader"] = nullptr;
  return o;
}

json::Value agentConfigJson() {
  std::lock_guard<std::mutex> g(state.mu);
  const AgentConfig &c = state.agent;
  return json::Object{{"endpoint", c.endpoint},
                      {"model", c.model},
                      {"temperature", c.temperature},
                      {"maxSteps", c.maxSteps},
                      {"maxToolChars", c.maxToolChars},
                      {"hasApiKey", !c.apiKey.empty()}};
}

//===--- Recently opened binaries (~/.config/kraftwerk/recent.json) -------===//

std::string recentFile() {
  llvm::SmallString<256> p;
  if (const char *x = getenv("XDG_CONFIG_HOME"))
    p = x;
  else if (const char *home = getenv("HOME"))
    llvm::sys::path::append(p, home, ".config");
  else
    return "";
  llvm::sys::path::append(p, "kraftwerk", "recent.json");
  return p.str().str();
}

json::Array loadRecent() {
  std::string f = recentFile();
  auto buf = llvm::MemoryBuffer::getFile(f);
  if (!buf)
    return {};
  auto v = json::parse((*buf)->getBuffer());
  if (!v) {
    llvm::consumeError(v.takeError());
    return {};
  }
  if (auto *a = v->getAsArray())
    return std::move(*a);
  return {};
}

void addRecentPath(const std::string &path, const std::string &format);
void addRecent(Session &s) {
  auto img = s.image();
  addRecentPath(s.path(), s.isPE()                     ? "PE"
                          : img && img->isMachO() ? "Mach-O"
                                                  : "ELF");
}

struct RecentSessionPath {
  std::string p;
  const std::string &path() const { return p; }
};

void addRecentPath(const std::string &path, const std::string &format) {
  RecentSessionPath s{path};
  std::string f = recentFile();
  if (f.empty())
    return;
  json::Array old = loadRecent();
  json::Array out;
  out.push_back(json::Object{
      {"path", s.path()},
      {"name", llvm::sys::path::filename(s.path()).str()},
      {"format", format},
      {"opened", int64_t(std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::system_clock::now().time_since_epoch())
                             .count())}});
  for (json::Value &v : old) {
    auto *o = v.getAsObject();
    if (!o || o->getString("path").value_or("") == s.path())
      continue;
    if (out.size() >= 10)
      break;
    out.push_back(std::move(v));
  }
  llvm::sys::fs::create_directories(llvm::sys::path::parent_path(f));
  std::error_code ec;
  llvm::raw_fd_ostream os(f, ec);
  if (!ec)
    os << llvm::formatv("{0:2}", json::Value(std::move(out)));
}

std::string u8(const std::string &s) { return json::isUTF8(s) ? s : json::fixUTF8(s); }

json::Value dexSessionJson(DexSession &d) {
  return json::Object{{"kind", "dex"},
                      {"path", u8(d.path())},
                      {"name", u8(llvm::sys::path::filename(d.path()).str())},
                      {"format", d.format()},
                      {"dexFiles", int64_t(d.dexFiles())},
                      {"classes", int64_t(d.classes().size())},
                      {"methods", int64_t(d.methodCount())}};
}

json::Value jsSessionJson(JsSession &j) {
  auto v = j.view();
  return json::Object{{"kind", "js"},
                      {"path", u8(j.path())},
                      {"name", u8(j.name())},
                      {"format", "JavaScript"},
                      {"module", j.isModule()},
                      {"functions", int64_t(j.functions().size())},
                      {"lines", int64_t(std::count(v->text.begin(), v->text.end(), '\n'))}};
}

json::Value wasmSessionJson(WasmSession &w) {
  return json::Object{{"kind", "wasm"},
                      {"path", u8(w.path())},
                      {"name", u8(w.name())},
                      {"format", "WebAssembly"},
                      {"functions", int64_t(w.module().totalFuncCount())},
                      {"imports", int64_t(w.module().importedFuncCount)},
                      {"exports", int64_t(w.module().exports.size())}};
}

json::Value currentSessionJson() {
  if (auto w = state.currentWasm())
    return wasmSessionJson(*w);
  if (auto j = state.currentJs())
    return jsSessionJson(*j);
  if (auto d = state.currentDex())
    return dexSessionJson(*d);
  if (auto s = state.current())
    return sessionJson(*s);
  return nullptr;
}

bool openSession(const std::string &path, std::string &err) {
  if (WasmSession::looksLikeWasm(path)) {
    auto w = WasmSession::open(path);
    if (!w) {
      err = llvm::toString(w.takeError());
      return false;
    }
    std::shared_ptr<WasmSession> wp = std::move(*w);
    addRecentPath(path, "WebAssembly");
    std::lock_guard<std::mutex> g(state.mu);
    state.wasm = wp;
    state.js = nullptr;
    state.dex = nullptr;
    state.session = nullptr;
    state.results = {};
    return true;
  }
  if (JsSession::looksLikeJs(path)) {
    auto j = JsSession::open(path);
    if (!j) {
      err = llvm::toString(j.takeError());
      return false;
    }
    std::shared_ptr<JsSession> jp = std::move(*j);
    addRecentPath(path, "JavaScript");
    std::lock_guard<std::mutex> g(state.mu);
    state.js = jp;
    state.wasm = nullptr;
    state.dex = nullptr;
    state.session = nullptr;
    state.results = {};
    return true;
  }
  if (DexSession::looksLikeDex(path)) {
    auto d = DexSession::open(path);
    if (!d) {
      err = llvm::toString(d.takeError());
      return false;
    }
    std::shared_ptr<DexSession> dp = std::move(*d);
    addRecentPath(path, dp->format());
    std::lock_guard<std::mutex> g(state.mu);
    state.dex = dp;
    state.wasm = nullptr;
    state.js = nullptr;
    state.session = nullptr;
    state.results = {};
    return true;
  }
  auto s = Session::open(path);
  if (!s) {
    err = llvm::toString(s.takeError());
    return false;
  }
  std::shared_ptr<Session> sp = std::move(*s);
  if (auto img = sp->image())
    for (const std::string &n : img->loadNotes())
      llvm::errs() << path << ": note: " << n << "\n";
  addRecent(*sp);
  {
    std::lock_guard<std::mutex> g(state.mu);
    state.session = sp;
    state.wasm = nullptr;
    state.dex = nullptr;
    state.js = nullptr;
    state.results = {};
  }
  // Build the indexes in the background so the first requests are fast.
  std::thread([sp] {
    sp->functions();
  }).detach();
  return true;
}

//===----------------------------------------------------------------------===//
// Agent loop
//===----------------------------------------------------------------------===//

struct Endpoint {
  std::string origin; // scheme://host:port
  std::string prefix; // path prefix, e.g. /v1
};

Endpoint splitEndpoint(llvm::StringRef url) {
  Endpoint e;
  size_t scheme = url.find("://");
  size_t pathStart =
      url.find('/', scheme == llvm::StringRef::npos ? 0 : scheme + 3);
  if (pathStart == llvm::StringRef::npos) {
    e.origin = url.str();
  } else {
    e.origin = url.substr(0, pathStart).str();
    e.prefix = url.substr(pathStart).rtrim('/').str();
  }
  return e;
}

bool isLocalEndpoint(llvm::StringRef url) {
  return url.contains("://127.") || url.contains("://localhost") ||
         url.contains("://[::1]");
}

class EventStream {
public:
  explicit EventStream(httplib::DataSink &sink) : sink(sink) {}
  bool send(llvm::StringRef type, json::Value data) {
    std::string s;
    llvm::raw_string_ostream os(s);
    os << "event: " << type << "\ndata: " << data << "\n\n";
    if (!ok)
      return false;
    if (!sink.is_writable() || !sink.write(s.data(), s.size()))
      ok = false;
    return ok;
  }
  bool alive() const { return ok; }

private:
  httplib::DataSink &sink;
  bool ok = true;
};

/// One streamed chat completion. Returns the assistant message (content
/// and tool_calls) or an error string.
std::optional<json::Object> streamCompletion(const AgentConfig &cfg,
                                             const json::Array &messages,
                                             EventStream &ev,
                                             std::string &error,
                                             json::Array toolList = toolSchemas()) {
  Endpoint ep = splitEndpoint(cfg.endpoint);
  httplib::Client cli(ep.origin);
  cli.set_connection_timeout(10);
  cli.set_read_timeout(900);
  cli.set_write_timeout(60);

  json::Object body{{"messages", json::Array(messages)},
                    {"tools", std::move(toolList)},
                    {"tool_choice", "auto"},
                    {"stream", true},
                    {"temperature", cfg.temperature}};
  if (!cfg.model.empty())
    body["model"] = cfg.model;
  std::string bodyText;
  {
    llvm::raw_string_ostream os(bodyText);
    os << json::Value(std::move(body));
  }

  std::string content, reasoning, pending;
  struct Call {
    std::string id, name, args;
  };
  std::map<int64_t, Call> calls;
  std::string finish;

  auto handleData = [&](llvm::StringRef data) {
    if (data == "[DONE]")
      return;
    auto v = json::parse(data);
    if (!v) {
      llvm::consumeError(v.takeError());
      return;
    }
    const json::Object *o = v->getAsObject();
    if (!o)
      return;
    if (const json::Object *err = o->getObject("error")) {
      if (auto m = err->getString("message"))
        error = m->str();
      return;
    }
    const json::Array *choices = o->getArray("choices");
    if (!choices || choices->empty())
      return;
    const json::Object *ch = (*choices)[0].getAsObject();
    if (!ch)
      return;
    if (auto f = ch->getString("finish_reason"))
      finish = f->str();
    const json::Object *delta = ch->getObject("delta");
    if (!delta)
      return;
    if (auto c = delta->getString("content"); c && !c->empty()) {
      content += c->str();
      ev.send("token", json::Object{{"text", c->str()}});
    }
    if (auto r = delta->getString("reasoning_content"); r && !r->empty()) {
      reasoning += r->str();
      ev.send("reasoning", json::Object{{"text", r->str()}});
    }
    if (const json::Array *tcs = delta->getArray("tool_calls"))
      for (const json::Value &tv : *tcs) {
        const json::Object *tc = tv.getAsObject();
        if (!tc)
          continue;
        int64_t idx = tc->getInteger("index").value_or(int64_t(calls.size()));
        Call &call = calls[idx];
        if (auto id = tc->getString("id"))
          call.id = id->str();
        if (const json::Object *fn = tc->getObject("function")) {
          if (auto n = fn->getString("name"))
            call.name += n->str();
          if (auto a = fn->getString("arguments"))
            call.args += a->str();
        }
      }
  };

  httplib::Request req;
  req.method = "POST";
  req.path = ep.prefix + "/chat/completions";
  req.set_header("Content-Type", "application/json");
  req.set_header("Accept", "text/event-stream");
  if (!cfg.apiKey.empty())
    req.set_header("Authorization", "Bearer " + cfg.apiKey);
  req.body = bodyText;
  std::string nonStream; // a server that ignores "stream" sends one JSON body
  req.content_receiver = [&](const char *data, size_t len, uint64_t,
                             uint64_t) {
    pending.append(data, len);
    size_t nl;
    while ((nl = pending.find('\n')) != std::string::npos) {
      std::string line = pending.substr(0, nl);
      pending.erase(0, nl + 1);
      if (!line.empty() && line.back() == '\r')
        line.pop_back();
      llvm::StringRef l(line);
      if (l.consume_front("data:"))
        handleData(l.trim());
      else if (!l.empty() && !l.starts_with("event:") && !l.starts_with(":"))
        nonStream += line;
    }
    return ev.alive() && !state.agentCancel.load();
  };
  auto res = cli.send(req);
  if (!pending.empty()) {
    llvm::StringRef l(pending);
    if (l.consume_front("data:"))
      handleData(l.trim());
    else
      nonStream += pending;
  }
  if (!res) {
    if (state.agentCancel.load() || !ev.alive()) {
      error = "stopped";
      return std::nullopt;
    }
    error = "cannot reach the LLM at " + cfg.endpoint + " (" +
            httplib::to_string(res.error()) +
            "). Start llama-server, e.g. `llama-server -m MODEL.gguf --jinja "
            "-c 32768 --port 8080`, or change the endpoint in the agent "
            "settings.";
    return std::nullopt;
  }
  if (res->status != 200) {
    error = formatv("LLM endpoint returned HTTP {0}: {1}", res->status,
                    llvm::StringRef(nonStream.empty() ? res->body : nonStream)
                        .take_front(2000))
                .str();
    return std::nullopt;
  }
  if (!error.empty())
    return std::nullopt;
  // Non-streaming fallback.
  if (content.empty() && calls.empty() && !nonStream.empty()) {
    auto v = json::parse(nonStream);
    if (v)
      if (auto *o = v->getAsObject())
        if (auto *choices = o->getArray("choices"); choices && !choices->empty())
          if (auto *ch = (*choices)[0].getAsObject())
            if (auto *msg = ch->getObject("message")) {
              if (auto c = msg->getString("content")) {
                content = c->str();
                ev.send("token", json::Object{{"text", content}});
              }
              if (auto *tcs = msg->getArray("tool_calls")) {
                int64_t i = 0;
                for (auto &tv : *tcs)
                  if (auto *tc = tv.getAsObject()) {
                    Call &call = calls[i++];
                    if (auto id = tc->getString("id"))
                      call.id = id->str();
                    if (auto *fn = tc->getObject("function")) {
                      if (auto n = fn->getString("name"))
                        call.name = n->str();
                      if (auto a = fn->getString("arguments"))
                        call.args = a->str();
                    }
                  }
              }
            }
    if (!v)
      llvm::consumeError(v.takeError());
  }

  json::Object msg{{"role", "assistant"}, {"content", content}};
  if (!calls.empty()) {
    json::Array tcs;
    unsigned n = 0;
    for (auto &[idx, c] : calls) {
      if (c.id.empty())
        c.id = "call_" + std::to_string(n);
      ++n;
      tcs.push_back(json::Object{
          {"id", c.id},
          {"type", "function"},
          {"function", json::Object{{"name", c.name},
                                    {"arguments", c.args.empty() ? "{}" : c.args}}}});
    }
    msg["tool_calls"] = std::move(tcs);
  }
  if (!reasoning.empty())
    msg["reasoning_content"] = reasoning;
  return msg;
}

/// The agent on a DEX/APK: the same loop with the DEX tools.
void runDexAgent(json::Object body, std::shared_ptr<DexSession> dex, EventStream &ev) {
  AgentConfig cfg;
  {
    std::lock_guard<std::mutex> g(state.mu);
    cfg = state.agent;
  }
  state.agentCancel = false;
  json::Array messages;
  messages.push_back(json::Object{{"role", "system"}, {"content", dexAgentSystemPrompt(*dex)}});
  if (const json::Object *ctx = body.getObject("context")) {
    std::string c = "Current view:";
    if (auto m = ctx->getString("method"))
      c += " method " + m->str();
    if (auto v = ctx->getString("view"))
      c += ", view " + v->str();
    if (auto sel = ctx->getString("selection"); sel && !sel->empty())
      c += "\nSelected text:\n" + sel->substr(0, 4000).str();
    messages.push_back(json::Object{{"role", "system"}, {"content", json::fixUTF8(c)}});
  }
  if (const json::Array *hist = body.getArray("messages"))
    for (const json::Value &m : *hist)
      messages.push_back(m);
  DexToolContext tctx{*dex, state.results,
                      [&](const std::string &type, json::Value data) { ev.send(type, std::move(data)); }};
  for (unsigned step = 0; step < cfg.maxSteps; ++step) {
    std::string error;
    auto msg = streamCompletion(cfg, messages, ev, error, dexToolSchemas());
    if (!msg) {
      ev.send("error", json::Object{{"message", error}});
      break;
    }
    json::Object forHistory = *msg;
    forHistory.erase("reasoning_content");
    ev.send("message", json::Object(forHistory));
    messages.push_back(json::Object(forHistory));
    const json::Array *tcs = msg->getArray("tool_calls");
    if (!tcs || tcs->empty())
      break;
    for (const json::Value &tv : *tcs) {
      const json::Object *tc = tv.getAsObject();
      const json::Object *fn = tc ? tc->getObject("function") : nullptr;
      if (!fn)
        continue;
      std::string id = tc->getString("id").value_or("").str();
      std::string name = fn->getString("name").value_or("").str();
      std::string args = fn->getString("arguments").value_or("{}").str();
      ev.send("tool_call", json::Object{{"id", id}, {"name", name}, {"arguments", args}});
      auto t0 = std::chrono::steady_clock::now();
      std::string out = runDexTool(tctx, name, args);
      double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::string forModel = out;
      if (out.size() > cfg.maxToolChars) {
        unsigned rid = state.results.next++;
        state.results.results[rid] = out;
        forModel = json::fixUTF8(out.substr(0, cfg.maxToolChars)) +
                   formatv("\n[cut: {0} of {1} characters shown; this is result#{2}, use read_result to read more]",
                           cfg.maxToolChars, out.size(), rid)
                       .str();
      }
      ev.send("tool_result", json::Object{{"id", id}, {"name", name},
                                          {"content", json::fixUTF8(out.substr(0, 200000))},
                                          {"chars", int64_t(out.size())}, {"seconds", secs}});
      json::Object toolMsg{{"role", "tool"}, {"tool_call_id", id}, {"name", name}, {"content", forModel}};
      ev.send("message", json::Object(toolMsg));
      messages.push_back(std::move(toolMsg));
      if (!ev.alive() || state.agentCancel.load())
        break;
    }
    if (!ev.alive() || state.agentCancel.load())
      break;
    if (step + 1 == cfg.maxSteps)
      ev.send("error", json::Object{{"message", formatv("stopped after {0} steps (step cap)", cfg.maxSteps).str()}});
  }
  ev.send("done", json::Object{});
}

void runJsAgent(json::Object body, std::shared_ptr<JsSession> js, EventStream &ev) {
  AgentConfig cfg;
  {
    std::lock_guard<std::mutex> g(state.mu);
    cfg = state.agent;
  }
  state.agentCancel = false;
  json::Array messages;
  messages.push_back(json::Object{{"role", "system"}, {"content", jsAgentSystemPrompt(*js)}});
  if (const json::Object *ctx = body.getObject("context")) {
    std::string c = "Current view:";
    if (auto l = ctx->getInteger("line"))
      c += " line " + std::to_string(*l) + " of the formatted view";
    if (auto f = ctx->getString("function"); f && !f->empty())
      c += ", in function " + f->str();
    if (auto sel = ctx->getString("selection"); sel && !sel->empty())
      c += "\nSelected text:\n" + sel->substr(0, 4000).str();
    messages.push_back(json::Object{{"role", "system"}, {"content", json::fixUTF8(c)}});
  }
  if (const json::Array *hist = body.getArray("messages"))
    for (const json::Value &m : *hist)
      messages.push_back(m);
  JsToolContext tctx{*js, state.results,
                      [&](const std::string &type, json::Value data) { ev.send(type, std::move(data)); }};
  for (unsigned step = 0; step < cfg.maxSteps; ++step) {
    std::string error;
    auto msg = streamCompletion(cfg, messages, ev, error, jsToolSchemas());
    if (!msg) {
      ev.send("error", json::Object{{"message", error}});
      break;
    }
    json::Object forHistory = *msg;
    forHistory.erase("reasoning_content");
    ev.send("message", json::Object(forHistory));
    messages.push_back(json::Object(forHistory));
    const json::Array *tcs = msg->getArray("tool_calls");
    if (!tcs || tcs->empty())
      break;
    for (const json::Value &tv : *tcs) {
      const json::Object *tc = tv.getAsObject();
      const json::Object *fn = tc ? tc->getObject("function") : nullptr;
      if (!fn)
        continue;
      std::string id = tc->getString("id").value_or("").str();
      std::string name = fn->getString("name").value_or("").str();
      std::string args = fn->getString("arguments").value_or("{}").str();
      ev.send("tool_call", json::Object{{"id", id}, {"name", name}, {"arguments", args}});
      auto t0 = std::chrono::steady_clock::now();
      std::string out = runJsTool(tctx, name, args);
      double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::string forModel = out;
      if (out.size() > cfg.maxToolChars) {
        unsigned rid = state.results.next++;
        state.results.results[rid] = out;
        forModel = json::fixUTF8(out.substr(0, cfg.maxToolChars)) +
                   formatv("\n[cut: {0} of {1} characters shown; this is result#{2}, use read_result to read more]",
                           cfg.maxToolChars, out.size(), rid)
                       .str();
      }
      ev.send("tool_result", json::Object{{"id", id}, {"name", name},
                                          {"content", json::fixUTF8(out.substr(0, 200000))},
                                          {"chars", int64_t(out.size())}, {"seconds", secs}});
      json::Object toolMsg{{"role", "tool"}, {"tool_call_id", id}, {"name", name}, {"content", forModel}};
      ev.send("message", json::Object(toolMsg));
      messages.push_back(std::move(toolMsg));
      if (!ev.alive() || state.agentCancel.load())
        break;
    }
    if (!ev.alive() || state.agentCancel.load())
      break;
    if (step + 1 == cfg.maxSteps)
      ev.send("error", json::Object{{"message", formatv("stopped after {0} steps (step cap)", cfg.maxSteps).str()}});
  }
  ev.send("done", json::Object{});
}

void runWasmAgent(json::Object body, std::shared_ptr<WasmSession> wasm, EventStream &ev) {
  AgentConfig cfg;
  {
    std::lock_guard<std::mutex> g(state.mu);
    cfg = state.agent;
  }
  state.agentCancel = false;
  json::Array messages;
  messages.push_back(json::Object{{"role", "system"}, {"content", wasmAgentSystemPrompt(*wasm)}});
  if (const json::Object *ctx = body.getObject("context")) {
    if (auto f = ctx->getString("function"); f && !f->empty())
      messages.push_back(json::Object{{"role", "system"}, {"content", json::fixUTF8("Current function: " + f->str())}});
  }
  if (const json::Array *hist = body.getArray("messages"))
    for (const json::Value &m : *hist)
      messages.push_back(m);
  WasmToolContext tctx{*wasm, state.results,
                       [&](const std::string &type, json::Value data) { ev.send(type, std::move(data)); }};
  for (unsigned step = 0; step < cfg.maxSteps; ++step) {
    std::string error;
    auto msg = streamCompletion(cfg, messages, ev, error, wasmToolSchemas());
    if (!msg) {
      ev.send("error", json::Object{{"message", error}});
      break;
    }
    json::Object forHistory = *msg;
    forHistory.erase("reasoning_content");
    ev.send("message", json::Object(forHistory));
    messages.push_back(json::Object(forHistory));
    const json::Array *tcs = msg->getArray("tool_calls");
    if (!tcs || tcs->empty())
      break;
    for (const json::Value &tv : *tcs) {
      const json::Object *tc = tv.getAsObject();
      const json::Object *fn = tc ? tc->getObject("function") : nullptr;
      if (!fn) continue;
      std::string id = tc->getString("id").value_or("").str();
      std::string name = fn->getString("name").value_or("").str();
      std::string args = fn->getString("arguments").value_or("{}").str();
      ev.send("tool_call", json::Object{{"id", id}, {"name", name}, {"arguments", args}});
      auto t0 = std::chrono::steady_clock::now();
      std::string out = runWasmTool(tctx, name, args);
      double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::string forModel = out;
      if (out.size() > cfg.maxToolChars) {
        unsigned rid = state.results.next++;
        state.results.results[rid] = out;
        forModel = json::fixUTF8(out.substr(0, cfg.maxToolChars)) +
                   formatv("\n[cut: {0} of {1} characters shown; result#{2}]", cfg.maxToolChars, out.size(), rid).str();
      }
      ev.send("tool_result", json::Object{{"id", id}, {"name", name},
                                          {"content", json::fixUTF8(out.substr(0, 200000))},
                                          {"chars", int64_t(out.size())}, {"seconds", secs}});
      json::Object toolMsg{{"role", "tool"}, {"tool_call_id", id}, {"name", name}, {"content", forModel}};
      ev.send("message", json::Object(toolMsg));
      messages.push_back(std::move(toolMsg));
      if (!ev.alive() || state.agentCancel.load()) break;
    }
    if (!ev.alive() || state.agentCancel.load()) break;
  }
  ev.send("done", json::Object{});
}

void runAgent(json::Object body, httplib::DataSink &sink) {
  EventStream ev(sink);
  if (auto w = state.currentWasm())
    return runWasmAgent(std::move(body), w, ev);
  if (auto js = state.currentJs())
    return runJsAgent(std::move(body), js, ev);
  if (auto dex = state.currentDex())
    return runDexAgent(std::move(body), dex, ev);
  std::shared_ptr<Session> session = state.current();
  if (!session) {
    ev.send("error", json::Object{{"message", "no binary is open"}});
    ev.send("done", json::Object{});
    return;
  }
  AgentConfig cfg;
  {
    std::lock_guard<std::mutex> g(state.mu);
    cfg = state.agent;
  }
  state.agentCancel = false;

  json::Array messages;
  messages.push_back(json::Object{{"role", "system"},
                                  {"content", agentSystemPrompt(*session)}});
  // Where the user is looking.
  if (const json::Object *ctx = body.getObject("context")) {
    std::string c = "Current view:";
    if (auto f = ctx->getString("function")) {
      std::optional<uint64_t> fa = parseAddr(*f);
      c += " function " + (fa ? session->displayName(*fa) : f->str()) + " (" +
           f->str() + ")";
    }
    if (auto a = ctx->getString("cursor"))
      c += ", cursor at " + a->str();
    if (auto abi = ctx->getString("abi"))
      c += ", lift ABI " + (abi->empty() ? std::string("none") : abi->str());
    if (auto sel = ctx->getString("selection"); sel && !sel->empty())
      c += "\nSelected text:\n" + sel->substr(0, 4000).str();
    messages.push_back(json::Object{{"role", "system"}, {"content", c}});
  }
  std::string defaultAbi;
  if (const json::Object *ctx = body.getObject("context"))
    if (auto abi = ctx->getString("abi"))
      defaultAbi = abi->empty() ? "none" : abi->str();
  if (const json::Array *hist = body.getArray("messages"))
    for (const json::Value &m : *hist)
      messages.push_back(m);

  ToolContext tctx{*session, state.results, &state.agentCancel,
                   [&](const std::string &type, json::Value data) {
                     ev.send(type, std::move(data));
                   },
                   defaultAbi};

  for (unsigned step = 0; step < cfg.maxSteps; ++step) {
    std::string error;
    auto msg = streamCompletion(cfg, messages, ev, error);
    if (!msg) {
      ev.send("error", json::Object{{"message", error}});
      break;
    }
    // History for the client excludes the reasoning text.
    json::Object forHistory = *msg;
    forHistory.erase("reasoning_content");
    ev.send("message", json::Object(forHistory));
    messages.push_back(json::Object(forHistory));
    const json::Array *tcs = msg->getArray("tool_calls");
    if (!tcs || tcs->empty())
      break;
    for (const json::Value &tv : *tcs) {
      const json::Object *tc = tv.getAsObject();
      const json::Object *fn = tc ? tc->getObject("function") : nullptr;
      if (!fn)
        continue;
      std::string id = tc->getString("id").value_or("").str();
      std::string name = fn->getString("name").value_or("").str();
      std::string args = fn->getString("arguments").value_or("{}").str();
      ev.send("tool_call",
              json::Object{{"id", id}, {"name", name}, {"arguments", args}});
      auto t0 = std::chrono::steady_clock::now();
      std::string out = runTool(tctx, name, args);
      double secs = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
      std::string forModel = out;
      if (out.size() > cfg.maxToolChars) {
        unsigned rid = state.results.next++;
        state.results.results[rid] = out;
        forModel = out.substr(0, cfg.maxToolChars) +
                   formatv("\n[cut: {0} of {1} characters shown; this is "
                           "result#{2}, use read_result to read more]",
                           cfg.maxToolChars, out.size(), rid)
                       .str();
      }
      ev.send("tool_result", json::Object{{"id", id},
                                          {"name", name},
                                          {"content", out.substr(0, 200000)},
                                          {"chars", int64_t(out.size())},
                                          {"seconds", secs}});
      json::Object toolMsg{{"role", "tool"},
                           {"tool_call_id", id},
                           {"name", name},
                           {"content", forModel}};
      ev.send("message", json::Object(toolMsg));
      messages.push_back(std::move(toolMsg));
      if (!ev.alive() || state.agentCancel.load())
        break;
    }
    if (!ev.alive() || state.agentCancel.load())
      break;
    if (step + 1 == cfg.maxSteps)
      ev.send("error", json::Object{{"message",
                                     formatv("stopped after {0} steps (step cap)",
                                             cfg.maxSteps)
                                         .str()}});
  }
  ev.send("done", json::Object{});
}


//===----------------------------------------------------------------------===//
// Agent naming of all functions
//===----------------------------------------------------------------------===//

struct NamingJob {
  std::atomic<bool> running{true}, cancel{false};
  std::atomic<unsigned> total{0}, done{0}, renamed{0}, skipped{0}, failed{0};
  std::atomic<unsigned> variables{0}; // parameters and locals named
  std::mutex mu;
  std::string phase, error, current;
  json::Array log; // recent {addr, name, comment, confidence|error}
  std::chrono::steady_clock::time_point started =
      std::chrono::steady_clock::now();
};

struct NamingOptions {
  bool onlyUnnamed = true;   // skip functions with a user name or symbol
  bool comments = true;      // also store the one-line description
  bool variables = true;     // also name parameters and locals (pseudo C)
  unsigned maxFunctions = 0; // 0: all
  unsigned parallel = 1;     // concurrent LLM requests
  unsigned maxCodeChars = 7000;
  double minConfidence = 0.0;
  bool onlyObfuscated = true; // DEX: only names that look obfuscated
};

std::string sanitizeName(llvm::StringRef in) {
  std::string out;
  for (char c : in.trim()) {
    if (std::isalnum((unsigned char)c) || c == '_')
      out += c;
    else if (c == ' ' || c == '-' || c == '.' || c == ':')
      out += '_';
  }
  while (!out.empty() && std::isdigit((unsigned char)out[0]))
    out.erase(0, 1);
  if (out.size() > 64)
    out.resize(64);
  return out;
}

/// One non-streaming completion; returns the message content.
std::optional<std::string> complete(const AgentConfig &cfg,
                                    const json::Array &messages,
                                    std::string &error, bool jsonMode) {
  Endpoint ep = splitEndpoint(cfg.endpoint);
  httplib::Client cli(ep.origin);
  cli.set_connection_timeout(10);
  cli.set_read_timeout(600);
  json::Object body{{"messages", json::Array(messages)},
                    {"stream", false},
                    {"temperature", cfg.temperature}};
  if (!cfg.model.empty())
    body["model"] = cfg.model;
  if (jsonMode)
    body["response_format"] = json::Object{{"type", "json_object"}};
  std::string text;
  {
    llvm::raw_string_ostream os(text);
    os << json::Value(std::move(body));
  }
  httplib::Headers headers;
  if (!cfg.apiKey.empty())
    headers.emplace("Authorization", "Bearer " + cfg.apiKey);
  auto res = cli.Post(ep.prefix + "/chat/completions", headers, text,
                      "application/json");
  if (!res) {
    error = "cannot reach the LLM at " + cfg.endpoint + " (" +
            httplib::to_string(res.error()) + ")";
    return std::nullopt;
  }
  if (res->status != 200) {
    error = formatv("LLM endpoint returned HTTP {0}: {1}", res->status,
                    llvm::StringRef(res->body).take_front(500))
                .str();
    return std::nullopt;
  }
  auto v = json::parse(res->body);
  if (!v) {
    error = "bad response: " + llvm::toString(v.takeError());
    return std::nullopt;
  }
  if (auto *o = v->getAsObject())
    if (auto *choices = o->getArray("choices"); choices && !choices->empty())
      if (auto *ch = (*choices)[0].getAsObject())
        if (auto *msg = ch->getObject("message"))
          if (auto c = msg->getString("content"))
            return c->str();
  error = "response without content";
  return std::nullopt;
}

/// The first {...} in `text` as a JSON object (models wrap it in prose or
/// code fences).
std::optional<json::Object> extractJson(llvm::StringRef text) {
  size_t a = text.find('{');
  size_t b = text.rfind('}');
  if (a == llvm::StringRef::npos || b == llvm::StringRef::npos || b < a)
    return std::nullopt;
  auto v = json::parse(text.slice(a, b + 1));
  if (!v) {
    llvm::consumeError(v.takeError());
    return std::nullopt;
  }
  if (auto *o = v->getAsObject())
    return std::move(*o);
  return std::nullopt;
}

const char *kNamingPrompt =
    "You name functions in a reverse-engineering tool. You get one function "
    "of a binary: its C-like signature, its lifted code as LLVM IR (already "
    "simplified; calls show the names of callees that were understood "
    "before), and the strings and imports it references. Decide what the "
    "function does and reply with ONLY a JSON object:\n"
    "{\"name\": \"descriptive_snake_case_name\", \"comment\": \"one short "
    "sentence: what it does\", \"confidence\": 0.0-1.0}\n"
    "Rules: names are 2-5 words in snake_case, start with a verb when it "
    "acts (parse_, init_, check_, copy_, alloc_, hash_, decrypt_, ...), "
    "describe behaviour not syntax, no addresses, no 'sub_' or 'func'. "
    "Known library routines get their usual name (memcpy, strlen, "
    "__security_check_cookie, ...). If unsure, still give the best "
    "descriptive guess with a low confidence.";

/// Added when the code is pseudo C and variables are to be named.
const char *kNamingVariablesPrompt =
    "\nThe code is pseudo C. Also name its parameters and local variables: "
    "add \"variables\": {\"current name\": \"new_name\", ...} to the JSON "
    "object, for the variables whose meaning you can tell (buf, len, count, "
    "key, index, out, ctx, ...): short snake_case C identifiers, unique in "
    "the function, no C keywords. Parameters are named after their "
    "registers (rdi, rsi, x0, x1, ...); temporaries are t1, t2, ...; leave "
    "out the ones you cannot tell.";

void runNaming(std::shared_ptr<Session> s, std::shared_ptr<NamingJob> job,
               NamingOptions no) {
  auto setPhase = [&](const std::string &p) {
    std::lock_guard<std::mutex> g(job->mu);
    job->phase = p;
  };
  AgentConfig cfg;
  {
    std::lock_guard<std::mutex> g(state.mu);
    cfg = state.agent;
  }
  x86::Convention conv =
      s->defaultConvention();
  // Functions that keep their name (a symbol or a user name) are still
  // visited when variables are named: they get variable names only.
  auto keepsName = [&](uint64_t a) { return no.onlyUnnamed && !s->nameAt(a).empty(); };
  if (!no.variables) {
    bool any = false;
    for (const FunctionInfo &f : s->functions())
      any |= !keepsName(f.addr);
    if (!any) {
      std::lock_guard<std::mutex> g(job->mu);
      job->phase = "done";
      job->error = "nothing to name: every function has a name already (clear \"only functions "
                   "without a name\", or name parameters and variables)";
      job->running = false;
      return;
    }
  }
  // Signatures first: they make the code the model sees much clearer.
  if (s->summaries(conv).empty()) {
    setPhase("analyzing signatures");
    AnalysisOptions ao;
    ao.convention = conv;
    AnalysisProgress prog;
    std::atomic<bool> fin{false};
    std::thread watch([&] {
      while (!fin) {
        if (job->cancel)
          prog.cancel = true;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }
    });
    runAnalysis(*s, ao, prog);
    fin = true;
    watch.join();
  }
  setPhase("ordering");
  std::vector<uint64_t> order = bottomUpOrder(*s);
  auto img = s->image();
  std::vector<uint64_t> todo;
  for (uint64_t a : order) {
    if (!img->isExecutable(a))
      continue;
    if (keepsName(a) && !no.variables)
      continue;
    todo.push_back(a);
    if (no.maxFunctions && todo.size() >= no.maxFunctions)
      break;
  }
  job->total = todo.size();
  setPhase("naming");

  std::mutex nameMu; // unique names
  auto uniqueName = [&](std::string n, uint64_t self) {
    std::lock_guard<std::mutex> g(nameMu);
    std::string base = n;
    for (unsigned i = 2;; ++i) {
      auto other = s->addressOf(n);
      if (!other || *other == self)
        return n;
      n = base + "_" + std::to_string(i);
    }
  };
  auto logEntry = [&](json::Object e) {
    std::lock_guard<std::mutex> g(job->mu);
    job->log.push_back(std::move(e));
    if (job->log.size() > 200)
      job->log.erase(job->log.begin());
  };

  std::atomic<bool> useJsonMode{true};
  auto nameOne = [&](uint64_t a) {
    {
      std::lock_guard<std::mutex> g(job->mu);
      job->current = s->displayName(a);
    }
    const Disassembler &dis = s->disassembler();
    // Thunks: jmp NAMED -> j_NAMED.
    Insn first = dis.decode(*img, a);
    if (first.kind == Insn::Kind::Jump && first.target) {
      std::string t = s->nameAt(*first.target);
      if (!t.empty()) {
        std::string n = uniqueName("j_" + sanitizeName(t), a);
        s->setName(a, n);
        ++job->renamed;
        logEntry(json::Object{{"addr", hex(a)}, {"name", n},
                              {"comment", "thunk"}, {"confidence", 1.0}});
        return;
      }
    }
    // Code for the model: the C view with exact call arguments.
    LiftRequest lr;
    lr.addr = a;
    lr.name = s->displayName(a);
    lr.abi = s->defaultAbi();
    lr.resolve = true;
    lr.returnRax = true;
    lr.wantLLVM = false;
    lr.wantAsm = false;
    lr.wantLLVMOpt = true;
    lr.cancel = &job->cancel;
    lr.callees = [s, conv](uint64_t t) { return s->summary(conv, t); };
    lr.nameOf = [s](uint64_t t) { return s->nameAt(t); };
    LiftResult r = runLift(*img, lr);
    std::string code, sigLine;
    // Variables are named in the pseudo C: the model sees that (its
    // names are what it answers with), the IR otherwise.
    bool namingVars = no.variables && r.ok && !pseudoVariables(r.pseudoC.text).empty();
    bool keepName = keepsName(a);
    if (keepName && !namingVars) { // named, and no variables to name
      ++job->skipped;
      return;
    }
    if (namingVars) {
      llvm::StringRef t = r.pseudoC.text;
      size_t inc = t.rfind("#include");
      code = (inc == llvm::StringRef::npos ? t : t.drop_front(t.find('\n', inc) + 1)).ltrim().str();
      // the names the user gave already (shown as such; not renamed again)
      code = applyVarNames(code, s->varNames(a));
      for (auto &dg : r.diagnostics)
        if (llvm::StringRef(dg.message).starts_with("C signature"))
          sigLine = dg.message;
    } else if (r.ok) {
      llvm::StringRef t = r.llvmOpt.text;
      size_t d = t.find("define ");
      code = (d == llvm::StringRef::npos ? t : t.substr(d)).str();
      // Drop the declarations and attributes at the end.
      size_t attr = code.find("\nattributes #");
      if (attr != std::string::npos)
        code.resize(attr);
      for (auto &dg : r.diagnostics)
        if (llvm::StringRef(dg.message).starts_with("C signature"))
          sigLine = dg.message;
    } else {
      for (const Insn &in : dis.linear(*img, a, 120))
        code += in.text + "\n";
    }
    if (code.size() > no.maxCodeChars)
      code = code.substr(0, no.maxCodeChars) + "\n... (cut)";
    // Strings and imports it references.
    std::set<std::string> strs, imps;
    FunctionExtent ext = dis.walk(*img, a, 5000);
    for (uint64_t ia : ext.instructions) {
      Insn in = dis.decode(*img, ia);
      if (in.memRef) {
        if (auto str = s->stringAt(*in.memRef); str && strs.size() < 25)
          strs.insert(str->text.substr(0, 120));
        if (auto imp = img->importAt(*in.memRef))
          imps.insert(*imp);
      }
    }
    std::string user = "Function " + s->displayName(a) + " at " + hex(a) +
                       (keepName ? " (it keeps this name; give it anyway, the variables are what is needed)" : "") +
                       "\n" + (sigLine.empty() ? "" : sigLine + "\n");
    if (!imps.empty()) {
      user += "Imports used:";
      for (auto &i : imps)
        user += " " + i;
      user += "\n";
    }
    if (!strs.empty()) {
      user += "Strings referenced:\n";
      for (auto &x : strs)
        user += "  \"" + x + "\"\n";
    }
    user += "\nCode:\n" + code;
    json::Array msgs{json::Object{{"role", "system"},
                                  {"content", std::string(kNamingPrompt) +
                                                  (namingVars ? kNamingVariablesPrompt : "")}},
                     json::Object{{"role", "user"}, {"content", user}}};
    std::string err;
    // JSON mode where the server manages it; some fail on it (HTTP 4xx when
    // unsupported, 502 structured_output_failed when the model's output
    // cannot be forced into JSON). Then ask without it from now on: the
    // reply parser finds the object in prose anyway.
    std::optional<std::string> reply;
    if (useJsonMode) {
      reply = complete(cfg, msgs, err, /*jsonMode=*/true);
      if (!reply && err.rfind("cannot reach", 0) != 0) {
        useJsonMode = false;
        reply = complete(cfg, msgs, err, false);
      }
    } else {
      reply = complete(cfg, msgs, err, false);
    }
    if (!reply) {
      ++job->failed;
      logEntry(json::Object{{"addr", hex(a)}, {"error", err}});
      if (err.rfind("cannot reach", 0) == 0) {
        std::lock_guard<std::mutex> g(job->mu);
        job->error = err;
        job->cancel = true;
      }
      return;
    }
    auto obj = extractJson(*reply);
    std::string n = obj ? sanitizeName(obj->getString("name").value_or("")) : "";
    if (n.empty() && obj && keepName)
      n = s->displayName(a);
    if (n.empty()) {
      ++job->failed;
      logEntry(json::Object{{"addr", hex(a)},
                            {"error", "no name in reply: " +
                                          llvm::StringRef(*reply).take_front(200).str()}});
      return;
    }
    double conf = obj->getNumber("confidence").value_or(0.5);
    if (conf < no.minConfidence) {
      ++job->skipped;
      logEntry(json::Object{{"addr", hex(a)}, {"name", n},
                            {"confidence", conf}, {"skipped", true}});
      return;
    }
    std::string comment = obj->getString("comment").value_or("").str();
    if (keepName) {
      n = s->displayName(a);
    } else {
      n = uniqueName(n, a);
      s->setName(a, n);
      if (no.comments && !comment.empty())
        s->setComment(a, comment + formatv(" [AI, {0:f2}]", conf).str());
    }
    // Variables: checked like the rename_variables tool; the user's own
    // names stay.
    unsigned varsNamed = 0;
    if (namingVars)
      if (const json::Object *vo = obj->getObject("variables")) {
        std::map<std::string, std::string> cur = s->varNames(a);
        std::map<std::string, std::string> inverse;
        for (const auto &[k, v] : cur)
          inverse[v] = k;
        std::vector<std::pair<std::string, std::string>> request;
        for (const auto &[k, v] : *vo)
          if (auto nv = v.getAsString())
            if (!inverse.count(k.str())) // named by the user: keep
              request.push_back({k.str(), sanitizeName(*nv)});
        std::string done, errors;
        for (const auto &[pk, pn] : planVarRenames(r.pseudoC.text, cur, request, done, errors))
          if (!cur.count(pk)) {
            s->setVarName(a, pk, pn);
            ++varsNamed;
          }
      }
    if (!keepName)
      ++job->renamed;
    job->variables += varsNamed;
    logEntry(json::Object{{"addr", hex(a)}, {"name", n},
                          {"comment", keepName ? std::string() : comment}, {"confidence", conf},
                          {"variables", varsNamed}, {"kept", keepName}});
  };

  // With parallel requests a function waits for its callees that come
  // earlier in the order (so it sees their new names). Those were claimed
  // before it, so they finish; callees inside a recursive component may
  // come later and are not waited for.
  std::map<uint64_t, unsigned> pos;
  for (unsigned i = 0; i < todo.size(); ++i)
    pos[todo[i]] = i;
  std::vector<std::vector<unsigned>> waitFor(todo.size());
  for (unsigned i = 0; i < todo.size(); ++i) {
    FunctionExtent ext = s->disassembler().walk(*img, todo[i], 5000);
    for (const std::set<uint64_t> *set : {&ext.calls, &ext.tailCalls})
      for (uint64_t c : *set) {
        auto it = pos.find(c);
        if (it != pos.end() && it->second < i)
          waitFor[i].push_back(it->second);
      }
  }
  std::vector<bool> finished(todo.size(), false);
  std::mutex fmu;
  std::condition_variable fcv;
  std::atomic<unsigned> next{0};
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < std::max(1u, no.parallel); ++t)
    pool.emplace_back([&] {
      for (unsigned i; (i = next++) < todo.size() && !job->cancel;) {
        {
          std::unique_lock<std::mutex> l(fmu);
          fcv.wait(l, [&] {
            if (job->cancel)
              return true;
            for (unsigned w : waitFor[i])
              if (!finished[w])
                return false;
            return true;
          });
        }
        if (job->cancel)
          break;
        nameOne(todo[i]);
        ++job->done;
        {
          std::lock_guard<std::mutex> l(fmu);
          finished[i] = true;
        }
        fcv.notify_all();
      }
      fcv.notify_all();
    });
  for (auto &th : pool)
    th.join();
  setPhase(job->cancel ? "stopped" : "done");
  job->running = false;
}

//===--- Naming classes and methods of a DEX/APK (agent) -------------------===//

/// A name as R8/ProGuard or a protector leave it: very short, I/l/1/O/0
/// mixtures, or non-ASCII. Framework and kept names do not look like this.
bool looksObfuscated(llvm::StringRef n) {
  if (n.empty())
    return false;
  if (llvm::any_of(n, [](char c) { return (unsigned char)c >= 0x80; }))
    return true;
  if (n.size() <= 2)
    return true;
  if (n.size() == 3 && llvm::all_of(n, [](char c) { return llvm::isLower(c); }))
    return true;
  return llvm::all_of(n, [](char c) { return llvm::StringRef("Il1|O0o_").contains(c); });
}

/// The simple name of a class descriptor ("Lcom/a/B$c;" -> "c").
std::string simpleClassName(llvm::StringRef d) {
  d.consume_front("L");
  d.consume_back(";");
  d = d.rsplit('/').second.empty() ? d : d.rsplit('/').second;
  if (d.contains('$'))
    d = d.rsplit('$').second;
  return d.str();
}

/// A model answer made into a Java identifier (letters, digits, _ and $;
/// snake_case becomes camelCase, PascalCase for classes).
std::string javaIdentifier(llvm::StringRef in, bool pascal) {
  std::string out;
  bool up = pascal;
  for (char c : in.trim()) {
    if (llvm::isAlnum(c) || c == '$') {
      out += up ? llvm::toUpper(c) : c;
      up = false;
    } else if (!out.empty()) {
      up = true; // word break
    }
  }
  if (!out.empty() && llvm::isDigit(out[0]))
    out = "_" + out;
  if (!out.empty() && !pascal)
    out[0] = llvm::toLower(out[0]);
  static const char *kKeywords[] = {
      "abstract", "assert", "boolean", "break", "byte", "case", "catch", "char",
      "class", "const", "continue", "default", "do", "double", "else", "enum",
      "extends", "final", "finally", "float", "for", "goto", "if", "implements",
      "import", "instanceof", "int", "interface", "long", "native", "new",
      "package", "private", "protected", "public", "return", "short", "static",
      "strictfp", "super", "switch", "synchronized", "this", "throw", "throws",
      "transient", "try", "void", "volatile", "while", "true", "false", "null"};
  if (llvm::is_contained(kKeywords, out))
    out += "_";
  return out;
}

const char *kDexMethodPrompt =
    "You name methods in an Android reverse-engineering tool. The app was "
    "obfuscated, so classes and methods have meaningless names. You get one "
    "method as decompiled pseudo-Java (deobfuscated: encrypted strings are "
    "already decrypted; methods it calls show names chosen before, callees "
    "first), with its class's superclass, interfaces and fields. Decide what "
    "the method does and reply with ONLY a JSON object:\n"
    "{\"name\": \"descriptiveCamelCaseName\", \"comment\": \"one short "
    "sentence: what it does\", \"confidence\": 0.0-1.0}\n"
    "Rules: Java method names in lowerCamelCase, 1-4 words, a verb when it "
    "acts (get, set, is, parse, load, send, decrypt, check, build, ...), "
    "describe behaviour, not syntax. If unsure, give the best guess with a "
    "low confidence.";

const char *kDexClassPrompt =
    "You name classes in an Android reverse-engineering tool. The app was "
    "obfuscated. You get one class: its superclass, interfaces, fields, and "
    "its methods with the names and one-line descriptions found for them, "
    "plus strings its methods use. Decide what the class is and reply with "
    "ONLY a JSON object:\n"
    "{\"name\": \"DescriptiveClassName\", \"comment\": \"one short sentence: "
    "what the class is for\", \"confidence\": 0.0-1.0}\n"
    "Rules: Java class names in UpperCamelCase, 1-4 words, a noun (Manager, "
    "Client, Config, Activity, Adapter, Util, Decryptor, ...). If unsure, "
    "give the best guess with a low confidence.";

const char *kJsNamingPrompt =
    "You name functions and variables in a reverse-engineering tool. You get one JavaScript function "
    "(formatted; names may be minified or obfuscated, e.g. _0x3a1f, a, t; functions it calls may have "
    "been named already) and reply with ONLY a JSON object:\n"
    "{\"name\": \"descriptiveCamelCaseName\", \"comment\": \"one short sentence: what it does\", "
    "\"confidence\": 0.0-1.0, \"variables\": {\"current name\": \"newName\", ...}}\n"
    "Rules: function names in camelCase, starting with a verb when it acts (parseHeader, decodeString, "
    "initState, ...), describe behaviour not syntax; variables in camelCase (buf, index, key, result, "
    "options, ...) for the parameters and locals whose meaning you can tell, leave out the rest; no "
    "JavaScript keywords; unique within the function. Known library routines get their usual name. If "
    "unsure, still give the best guess with a low confidence.";

/// A name that looks minified or obfuscated (_0x3a1f, a, t1, $).
bool looksObfuscatedJs(llvm::StringRef n) {
  if (n.size() <= 2)
    return true;
  if (n.starts_with_insensitive("_0x"))
    return true;
  return false;
}

/// "Name functions…" for a JavaScript file: functions (innermost first, so
/// callers see their helpers' new names) get a name, a comment and names
/// for their variables from the model; every rename goes through the scope
/// checks (a name that would change the program is skipped or numbered).
void runJsNaming(std::shared_ptr<JsSession> js, std::shared_ptr<NamingJob> job, NamingOptions no) {
  auto setPhase = [&](const std::string &p) {
    std::lock_guard<std::mutex> g(job->mu);
    job->phase = p;
  };
  AgentConfig cfg;
  {
    std::lock_guard<std::mutex> g(state.mu);
    cfg = state.agent;
  }
  auto logEntry = [&](json::Object e) {
    std::lock_guard<std::mutex> g(job->mu);
    job->log.push_back(std::move(e));
    if (job->log.size() > 200)
      job->log.erase(job->log.begin());
  };
  setPhase("ordering");
  // Innermost first, then in source order.
  std::vector<JsSession::Function> todo;
  for (const auto &f : js->functions()) {
    const js::Binding *b = js->functionBinding(f.node);
    // A function without a variable of its own (anonymous, a method or a
    // property) cannot get a name: only its variables count.
    bool named = b ? !looksObfuscatedJs(js->nameOf(b)) : true;
    bool varsToName = false;
    if (no.variables)
      for (const js::Binding *v : js->functionVariables(f.node))
        varsToName |= looksObfuscatedJs(js->nameOf(v)) || !no.onlyObfuscated;
    if (no.onlyObfuscated && named && !varsToName)
      continue;
    todo.push_back(f);
  }
  std::vector<std::pair<unsigned, size_t>> order;
  for (size_t i = 0; i < todo.size(); ++i)
    order.push_back({js->functionDepth(todo[i].node), i});
  std::stable_sort(order.begin(), order.end(), [](auto &x, auto &y) { return x.first > y.first; });
  if (no.maxFunctions && order.size() > no.maxFunctions)
    order.resize(no.maxFunctions);
  job->total = unsigned(order.size());
  if (order.empty()) {
    std::lock_guard<std::mutex> g(job->mu);
    job->phase = "done";
    job->error = "nothing to name: every function and variable has a readable name already "
                 "(clear \"only minified names\" to name them anyway)";
    job->running = false;
    return;
  }
  setPhase("naming");
  std::atomic<bool> useJsonMode{true};
  for (auto [depth, idx] : order) {
    if (job->cancel)
      break;
    const JsSession::Function &f = todo[idx];
    // where the function is now (earlier renames moved nothing, but the
    // view is printed again with the new names)
    auto v = js->view();
    unsigned line = f.line;
    for (const auto &[node, l] : v->functions)
      if (node == f.node)
        line = l;
    {
      std::lock_guard<std::mutex> g(job->mu);
      job->current = f.label;
    }
    // the function's text: from its line to the closing brace at its indent
    llvm::SmallVector<llvm::StringRef, 0> lines;
    llvm::StringRef(v->text).split(lines, '\n');
    std::string code;
    if (line >= 1 && line <= lines.size()) {
      llvm::StringRef first = lines[line - 1];
      size_t indent = first.size() - first.ltrim().size();
      for (size_t i = line - 1; i < lines.size(); ++i) {
        llvm::StringRef l = lines[i];
        code += (l.size() >= indent ? l.drop_front(indent) : l.ltrim()).str() + "\n";
        if (i > line - 1 && (l.size() - l.ltrim().size()) == indent && l.ltrim().starts_with("}"))
          break;
        if (code.size() > no.maxCodeChars) {
          code += "... (cut)\n";
          break;
        }
      }
    }
    std::string user = "Function at line " + std::to_string(line) + ":\n" + code;
    json::Array msgs{json::Object{{"role", "system"}, {"content", kJsNamingPrompt}},
                     json::Object{{"role", "user"}, {"content", json::fixUTF8(user)}}};
    std::string err;
    std::optional<std::string> reply;
    if (useJsonMode) {
      reply = complete(cfg, msgs, err, /*jsonMode=*/true);
      if (!reply && err.rfind("cannot reach", 0) != 0) {
        useJsonMode = false;
        reply = complete(cfg, msgs, err, false);
      }
    } else {
      reply = complete(cfg, msgs, err, false);
    }
    ++job->done;
    if (!reply) {
      ++job->failed;
      logEntry(json::Object{{"line", int64_t(line)}, {"error", err}});
      if (err.rfind("cannot reach", 0) == 0) {
        std::lock_guard<std::mutex> g(job->mu);
        job->error = err;
        break;
      }
      continue;
    }
    auto obj = extractJson(*reply);
    if (!obj) {
      ++job->failed;
      logEntry(json::Object{{"line", int64_t(line)},
                            {"error", "no JSON in reply: " + json::fixUTF8(llvm::StringRef(*reply).take_front(200))}});
      continue;
    }
    double conf = obj->getNumber("confidence").value_or(0.5);
    if (conf < no.minConfidence) {
      ++job->skipped;
      logEntry(json::Object{{"line", int64_t(line)}, {"name", f.label}, {"confidence", conf}, {"skipped", true}});
      continue;
    }
    // A rename, numbered (name2, name3) when the plain name is taken.
    auto renameTo = [&](const js::Binding *b, std::string to) {
      to = sanitizeName(to);
      // numbering resolves clashes; a keyword or other non-identifier is dropped
      if (to.empty() || !js::isValidIdentifierName(to, true))
        return false;
      for (unsigned k = 1; k <= 5; ++k) {
        std::string cand = k == 1 ? to : to + std::to_string(k);
        if (llvm::Error e = js->rename(b, cand))
          llvm::consumeError(std::move(e));
        else
          return true;
      }
      return false;
    };
    std::string newName;
    const js::Binding *fb = js->functionBinding(f.node);
    if (fb && looksObfuscatedJs(js->nameOf(fb)) == true) {
      if (auto n = obj->getString("name"); n && renameTo(fb, n->str())) {
        newName = js->nameOf(fb);
        ++job->renamed;
      }
    } else if (fb && !no.onlyObfuscated) {
      if (auto n = obj->getString("name"); n && renameTo(fb, n->str())) {
        newName = js->nameOf(fb);
        ++job->renamed;
      }
    }
    unsigned varsNamed = 0;
    if (no.variables)
      if (const json::Object *vo = obj->getObject("variables")) {
        std::vector<const js::Binding *> vars = js->functionVariables(f.node);
        for (const auto &[from, to] : *vo) {
          auto t = to.getAsString();
          if (!t)
            continue;
          for (const js::Binding *b : vars)
            if (js->nameOf(b) == from.str() && (!no.onlyObfuscated || looksObfuscatedJs(js->nameOf(b)))) {
              if (renameTo(b, t->str()))
                ++varsNamed;
              break;
            }
        }
      }
    job->variables += varsNamed;
    std::string comment = obj->getString("comment").value_or("").str();
    if (no.comments && !comment.empty())
      js->setComment(f.node, comment + llvm::formatv(" [AI, {0:f2}]", conf).str());
    logEntry(json::Object{{"line", int64_t(line)},
                          {"name", json::fixUTF8(newName.empty() ? f.label : newName)},
                          {"kept", newName.empty()},
                          {"comment", json::fixUTF8(comment)},
                          {"confidence", conf},
                          {"variables", varsNamed}});
  }
  setPhase("done");
  job->running = false;
}

void runDexNaming(std::shared_ptr<DexSession> d, std::shared_ptr<NamingJob> job,
                  NamingOptions no, bool classes, bool methods) {
  auto setPhase = [&](const std::string &p) {
    std::lock_guard<std::mutex> g(job->mu);
    job->phase = p;
  };
  AgentConfig cfg;
  {
    std::lock_guard<std::mutex> g(state.mu);
    cfg = state.agent;
  }
  auto logEntry = [&](json::Object e) {
    std::lock_guard<std::mutex> g(job->mu);
    job->log.push_back(std::move(e));
    if (job->log.size() > 200)
      job->log.erase(job->log.begin());
  };
  std::atomic<bool> useJsonMode{true};
  // One request; the answer's {name, comment, confidence}, or nullopt
  // (logged) on failure.
  auto ask = [&](const char *system, const std::string &user,
                 const std::string &sym) -> std::optional<json::Object> {
    json::Array msgs{json::Object{{"role", "system"}, {"content", system}},
                     json::Object{{"role", "user"}, {"content", user}}};
    std::string err;
    std::optional<std::string> reply;
    if (useJsonMode) {
      reply = complete(cfg, msgs, err, /*jsonMode=*/true);
      if (!reply && err.rfind("cannot reach", 0) != 0) {
        useJsonMode = false;
        reply = complete(cfg, msgs, err, false);
      }
    } else {
      reply = complete(cfg, msgs, err, false);
    }
    if (!reply) {
      ++job->failed;
      logEntry(json::Object{{"sym", json::fixUTF8(sym)}, {"error", err}});
      if (err.rfind("cannot reach", 0) == 0) {
        std::lock_guard<std::mutex> g(job->mu);
        job->error = err;
        job->cancel = true;
      }
      return std::nullopt;
    }
    auto obj = extractJson(*reply);
    if (!obj || !obj->getString("name")) {
      ++job->failed;
      logEntry(json::Object{{"sym", json::fixUTF8(sym)},
                            {"error", "no name in reply: " +
                                          json::fixUTF8(llvm::StringRef(*reply).take_front(200))}});
      return std::nullopt;
    }
    return obj;
  };
  // Stores a name (made unique among the names given in this job and the
  // user's) and the comment.
  std::mutex nameMu;
  std::set<std::string> taken;
  for (auto &[k, v] : d->names()) {
    size_t arrow = k.find("->"); // members are unique per class
    taken.insert((arrow == std::string::npos ? "" : k.substr(0, arrow + 2)) + v);
  }
  auto apply = [&](const std::string &sym, const json::Object &obj,
                   bool pascal) -> bool {
    std::string n = javaIdentifier(obj.getString("name").value_or(""), pascal);
    double conf = obj.getNumber("confidence").value_or(0.5);
    std::string comment = obj.getString("comment").value_or("").str();
    if (n.empty()) {
      ++job->failed;
      logEntry(json::Object{{"sym", json::fixUTF8(sym)}, {"error", "unusable name"}});
      return false;
    }
    if (conf < no.minConfidence) {
      ++job->skipped;
      logEntry(json::Object{{"sym", json::fixUTF8(sym)}, {"name", n},
                            {"confidence", conf}, {"skipped", true}});
      return false;
    }
    {
      // Methods: unique within the class; classes: unique overall.
      std::lock_guard<std::mutex> g(nameMu);
      std::string scope = pascal ? "" : sym.substr(0, sym.find("->") + 2);
      std::string base = n;
      for (unsigned i = 2; taken.count(scope + n); ++i)
        n = base + std::to_string(i);
      taken.insert(scope + n);
    }
    std::string err;
    if (!d->rename(sym, n, err)) {
      ++job->failed;
      logEntry(json::Object{{"sym", json::fixUTF8(sym)}, {"error", err}});
      return false;
    }
    if (no.comments && !comment.empty())
      d->setComment(sym, comment + formatv(" [AI, {0:f2}]", conf).str(), err);
    ++job->renamed;
    logEntry(json::Object{{"sym", json::fixUTF8(sym)}, {"name", n},
                          {"comment", json::fixUTF8(comment)}, {"confidence", conf}});
    return true;
  };
  auto wanted = [&](const std::string &sym, llvm::StringRef shortName) {
    if (no.onlyUnnamed && !d->userName(sym).empty())
      return false;
    return !no.onlyObfuscated || looksObfuscated(shortName);
  };
  auto classHeader = [&](const DexSession::ClassInfo &c) {
    std::string h = "Class " + c.descriptor;
    if (std::string u = d->userName(c.descriptor); !u.empty())
      h += " (named " + u + ")";
    h += "\nextends " + c.super + "\n";
    if (!c.fields.empty()) {
      h += "fields:";
      unsigned k = 0;
      for (auto &[fn, ft] : c.fields) {
        if (++k > 40) {
          h += " ...";
          break;
        }
        std::string u = d->userName(c.descriptor + "->" + fn + ":" + ft);
        h += " " + ft + " " + (u.empty() ? fn : u) + ";";
      }
      h += "\n";
    }
    return h;
  };

  // 1. Methods, callees before callers.
  std::vector<std::string> todo;
  std::map<std::string, const DexSession::ClassInfo *> classOf;
  if (methods) {
    setPhase("ordering methods");
    std::set<std::string> candidates;
    for (const DexSession::ClassInfo &c : d->classes())
      for (const DexSession::MethodInfo &m : c.methods) {
        if (!m.hasCode || m.name == "<init>" || m.name == "<clinit>")
          continue;
        std::string sym = c.descriptor + "->" + m.name + m.proto;
        if (!wanted(sym, m.name))
          continue;
        candidates.insert(sym);
        classOf[sym] = &c;
      }
    std::set<std::string> visited;
    std::function<void(const std::string &, unsigned)> visit =
        [&](const std::string &sym, unsigned depth) {
          if (!visited.insert(sym).second)
            return;
          if (depth < 64)
            for (const std::string &callee : d->callees(sym))
              if (candidates.count(callee))
                visit(callee, depth + 1);
          todo.push_back(sym);
        };
    for (const std::string &sym : candidates) {
      if (job->cancel)
        break;
      visit(sym, 0);
    }
    if (no.maxFunctions && todo.size() > no.maxFunctions)
      todo.resize(no.maxFunctions);
  }
  // Classes to name afterwards.
  std::vector<const DexSession::ClassInfo *> classTodo;
  if (classes)
    for (const DexSession::ClassInfo &c : d->classes())
      if (wanted(c.descriptor, simpleClassName(c.descriptor)))
        classTodo.push_back(&c);
  job->total = unsigned(todo.size() + classTodo.size());

  setPhase("naming methods");
  std::atomic<unsigned> next{0};
  auto worker = [&] {
    for (unsigned i; (i = next++) < todo.size() && !job->cancel;) {
      const std::string &sym = todo[i];
      {
        std::lock_guard<std::mutex> g(job->mu);
        job->current = sym;
      }
      DexSession::View v = d->view(sym, "java", /*deobfuscate=*/true);
      if (!v.error.empty()) // e.g. a method the lifter refuses: without
        v = d->view(sym, "smali", false); // deobfuscation, as smali
      std::string code = v.error.empty() ? v.text : "(no code: " + v.error + ")";
      if (code.size() > no.maxCodeChars)
        code = code.substr(0, no.maxCodeChars) + "\n... (cut)";
      std::string user = classHeader(*classOf[sym]) + "\nMethod " + sym +
                         "\n\nCode:\n" + code;
      if (auto obj = ask(kDexMethodPrompt, user, sym))
        apply(sym, *obj, /*pascal=*/false);
      ++job->done;
    }
  };
  {
    std::vector<std::thread> pool;
    // Parallel requests give up the callee-first order within a batch
    // (each request still sees the names finished before it).
    for (unsigned t = 0; t < std::max(1u, no.parallel); ++t)
      pool.emplace_back(worker);
    for (auto &th : pool)
      th.join();
  }

  // 2. Classes, from their (now named) methods.
  setPhase("naming classes");
  std::map<std::string, std::vector<std::string>> classStrings;
  if (!classTodo.empty())
    for (const DexSession::Ref &r : d->strings()) {
      std::string cls = r.method.substr(0, r.method.find("->"));
      auto &v = classStrings[cls];
      if (v.size() < 25)
        v.push_back(r.text.substr(0, 100));
    }
  auto comments = d->comments();
  next = 0;
  auto classWorker = [&] {
    for (unsigned i; (i = next++) < classTodo.size() && !job->cancel;) {
      const DexSession::ClassInfo &c = *classTodo[i];
      {
        std::lock_guard<std::mutex> g(job->mu);
        job->current = c.descriptor;
      }
      std::string user = classHeader(c) + "methods:\n";
      for (const DexSession::MethodInfo &m : c.methods) {
        std::string sym = c.descriptor + "->" + m.name + m.proto;
        std::string u = d->userName(sym);
        user += "  " + (u.empty() ? m.name : u) + m.proto;
        if (auto it = comments.find(sym); it != comments.end())
          user += "  // " + it->second.substr(0, 160);
        user += "\n";
      }
      if (auto it = classStrings.find(c.descriptor); it != classStrings.end()) {
        user += "strings:\n";
        for (auto &str : it->second)
          user += "  \"" + str + "\"\n";
      }
      if (auto obj = ask(kDexClassPrompt, user, c.descriptor))
        apply(c.descriptor, *obj, /*pascal=*/true);
      ++job->done;
    }
  };
  {
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::max(1u, no.parallel); ++t)
      pool.emplace_back(classWorker);
    for (auto &th : pool)
      th.join();
  }
  setPhase(job->cancel ? "stopped" : "done");
  job->running = false;
}

struct PatchJob {
  std::atomic<bool> running{true}, cancel{false};
  std::chrono::steady_clock::time_point started =
      std::chrono::steady_clock::now();
  PatchResult result;
};

PatchOptions patchOptions(const json::Object &body) {
  PatchOptions po;
  if (const json::Array *fs = body.getArray("functions"))
    for (const json::Value &v : *fs)
      if (auto str = v.getAsString())
        if (auto a = parseAddr(*str))
          po.functions.push_back(*a);
  po.wipeOriginal = body.getBoolean("wipe").value_or(false);
  po.verify = body.getBoolean("verify").value_or(true);
  po.stackGapKB = unsigned(std::clamp<int64_t>(body.getInteger("gapKB").value_or(256), 16, 4096));
  po.output = body.getString("output").value_or("").str();
  return po;
}

json::Value patchResultJson(const PatchResult &r) {
  json::Array fs, notes;
  for (const PatchedFunction &f : r.functions)
    fs.push_back(json::Object{{"addr", hex(f.addr)},
                              {"name", f.name},
                              {"status", f.status},
                              {"patched", f.patched},
                              {"wiped", f.wiped},
                              {"trampoline", f.trampoline ? hex(f.trampoline) : std::string()},
                              {"verification", f.verification},
                              {"verified", f.verified}});
  for (auto &n : r.notes)
    notes.push_back(n);
  return json::Object{{"ok", r.ok},
                      {"error", r.error},
                      {"output", r.output},
                      {"section", r.sectionAddr ? hex(r.sectionAddr) : std::string()},
                      {"sectionSize", int64_t(r.sectionSize)},
                      {"functions", std::move(fs)},
                      {"notes", std::move(notes)},
                      {"seconds", r.seconds}};
}

//===----------------------------------------------------------------------===//
// Routes
//===----------------------------------------------------------------------===//

#define NEED_SESSION(s)                                                        \
  std::shared_ptr<Session> s = state.current();                                \
  if (!s) {                                                                    \
    sendError(res, "no binary is open", 409);                                  \
    return;                                                                    \
  }

/// The basic blocks of a function for the graph view.
// GET ?addr=...[&resolution=<json>] or POST {"addr", "resolution"} (a
// lift's decisions can exceed the URL length limit).
void handleCfg(const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    std::string addrText = req.get_param_value("addr");
    std::optional<json::Value> resolutionValue;
    if (req.method == "POST") {
      auto body = json::parse(req.body);
      if (!body || !body->getAsObject())
        return sendError(res, "bad request body");
      addrText = body->getAsObject()->getString("addr").value_or("").str();
      if (const json::Value *r = body->getAsObject()->get("resolution"))
        resolutionValue = *r;
    } else if (req.has_param("resolution")) {
      auto parsed = json::parse(req.get_param_value("resolution"));
      if (!parsed)
        return sendError(res, "bad resolution: " + toString(parsed.takeError()));
      resolutionValue = std::move(*parsed);
    }
    auto addr = parseAddr(addrText);
    if (!addr)
      return sendError(res, "bad addr");
    uint64_t start = s->functionContaining(*addr).value_or(*addr);
    auto img = s->image();
    const Disassembler &dis = s->disassembler();
    // Optional resolution decisions of a lift (the lift result's
    // "resolution"): indirect targets add code and edges, decided branches
    // mark their untaken side dead.
    std::map<uint64_t, std::vector<uint64_t>> indirect;
    std::map<uint64_t, std::pair<uint64_t, bool>> decided; // taken, proven
    bool withResolution = false;
    if (resolutionValue) {
      if (const json::Object *o = resolutionValue->getAsObject()) {
        withResolution = true;
        if (const json::Array *a = o->getArray("branches"))
          for (const json::Value &v : *a)
            if (const json::Object *b = v.getAsObject()) {
              auto at = parseAddr(b->getString("at").value_or("").str());
              auto taken = parseAddr(b->getString("taken").value_or("").str());
              if (at && taken)
                decided[*at] = {*taken, b->getBoolean("proven").value_or(false)};
            }
        if (const json::Array *a = o->getArray("indirect"))
          for (const json::Value &v : *a)
            if (const json::Object *j = v.getAsObject()) {
              auto at = parseAddr(j->getString("at").value_or("").str());
              if (!at)
                continue;
              auto &list = indirect[*at];
              if (const json::Array *t = j->getArray("targets"))
                for (const json::Value &x : *t)
                  if (auto ta = parseAddr(x.getAsString().value_or("").str()))
                    list.push_back(*ta);
            }
      }
    }
    FunctionExtent ext = dis.walk(*img, start, 20000);
    std::map<uint64_t, Insn> insns;
    for (uint64_t a : ext.instructions)
      insns.emplace(a, dis.decode(*img, a));
    // Code reached only through resolved indirect jumps.
    for (bool grew = true; grew && insns.size() < 20000;) {
      grew = false;
      for (auto &[at, targets] : indirect) {
        if (!insns.count(at))
          continue;
        for (uint64_t t : targets) {
          if (insns.count(t))
            continue;
          FunctionExtent more = dis.walk(*img, t, 20000 - insns.size());
          for (uint64_t a : more.instructions)
            grew |= insns.emplace(a, dis.decode(*img, a)).second;
          ext.truncated |= more.truncated;
        }
      }
    }
    std::set<uint64_t> leaders{start};
    for (auto &[at, targets] : indirect)
      for (uint64_t t : targets)
        if (insns.count(t))
          leaders.insert(t);
    for (auto &[a, in] : insns) {
      bool branch = in.kind == Insn::Kind::Jump || in.kind == Insn::Kind::CondJump;
      if (branch && in.target && insns.count(*in.target))
        leaders.insert(*in.target);
      if (branch || in.endsFlow())
        if (insns.count(a + in.length))
          leaders.insert(a + in.length);
    }
    auto comments = s->comments();
    json::Array blocks;
    std::map<uint64_t, std::vector<uint64_t>> liveSuccs;
    unsigned count = 0;
    for (auto it = insns.begin(); it != insns.end() && count < 3000;) {
      uint64_t bstart = it->first;
      json::Array lines;
      const Insn *last = nullptr;
      while (it != insns.end()) {
        last = &it->second;
        lines.push_back(insnJson(*s, it->second, comments));
        uint64_t next = it->first + it->second.length;
        ++it;
        if (last->endsFlow() || last->kind == Insn::Kind::CondJump ||
            last->kind == Insn::Kind::Jump || it == insns.end() ||
            it->first != next || leaders.count(it->first))
          break;
      }
      json::Array succs;
      std::vector<uint64_t> &live = liveSuccs[bstart];
      auto edge = [&](uint64_t to, const char *kind, bool dead = false) {
        bool inside = insns.count(to) > 0;
        succs.push_back(json::Object{{"to", hex(to)},
                                     {"kind", kind},
                                     {"inside", inside},
                                     {"dead", dead},
                                     {"name", inside ? std::string() : s->displayName(to)}});
        if (!dead && inside)
          live.push_back(to);
      };
      uint64_t next = last->addr + last->length;
      json::Object extra;
      switch (last->kind) {
      case Insn::Kind::CondJump: {
        auto d = decided.find(last->addr);
        bool isDecided = d != decided.end();
        if (isDecided) {
          extra["decided"] = d->second.second ? "proven" : "constant";
        }
        if (last->target)
          edge(*last->target, "true", isDecided && d->second.first != *last->target);
        edge(next, "false", isDecided && d->second.first != next);
        break;
      }
      case Insn::Kind::Jump:
        if (last->target)
          edge(*last->target, insns.count(*last->target) ? "jump" : "tail");
        break;
      case Insn::Kind::IndirectJump: {
        auto it2 = indirect.find(last->addr);
        if (it2 != indirect.end() && !it2->second.empty()) {
          for (uint64_t t : it2->second)
            edge(t, it2->second.size() > 1 ? "table" : "computed");
        } else if (withResolution) {
          extra["unresolved"] = true;
        }
        break;
      }
      case Insn::Kind::Ret:
      case Insn::Kind::Trap:
      case Insn::Kind::Invalid:
        break;
      default:
        if (insns.count(next))
          edge(next, "next");
        break;
      }
      static const char *terms[] = {"other", "jump",  "cjump", "call", "ret",
                                    "ijump", "icall", "invalid", "trap", "data"};
      json::Object block{{"addr", hex(bstart)},
                         {"insns", std::move(lines)},
                         {"succs", std::move(succs)},
                         {"term", terms[int(last->kind)]}};
      for (auto &kv : extra)
        block[kv.first] = kv.second;
      blocks.push_back(std::move(block));
      ++count;
    }
    // With resolution: blocks only reachable over dead edges are dead code
    // (the junk sides of opaque predicates).
    if (withResolution) {
      std::set<uint64_t> reached{start};
      std::vector<uint64_t> work{start};
      while (!work.empty()) {
        uint64_t b = work.back();
        work.pop_back();
        for (uint64_t t : liveSuccs[b])
          if (reached.insert(t).second)
            work.push_back(t);
      }
      for (json::Value &v : blocks)
        if (json::Object *o = v.getAsObject())
          if (auto a = parseAddr(o->getString("addr").value_or("").str());
              a && !reached.count(*a))
            (*o)["unreached"] = true;
    }
    sendJson(res, json::Object{{"addr", hex(start)},
                               {"name", s->displayName(start)},
                               {"truncated", ext.truncated || count >= 3000},
                               {"resolved", withResolution},
                               {"blocks", std::move(blocks)}});
}

void addRoutes(httplib::Server &svr) {
  // A 1x1 GIF after a delay (the UI's ?hold=MS: holds back the page's load
  // event so headless screenshots show finished work). At most 60 s.
  svr.Get("/api/hold", [](const httplib::Request &req, httplib::Response &res) {
    unsigned ms = 0;
    if (req.has_param("ms"))
      ms = unsigned(std::min<long>(std::atol(req.get_param_value("ms").c_str()), 60000));
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    static const unsigned char gif[] = {
        0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 1, 0, 1, 0, 0x80, 0, 0, 0, 0, 0,
        0xff, 0xff, 0xff, 0x21, 0xf9, 4, 1, 0, 0, 0, 0, 0x2c, 0, 0, 0, 0, 1,
        0, 1, 0, 0, 2, 2, 0x44, 1, 0, 0x3b};
    res.set_content(reinterpret_cast<const char *>(gif), sizeof(gif), "image/gif");
  });
  svr.Get("/api/state", [](const httplib::Request &, httplib::Response &res) {
    sendJson(res, json::Object{{"session", currentSessionJson()},
                               {"agent", agentConfigJson()},
                               {"version", kraftwerk::kVersion}});
  });

  svr.Get("/api/recent", [](const httplib::Request &, httplib::Response &res) {
    json::Array out;
    for (json::Value &v : loadRecent())
      if (auto *o = v.getAsObject()) {
        std::string p = o->getString("path").value_or("").str();
        (*o)["exists"] = llvm::sys::fs::exists(p);
        out.push_back(std::move(v));
      }
    sendJson(res, std::move(out));
  });

  // Define a function at addr (key p); its end from walking its code.
  svr.Post("/api/function/create", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    auto addr = parseAddr(body->getString("addr").value_or(""));
    if (!addr)
      return sendError(res, "bad addr");
    auto f = s->createFunction(*addr);
    if (!f)
      return sendError(res, "not code");
    sendJson(res, json::Object{{"addr", hex(f->addr)},
                               {"end", hex(f->addr + f->size)},
                               {"size", f->size},
                               {"instructions", f->instructions},
                               {"name", f->name}});
  });

  // Define/undefine data items (keys d / a / u): {addr, size} with size 1, 2, 4, 8 (0
  // undefines), or {addr, type: "string"}.
  svr.Post("/api/data-type", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    auto addr = parseAddr(body->getString("addr").value_or(""));
    int64_t size = body->getInteger("size").value_or(-1);
    if (body->getString("type").value_or("") == "string")
      size = Session::kStringType;
    if (!addr || (size != 0 && size != 1 && size != 2 && size != 4 &&
                  size != 8 && size != Session::kStringType))
      return sendError(res, "need addr and size 0, 1, 2, 4, 8 or type string");
    s->setDataType(*addr, unsigned(size));
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Post("/api/open", [](const httplib::Request &req, httplib::Response &res) {
    auto body = parseBody(req, res);
    if (!body)
      return;
    std::string path = body->getString("path").value_or("").str();
    if (llvm::StringRef(path).starts_with("~/"))
      if (const char *home = getenv("HOME"))
        path = std::string(home) + path.substr(1);
    std::string err;
    if (!openSession(path, err))
      return sendError(res, path + ": " + err);
    sendJson(res, currentSessionJson());
  });

  svr.Post("/api/upload", [](const httplib::Request &req, httplib::Response &res) {
    if (!req.has_file("file"))
      return sendError(res, "expected a multipart field 'file'");
    const auto &f = req.get_file_value("file");
    llvm::SmallString<256> dir;
    if (const char *xdg = getenv("XDG_CACHE_HOME"))
      dir = xdg;
    else if (const char *home = getenv("HOME"))
      llvm::sys::path::append(dir, home, ".cache");
    else
      dir = "/tmp";
    llvm::sys::path::append(dir, "kraftwerk", "uploads");
    llvm::sys::fs::create_directories(dir);
    std::string name = llvm::sys::path::filename(f.filename).str();
    if (name.empty())
      name = "upload.bin";
    llvm::SmallString<256> path = dir;
    llvm::sys::path::append(path, name);
    {
      std::error_code ec;
      llvm::raw_fd_ostream os(path, ec);
      if (ec)
        return sendError(res, "cannot write " + path.str().str(), 500);
      os << f.content;
    }
    std::string err;
    if (!openSession(path.str().str(), err))
      return sendError(res, name + ": " + err);
    sendJson(res, currentSessionJson());
  });

  //===--- DEX/APK (DexSession) -------------------------------------------===//
  // Names and strings from a DEX are MUTF-8 and may hold sequences that are
  // not valid UTF-8 (unpaired surrogates, junk from obfuscators); llvm::json
  // asserts on those, so every DEX string goes through fixUTF8.
  svr.Get("/api/dex/classes", [](const httplib::Request &, httplib::Response &res) {
    auto d = state.currentDex();
    if (!d)
      return sendError(res, "no DEX/APK loaded", 409);
    json::Array out;
    for (const DexSession::ClassInfo &c : d->classes()) {
      json::Array ms, fs;
      for (const auto &m : c.methods)
        ms.push_back(json::Array{u8(m.name), u8(m.proto), int64_t(m.access), m.hasCode});
      for (const auto &f : c.fields)
        fs.push_back(json::Array{u8(f.first), u8(f.second)});
      out.push_back(json::Object{{"d", u8(c.descriptor)}, {"a", int64_t(c.access)}, {"s", u8(c.super)},
                                 {"src", u8(c.source)}, {"m", std::move(ms)}, {"f", std::move(fs)}});
    }
    sendJson(res, std::move(out));
  });

  svr.Get("/api/dex/view", [](const httplib::Request &req, httplib::Response &res) {
    auto d = state.currentDex();
    if (!d)
      return sendError(res, "no DEX/APK loaded", 409);
    std::string sym = req.get_param_value("sym");
    std::string kind = req.has_param("view") ? req.get_param_value("view") : "java";
    bool deobf = req.get_param_value("deobf") == "1";
    auto t0 = std::chrono::steady_clock::now();
    DexSession::View v = d->view(sym, kind, deobf);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    json::Array marks;
    for (const DexSession::View::Mark &m : v.marks)
      marks.push_back(json::Object{{"line", m.line}, {"col", m.col}, {"len", m.len},
                                   {"method", u8(m.method)}});
    sendJson(res, json::Object{{"text", u8(v.text)}, {"error", u8(v.error)}, {"stats", v.stats},
                               {"seconds", secs}, {"decrypted", std::move(marks)}});
  });

  // Native libraries of the APK (lib/<abi>/*.so) and opening one as a
  // native session: the DEX's native methods give the Java_* exports their
  // JNI prototypes (registered process-wide before the library loads).
  svr.Get("/api/dex/native-libs", [](const httplib::Request &, httplib::Response &res) {
    auto d = state.currentDex();
    if (!d)
      return sendError(res, "no DEX/APK loaded", 409);
    json::Array out;
    for (const ApkLib &l : apkNativeLibs(d->path()))
      out.push_back(json::Object{{"entry", u8(l.entry)}, {"abi", u8(l.abi)},
                                 {"size", int64_t(l.size)}});
    sendJson(res, std::move(out));
  });
  svr.Post("/api/dex/open-native", [](const httplib::Request &req, httplib::Response &res) {
    auto d = state.currentDex();
    if (!d)
      return sendError(res, "no DEX/APK loaded", 409);
    auto body = parseBody(req, res);
    if (!body)
      return;
    std::string entry = body->getString("entry").value_or("").str();
    std::string err;
    std::string path = extractApkEntry(d->path(), entry, err);
    if (path.empty())
      return sendError(res, err);
    registerDexNatives(*d);
    if (!openSession(path, err))
      return sendError(res, path + ": " + err);
    sendJson(res, currentSessionJson());
  });

  svr.Get("/api/dex/xrefs", [](const httplib::Request &req, httplib::Response &res) {
    auto d = state.currentDex();
    if (!d)
      return sendError(res, "no DEX/APK loaded", 409);
    std::string ref = req.get_param_value("ref");
    json::Array to, from;
    for (const auto &r : d->xrefs(ref))
      to.push_back(json::Object{{"method", u8(r.method)}, {"pc", r.pc}, {"kind", r.kind}});
    for (const std::string &c : d->callees(ref))
      from.push_back(u8(c));
    sendJson(res, json::Object{{"refs", std::move(to)}, {"callees", std::move(from)}});
  });

  svr.Get("/api/dex/annotations", [](const httplib::Request &, httplib::Response &res) {
    auto d = state.currentDex();
    if (!d)
      return sendError(res, "no DEX/APK loaded", 409);
    json::Object names, comments;
    for (auto &[k, n] : d->names())
      names[json::fixUTF8(k)] = json::fixUTF8(n);
    for (auto &[k, c] : d->comments())
      comments[json::fixUTF8(k)] = json::fixUTF8(c);
    sendJson(res, json::Object{{"names", std::move(names)}, {"comments", std::move(comments)}});
  });

  svr.Post("/api/dex/annotate", [](const httplib::Request &req, httplib::Response &res) {
    auto d = state.currentDex();
    if (!d)
      return sendError(res, "no DEX/APK loaded", 409);
    auto body = parseBody(req, res);
    if (!body)
      return;
    std::string sym = body->getString("sym").value_or("").str(), error;
    if (auto n = body->getString("name"); n && !d->rename(sym, n->str(), error))
      return sendError(res, error);
    if (auto c = body->getString("comment"); c && !d->setComment(sym, c->str(), error))
      return sendError(res, error);
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Get("/api/dex/strings", [](const httplib::Request &, httplib::Response &res) {
    auto d = state.currentDex();
    if (!d)
      return sendError(res, "no DEX/APK loaded", 409);
    json::Array out;
    for (const auto &r : d->strings())
      out.push_back(json::Array{u8(r.text), u8(r.method), r.pc});
    sendJson(res, std::move(out));
  });

  // CVE matching (lib/Service/CVE.cpp): {id} (fetched from OSV and the fix
  // commit) or {advisory_file, patch_file}; the report text and its JSON.
  svr.Post("/api/cve", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    CveAdvisory adv;
    std::vector<PatchHunk> hunks;
    std::string notes;
    if (llvm::Error e = loadCveInputs(
            body->getString("id").value_or("").trim(),
            body->getString("advisory_file").value_or(""),
            body->getString("patch_file").value_or(""),
            body->getBoolean("fetch_patch").value_or(true), adv, hunks, notes,
            body->getString("advisory_text").value_or(""),
            body->getString("patch_text").value_or("")))
      return sendError(res, llvm::toString(std::move(e)));
    json::Object result;
    CvePackageHint hint{body->getString("package").value_or("").str(),
                        body->getString("package_version").value_or("").str(),
                        body->getString("ecosystem").value_or("").str(),
                        body->getString("source_dir").value_or("").str()};
    std::string text = matchCve(*s, adv, hunks, nullptr, &result, hint);
    result["text"] = text + notes;
    sendJson(res, std::move(result));
  });

  svr.Post("/api/loader", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    if (!s->isPE())
      return sendError(res, "loader emulation needs a PE image");
    EmulateOptions eo;
    if (auto st = body->getString("stopAt"); st && !st->empty())
      if (auto a = s->addressOf(st->str()))
        eo.stopAt = *a;
    if (auto args = body->getString("args"); args && !args->empty())
      eo.commandLine += " " + args->str();
    bool anyway = body->getBoolean("anyway").value_or(false);
    auto run = s->runLoader(eo, anyway);
    if (!run)
      return sendError(res, llvm::toString(run.takeError()));
    json::Array api, slots;
    for (auto &c : run->apiLog)
      api.push_back(c);
    for (auto &[slot, n] : run->resolvedSlots)
      slots.push_back(json::Object{{"addr", hex(slot)}, {"name", n}});
    sendJson(res, json::Object{{"stopReason", run->stopReason},
                               {"stoppedAt", hex(run->stoppedAt)},
                               {"handedOver", run->handedOver},
                               {"applied", run->handedOver || anyway},
                               {"api", std::move(api)},
                               {"slots", std::move(slots)},
                               {"session", sessionJson(*s)}});
  });

  svr.Get("/api/functions", [](const httplib::Request &, httplib::Response &res) {
    NEED_SESSION(s);
    json::Array arr;
    for (const FunctionInfo &f : s->functions()) {
      // The demangled name (C++ Itanium/MSVC), when it differs.
      std::string dm = llvm::demangle(f.name);
      json::Array row{hex(f.addr), f.name, int64_t(f.size),
                      int64_t(f.instructions)};
      if (dm != f.name || !f.tags.empty())
        row.push_back(dm != f.name ? dm : "");
      if (!f.tags.empty()) {
        json::Array tags;
        for (const std::string &t : f.tags)
          tags.push_back(t);
        row.push_back(std::move(tags));
      }
      arr.push_back(std::move(row));
    }
    sendJson(res, std::move(arr));
  });

  svr.Get("/api/bytes", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto addr = parseAddr(req.get_param_value("addr"));
    if (!addr)
      return sendError(res, "bad addr");
    size_t len = 4096;
    llvm::StringRef(req.get_param_value("len")).getAsInteger(10, len);
    len = std::min<size_t>(len, 1 << 16);
    auto img = s->image();
    auto bytes = img->bytesAt(*addr).take_front(len);
    sendJson(res, json::Object{{"addr", hex(*addr)},
                               {"hex", llvm::toHex(bytes, true)}});
  });

  svr.Get("/api/disasm", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto addr = parseAddr(req.get_param_value("addr"));
    if (!addr)
      return sendError(res, "bad addr");
    unsigned count = 200;
    llvm::StringRef(req.get_param_value("count")).getAsInteger(10, count);
    count = std::min(count, 5000u);
    auto img = s->image();
    auto comments = s->comments();
    json::Array arr;
    // before=1: the items that end at addr (scrolling up).
    bool before = req.get_param_value("before") == "1";
    for (const Insn &in : before ? s->listingBefore(*addr, count)
                                 : s->listing(*addr, count))
      arr.push_back(insnJson(*s, in, comments));
    sendJson(res, std::move(arr));
  });

  svr.Get("/api/function", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto addr = parseAddr(req.get_param_value("addr"));
    if (!addr)
      return sendError(res, "bad addr");
    auto start = s->functionContaining(*addr);
    if (!start)
      return sendJson(res, nullptr);
    auto img = s->image();
    FunctionExtent ext = s->disassembler().walk(*img, *start);
    json::Array insns;
    for (uint64_t a : ext.instructions)
      insns.push_back(hex(a));
    sendJson(res, json::Object{{"addr", hex(*start)},
                               {"end", hex(ext.end)},
                               {"name", s->displayName(*start)},
                               {"instructions", std::move(insns)}});
  });

  // Basic blocks of the function containing `addr`, for the graph view:
  // leaders are the entry, jump targets inside the function and what
  // follows a jump; edges are taken/fallthrough/jump, plus exits.
  svr.Get("/api/cfg", handleCfg);
  svr.Post("/api/cfg", handleCfg);

  svr.Get("/api/xrefs", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto addr = parseAddr(req.get_param_value("addr"));
    if (!addr)
      return sendError(res, "bad addr");
    json::Array arr;
    for (const Xref &x : s->xrefsTo(*addr))
      arr.push_back(json::Object{
          {"from", hex(x.from)},
          {"function", hex(x.function)},
          {"functionName", s->displayName(x.function)},
          {"kind", x.kind == XrefKind::Call   ? "call"
                   : x.kind == XrefKind::Jump ? "jump"
                                              : "data"}});
    sendJson(res, std::move(arr));
  });

  // Imports with their prototypes (platform headers or C++ mangling) and
  // how often the code refers to their slot.
  svr.Get("/api/imports", [](const httplib::Request &, httplib::Response &res) {
    NEED_SESSION(s);
    x86::Convention conv = s->defaultConvention();
    const PrototypeDB &db = PrototypeDB::forConvention(conv);
    json::Array arr;
    for (auto &[slot, full] : s->image()->importSlots()) {
      auto [dll, name] = llvm::StringRef(full).rsplit('!');
      if (name.empty())
        std::swap(dll, name);
      json::Object o{{"slot", hex(slot)},
                     {"dll", dll.str()},
                     {"name", name.str()},
                     {"refs", int64_t(s->xrefsTo(slot).size())}};
      std::string dem = llvm::demangle(name.str());
      if (dem != name)
        o["demangled"] = dem;
      if (auto p = db.function(name)) {
        o["prototype"] = p->text();
        o["source"] = p->source;
      }
      arr.push_back(std::move(o));
    }
    sendJson(res, json::Object{{"imports", std::move(arr)}});
  });

  // Exports with a prototype from the mangling, the platform headers, or
  // the function's analysis summary.
  svr.Get("/api/exports", [](const httplib::Request &, httplib::Response &res) {
    NEED_SESSION(s);
    x86::Convention conv = s->defaultConvention();
    const PrototypeDB &db = PrototypeDB::forConvention(conv);
    auto summaries = s->summaries(conv);
    json::Array arr;
    for (const BinaryImage::Export &e : s->image()->exports()) {
      json::Object o{{"name", e.name},
                     {"addr", e.addr ? hex(e.addr) : std::string()},
                     {"ordinal", int64_t(e.ordinal)}};
      if (!e.forwarder.empty())
        o["forwarder"] = e.forwarder;
      std::string dem = llvm::demangle(e.name);
      if (dem != e.name)
        o["demangled"] = dem;
      if (auto p = e.name.empty() ? std::nullopt : db.function(e.name)) {
        o["prototype"] = p->text();
        o["source"] = p->source;
      } else if (auto it = summaries.find(e.addr); it != summaries.end()) {
        o["prototype"] = it->second.prototype(conv);
        o["source"] = "analysis";
      }
      arr.push_back(std::move(o));
    }
    sendJson(res, json::Object{{"exports", std::move(arr)}});
  });

  svr.Get("/api/strings", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    std::string filter = llvm::StringRef(req.get_param_value("filter")).lower();
    json::Array arr;
    for (const StringRefInfo &str : s->strings()) {
      if (!filter.empty() &&
          llvm::StringRef(str.text).lower().find(filter) == std::string::npos)
        continue;
      if (arr.size() >= 5000)
        break;
      arr.push_back(json::Array{hex(str.addr), str.text.substr(0, 300), str.wide});
    }
    sendJson(res, std::move(arr));
  });

  svr.Get("/api/annotations", [](const httplib::Request &, httplib::Response &res) {
    NEED_SESSION(s);
    json::Object names, comments;
    for (auto &[a, n] : s->names())
      names[hex(a)] = n;
    for (auto &[a, c] : s->comments())
      comments[hex(a)] = c;
    sendJson(res, json::Object{{"names", std::move(names)},
                               {"comments", std::move(comments)}});
  });

  svr.Post("/api/annotate", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    auto addr = parseAddr(body->getString("addr").value_or(""));
    if (!addr)
      return sendError(res, "bad addr");
    if (auto n = body->getString("name"))
      s->setName(*addr, n->str());
    if (auto c = body->getString("comment"))
      s->setComment(*addr, c->str());
    sendJson(res, json::Object{{"ok", true}});
  });

  // --- JavaScript sessions ---
  // The formatted program (with the user's names) and its functions.
  // Optional ?deobf=0|1 switches between original (beautified) and deobfuscated views.
  svr.Get("/api/js/view", [](const httplib::Request &req, httplib::Response &res) {
    auto j = state.currentJs();
    if (!j)
      return sendError(res, "no JavaScript file is open", 409);
    if (req.has_param("deobf"))
      j->setDeobfuscated(req.get_param_value("deobf") == "1");
    auto v = j->view();
    json::Array fns;
    for (const auto &f : j->functions())
      fns.push_back(json::Object{{"label", u8(f.label)}, {"line", int64_t(f.line)}, {"params", int64_t(f.params)},
                                 {"comment", u8(j->comment(f.node))}});
    sendJson(res, json::Object{{"text", u8(v->text)},
                               {"functions", std::move(fns)},
                               {"deobf", j->isDeobfuscated()},
                               {"stats", j->isDeobfuscated() ? u8(j->deobfSummary()) : ""}});
  });
  svr.Get("/api/js/ir", [](const httplib::Request &, httplib::Response &res) {
    auto j = state.currentJs();
    if (!j)
      return sendError(res, "no JavaScript file is open", 409);
    sendJson(res, json::Object{{"text", u8(j->jsIR())}});
  });
  svr.Get("/api/js/strings", [](const httplib::Request &req, httplib::Response &res) {
    auto j = state.currentJs();
    if (!j)
      return sendError(res, "no JavaScript file is open", 409);
    if (req.has_param("deobf"))
      j->setDeobfuscated(req.get_param_value("deobf") == "1");
    json::Array arr;
    for (const auto &s : j->strings())
      arr.push_back(json::Object{{"value", u8(s.value)}, {"line", int64_t(s.line)}});
    sendJson(res, std::move(arr));
  });
  svr.Get("/api/js/libraries", [](const httplib::Request &req, httplib::Response &res) {
    auto j = state.currentJs();
    if (!j)
      return sendError(res, "no JavaScript file is open", 409);
    if (req.has_param("deobf"))
      j->setDeobfuscated(req.get_param_value("deobf") == "1");
    json::Array arr;
    for (const auto &m : j->libraries())
      arr.push_back(json::Object{{"kind", u8(m.kind)}, {"name", u8(m.name)}, {"detail", u8(m.detail)}});
    sendJson(res, std::move(arr));
  });
  svr.Post("/api/js/comment", [](const httplib::Request &req, httplib::Response &res) {
    auto j = state.currentJs();
    if (!j)
      return sendError(res, "no JavaScript file is open", 409);
    auto body = parseBody(req, res);
    if (!body)
      return;
    if (auto d = body->getBoolean("deobf"))
      j->setDeobfuscated(*d);
    unsigned line = unsigned(body->getInteger("line").value_or(0));
    std::string text = body->getString("comment").value_or("").trim().str();
    const js::Node *fn = nullptr;
    for (const auto &f : j->functions())
      if (f.line <= line)
        fn = f.node;
    if (!fn)
      return sendError(res, "no function at or before that line");
    j->setComment(fn, text);
    sendJson(res, json::Object{{"ok", true}});
  });
  // The variable at a view position (line, col: 1-based; col in UTF-16
  // units as the editor counts them).
  auto jsBindingAt = [](JsSession &j, const httplib::Request &req, std::string &err) -> const js::Binding * {
    unsigned line = unsigned(std::atoi(req.get_param_value("line").c_str()));
    unsigned col = unsigned(std::atoi(req.get_param_value("col").c_str()));
    auto v = j.view();
    size_t start = 0;
    for (unsigned l = 1; l < line && start != std::string::npos; ++l) {
      start = v->text.find('\n', start);
      if (start != std::string::npos)
        ++start;
    }
    if (!line || !col || start == std::string::npos) {
      err = "no such position";
      return nullptr;
    }
    // UTF-16 column -> byte column on that line
    unsigned units = 1, bytes = 1;
    for (size_t i = start; i < v->text.size() && v->text[i] != '\n' && units < col;) {
      unsigned char c = v->text[i];
      int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
      units += len == 4 ? 2 : 1;
      bytes += len;
      i += len;
    }
    const js::Binding *b = j.bindingAtView(line, bytes);
    if (!b)
      err = "not a variable (a keyword, property name, global or literal)";
    return b;
  };
  svr.Get("/api/js/binding", [jsBindingAt](const httplib::Request &req, httplib::Response &res) {
    auto j = state.currentJs();
    if (!j)
      return sendError(res, "no JavaScript file is open", 409);
    if (req.has_param("deobf"))
      j->setDeobfuscated(req.get_param_value("deobf") == "1");
    std::string err;
    const js::Binding *b = jsBindingAt(*j, req, err);
    if (!b)
      return sendJson(res, json::Object{{"variable", false}, {"reason", err}});
    std::string why = b->kind == js::Binding::Arguments ? "'arguments' cannot be renamed"
                      : b->dynamic ? "reachable by name (eval or with): renaming could break the code"
                      : b->exported ? "exported under this name" : "";
    sendJson(res, json::Object{{"variable", true},
                               {"name", u8(j->nameOf(b))},
                               {"original", u8(b->name)},
                               {"kind", js::bindingKindName(b->kind)},
                               {"uses", int64_t(b->refs.size())},
                               {"renamable", why.empty()},
                               {"reason", why}});
  });
  svr.Post("/api/js/rename", [jsBindingAt](const httplib::Request &req, httplib::Response &res) {
    auto j = state.currentJs();
    if (!j)
      return sendError(res, "no JavaScript file is open", 409);
    auto body = parseBody(req, res);
    if (!body)
      return;
    if (auto d = body->getBoolean("deobf"))
      j->setDeobfuscated(*d);
    httplib::Request q;
    q.params.emplace("line", std::to_string(body->getInteger("line").value_or(0)));
    q.params.emplace("col", std::to_string(body->getInteger("col").value_or(0)));
    std::string err;
    const js::Binding *b = jsBindingAt(*j, q, err);
    if (!b)
      return sendError(res, err);
    if (llvm::Error e = j->rename(b, body->getString("name").value_or("").trim().str()))
      return sendError(res, llvm::toString(std::move(e)));
    sendJson(res, json::Object{{"ok", true}});
  });

  // --- WebAssembly sessions ---
  svr.Get("/api/wasm/functions", [](const httplib::Request &, httplib::Response &res) {
    auto w = state.currentWasm();
    if (!w) return sendError(res, "no WebAssembly module is open", 409);
    json::Array arr;
    for (const auto &f : w->functions())
      arr.push_back(json::Object{{"index", int64_t(f.index)}, {"name", u8(f.name)},
                                 {"signature", u8(f.signature)}, {"imported", f.imported},
                                 {"exported", f.exported}, {"size", int64_t(f.byteSize)},
                                 {"insns", int64_t(f.insns)}});
    sendJson(res, std::move(arr));
  });
  svr.Get("/api/wasm/wat", [](const httplib::Request &req, httplib::Response &res) {
    auto w = state.currentWasm();
    if (!w) return sendError(res, "no WebAssembly module is open", 409);
    uint32_t idx = 0;
    if (llvm::StringRef(req.get_param_value("func")).getAsInteger(0, idx))
      return sendError(res, "bad func index");
    auto out = w->wat(idx, true);
    json::Array offs;
    for (uint32_t o : out.lineOffsets) offs.push_back(int64_t(o));
    sendJson(res, json::Object{{"text", u8(out.text)}, {"offsets", std::move(offs)}});
  });
  svr.Get("/api/wasm/lift", [](const httplib::Request &req, httplib::Response &res) {
    auto w = state.currentWasm();
    if (!w) return sendError(res, "no WebAssembly module is open", 409);
    uint32_t idx = 0;
    if (llvm::StringRef(req.get_param_value("func")).getAsInteger(0, idx))
      return sendError(res, "bad func index");
    bool deobf = !req.has_param("deobf") || req.get_param_value("deobf") != "0";
    bool mba = !req.has_param("mba") || req.get_param_value("mba") != "0";
    bool runStart = req.has_param("run_start") && req.get_param_value("run_start") == "1";
    bool devirt = req.has_param("devirt") && req.get_param_value("devirt") == "1";
    auto out = w->lift(idx, deobf, mba, runStart, devirt);
    sendJson(res, json::Object{{"ok", out.ok}, {"pseudo", u8(out.pseudoC)},
                               {"ir", u8(out.ir)}, {"llvm", u8(out.llvm)},
                               {"llvmOpt", u8(out.llvmOpt)}, {"stats", u8(out.stats)},
                               {"error", u8(out.error)}});
  });
  svr.Get("/api/wasm/strings", [](const httplib::Request &req, httplib::Response &res) {
    auto w = state.currentWasm();
    if (!w) return sendError(res, "no WebAssembly module is open", 409);
    bool runStart = req.has_param("run_start") && req.get_param_value("run_start") == "1";
    json::Array arr;
    for (const auto &s : w->strings(runStart))
      arr.push_back(json::Object{{"addr", hex(s.addr)}, {"value", u8(s.value)}});
    sendJson(res, std::move(arr));
  });
  svr.Get("/api/wasm/libraries", [](const httplib::Request &, httplib::Response &res) {
    auto w = state.currentWasm();
    if (!w) return sendError(res, "no WebAssembly module is open", 409);
    json::Array arr;
    for (const auto &m : w->libraries())
      arr.push_back(json::Object{{"kind", u8(m.kind)}, {"name", u8(m.name)}, {"detail", u8(m.detail)}});
    sendJson(res, std::move(arr));
  });
  svr.Post("/api/wasm/rename", [](const httplib::Request &req, httplib::Response &res) {
    auto w = state.currentWasm();
    if (!w) return sendError(res, "no WebAssembly module is open", 409);
    auto body = parseBody(req, res);
    if (!body) return;
    auto idx = body->getInteger("index");
    if (!idx || *idx < 0) return sendError(res, "missing index");
    w->renameFunc(static_cast<uint32_t>(*idx), body->getString("name").value_or("").str());
    sendJson(res, json::Object{{"ok", true}});
  });
  svr.Post("/api/wasm/comment", [](const httplib::Request &req, httplib::Response &res) {
    auto w = state.currentWasm();
    if (!w) return sendError(res, "no WebAssembly module is open", 409);
    auto body = parseBody(req, res);
    if (!body) return;
    auto off = body->getInteger("offset");
    if (!off || *off < 0) return sendError(res, "missing offset");
    w->setComment(static_cast<uint32_t>(*off), body->getString("comment").value_or("").str());
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Get("/api/extra", [](const httplib::Request &req, httplib::Response &res) {
    if (auto w = state.currentWasm()) {
      std::string v = w->extra(req.get_param_value("key"));
      return res.set_content(v.empty() ? "null" : v, "application/json");
    }
    if (auto j = state.currentJs()) {
      std::string v = j->extra(req.get_param_value("key"));
      return res.set_content(v.empty() ? "null" : v, "application/json");
    }
    if (auto d = state.currentDex()) {
      std::string v = d->extra(req.get_param_value("key"));
      return res.set_content(v.empty() ? "null" : v, "application/json");
    }
    NEED_SESSION(s);
    std::string v = s->extra(req.get_param_value("key"));
    res.set_content(v.empty() ? "null" : v, "application/json");
  });

  svr.Post("/api/extra", [](const httplib::Request &req, httplib::Response &res) {
    auto v = json::parse(req.body);
    if (!v) {
      llvm::consumeError(v.takeError());
      return sendError(res, "invalid JSON");
    }
    if (auto w = state.currentWasm()) {
      w->setExtra(req.get_param_value("key"), req.body);
      return sendJson(res, json::Object{{"ok", true}});
    }
    if (auto j = state.currentJs()) {
      j->setExtra(req.get_param_value("key"), req.body);
      return sendJson(res, json::Object{{"ok", true}});
    }
    if (auto d = state.currentDex()) {
      d->setExtra(req.get_param_value("key"), req.body);
      return sendJson(res, json::Object{{"ok", true}});
    }
    NEED_SESSION(s);
    s->setExtra(req.get_param_value("key"), req.body);
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Post("/api/lift", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    auto addr = parseAddr(body->getString("addr").value_or(""));
    if (!addr)
      return sendError(res, "bad addr");
    auto job = std::make_shared<Job>();
    job->addr = *addr;
    job->started = std::chrono::steady_clock::now();
    LiftRequest lr;
    lr.addr = *addr;
    lr.name = s->displayName(*addr);
    lr.abi = body->getString("abi").value_or("").str();
    lr.optimize = body->getBoolean("optimize").value_or(true);
    lr.resolve = body->getBoolean("resolve").value_or(false);
    lr.resolveIterations =
        unsigned(body->getInteger("resolveIterations").value_or(256));
    lr.mba = body->getBoolean("mba").value_or(false);
    lr.devirtualize = body->getBoolean("devirtualize").value_or(false);
    lr.snapshot = body->getBoolean("snapshot");
    lr.vectorize = body->getBoolean("vectorize").value_or(true);
    lr.returnRax = body->getString("returns").value_or("state") == "rax";
    lr.llvmOptLevel = unsigned(body->getInteger("optLevel").value_or(2));
    lr.cancel = &job->cancel;
    // The names the result contains (kept with the stored lift, so renames
    // update it).
    auto deps = std::make_shared<std::pair<std::mutex, std::set<uint64_t>>>();
    deps->second.insert(*addr);
    lr.nameOf = [s, deps](uint64_t t) {
      {
        std::lock_guard<std::mutex> g(deps->first);
        deps->second.insert(t);
      }
      return s->nameAt(t);
    };
    bool calleeArityOpt = body->getBoolean("calleeArity").value_or(true);
    unsigned calleeDepthOpt =
        unsigned(body->getInteger("calleeDepth").value_or(2));
    // Stored lifts: the address and every option that changes the result.
    std::string key = formatv("api:{0}:{1}:{2}:{3}:{4}:{5}:{6}:{7}:{8}:{9}:{10}:"
                              "{11}",
                              s->stateOfImage(), *addr, lr.abi, lr.optimize,
                              lr.resolve, lr.resolveIterations, lr.mba,
                              lr.vectorize, lr.returnRax, lr.llvmOptLevel,
                              calleeArityOpt, calleeDepthOpt)
                          .str() + (lr.devirtualize ? ":devirt" : "") +
                          (lr.snapshot.has_value()
                               ? (*lr.snapshot ? ":snap" : ":nosnap")
                               : "");
    bool fresh = body->getBoolean("fresh").value_or(false);
    if (!fresh)
      if (auto stored = s->cachedLift(key)) {
        job->stored = std::move(*stored);
        job->done = true;
      }
    job->key = key;
    job->name = lr.name;
    std::string id;
    {
      std::lock_guard<std::mutex> g(state.mu);
      // The same lift is already running (the user came back to the
      // function): join it.
      if (!job->done && !fresh)
        for (auto &[jid, j] : state.jobs)
          if (j->key == key && !j->done && !j->cancel)
            return sendJson(res, json::Object{{"job", jid}, {"joined", true}});
      id = std::to_string(state.nextJob++);
      state.jobs[id] = job;
      state.jobOrder.push_back(id);
      while (state.jobOrder.size() > 64) {
        auto old = state.jobs.find(state.jobOrder.front());
        if (old != state.jobs.end()) {
          old->second->cancel = true;
          state.jobs.erase(old);
        }
        state.jobOrder.pop_front();
      }
    }
    bool calleeArity = body->getBoolean("calleeArity").value_or(true);
    unsigned calleeDepth =
        unsigned(body->getInteger("calleeDepth").value_or(2));
    if (job->done)
      return sendJson(res, json::Object{{"job", id}, {"cached", true}});
    auto img = s->image();
    std::thread([job, img, lr, s, calleeArity, calleeDepth, key,
                 deps]() mutable {
      auto conv = common::parseConvention(lr.abi);
      if (lr.returnRax && calleeArity && conv &&
          *conv != x86::Convention::None) {
        AnalysisOptions ao;
        ao.convention = *conv;
        ao.roots = {lr.addr};
        ao.depth = calleeDepth;
        ao.skipRoots = true;
        ao.snapshot = lr.snapshot;
        // The lift's cancel flag stops the callee analysis too.
        std::thread watch([job] {
          while (!job->done && !job->callees.cancel) {
            if (job->cancel)
              job->callees.cancel = true;
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
          }
        });
        runAnalysis(*s, ao, job->callees);
        job->callees.cancel = true; // ends the watcher
        watch.join();
        x86::Convention c = *conv;
        lr.callees = [s, c](uint64_t t) { return s->summary(c, t); };
      }
      job->result = runLift(*img, lr);
      if (job->result.ok && !job->cancel) {
        json::Object o = liftResultJson(*job);
        std::string text;
        llvm::raw_string_ostream os(text);
        os << json::Value(std::move(o));
        std::lock_guard<std::mutex> g(deps->first);
        s->storeLift(key, job->addr, deps->second, text);
      }
      job->done = true;
    }).detach();
    sendJson(res, json::Object{{"job", id}});
  });

  svr.Get(R"(/api/jobs/(\d+))", [](const httplib::Request &req, httplib::Response &res) {
    std::shared_ptr<Job> job;
    {
      std::lock_guard<std::mutex> g(state.mu);
      auto it = state.jobs.find(req.matches[1]);
      if (it != state.jobs.end())
        job = it->second;
    }
    if (!job)
      return sendError(res, "no such job", 404);
    double elapsed = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - job->started)
                         .count();
    if (!job->done) {
      std::string phase;
      {
        std::lock_guard<std::mutex> g(job->callees.mu);
        phase = job->callees.phase;
      }
      json::Object o{{"done", false}, {"elapsed", elapsed}};
      if (job->callees.running)
        o["phase"] = formatv("callees: {0} {1}/{2}", phase,
                             job->callees.done.load(), job->callees.total.load())
                         .str();
      return sendJson(res, std::move(o));
    }
    // The user's variable names in the pseudo C (stored lifts keep the
    // printer's names), and its variables as shown: only they can be
    // renamed (n in the C tab).
    auto withVarNames = [&](json::Object &o) {
      std::shared_ptr<Session> s = state.current();
      auto *pc = o.getObject("pseudoC");
      if (!s || !pc)
        return;
      auto t = pc->getString("text");
      if (!t)
        return;
      std::string text = applyVarNames(*t, s->varNames(job->addr));
      json::Array vars;
      for (const std::string &v : pseudoVariables(text))
        vars.push_back(v);
      (*pc)["text"] = std::move(text);
      (*pc)["variables"] = std::move(vars);
    };
    if (!job->stored.empty()) {
      auto v = json::parse(job->stored);
      if (v) {
        if (auto *o = v->getAsObject()) {
          (*o)["cached"] = true;
          withVarNames(*o);
        }
        return sendJson(res, std::move(*v));
      }
      consumeError(v.takeError());
    }
    json::Object o = liftResultJson(*job);
    withVarNames(o);
    sendJson(res, std::move(o));
  });

  // The lifts that ran or run in the background (newest last).
  svr.Get("/api/jobs", [](const httplib::Request &, httplib::Response &res) {
    json::Array arr;
    std::lock_guard<std::mutex> g(state.mu);
    auto now = std::chrono::steady_clock::now();
    for (const std::string &id : state.jobOrder) {
      auto it = state.jobs.find(id);
      if (it == state.jobs.end())
        continue;
      Job &j = *it->second;
      std::string phase;
      {
        std::lock_guard<std::mutex> g2(j.callees.mu);
        phase = j.callees.phase;
      }
      json::Object o{{"id", id},
                     {"addr", hex(j.addr)},
                     {"name", j.name},
                     {"done", j.done.load()},
                     {"cancelled", j.cancel.load()},
                     {"stored", !j.stored.empty()},
                     {"elapsed", j.done && j.stored.empty()
                                     ? j.result.seconds
                                     : std::chrono::duration<double>(now - j.started).count()}};
      if (j.done && j.stored.empty())
        o["ok"] = j.result.ok;
      if (!j.done && j.callees.running)
        o["phase"] = "callees: " + phase;
      arr.push_back(std::move(o));
    }
    sendJson(res, std::move(arr));
  });

  svr.Delete(R"(/api/jobs/(\d+))", [](const httplib::Request &req, httplib::Response &res) {
    std::lock_guard<std::mutex> g(state.mu);
    auto it = state.jobs.find(req.matches[1]);
    if (it != state.jobs.end())
      it->second->cancel = true;
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Post("/api/analyze", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    auto conv = common::parseConvention(
        body->getString("abi").value_or(s->defaultAbi()));
    if (!conv || *conv == x86::Convention::None)
      return sendError(res, "the analysis needs a calling convention");
    std::lock_guard<std::mutex> g(state.mu);
    if (state.analysis && state.analysis->running)
      return sendError(res, "an analysis is already running", 409);
    auto prog = std::make_shared<AnalysisProgress>();
    prog->running = true;
    state.analysis = prog;
    state.analysisConv = *conv;
    AnalysisOptions ao;
    ao.convention = *conv;
    ao.reuse = !body->getBoolean("redo").value_or(false);
    ao.threads = unsigned(body->getInteger("threads").value_or(0));
    if (auto sn = body->getBoolean("snapshot"))
      ao.snapshot = *sn;
    std::thread([s, prog, ao] { runAnalysis(*s, ao, *prog); }).detach();
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Get("/api/analyze", [](const httplib::Request &, httplib::Response &res) {
    std::shared_ptr<AnalysisProgress> p;
    {
      std::lock_guard<std::mutex> g(state.mu);
      p = state.analysis;
    }
    if (!p)
      return sendJson(res, json::Object{{"running", false}});
    std::string phase;
    {
      std::lock_guard<std::mutex> g(p->mu);
      phase = p->phase;
    }
    double secs = p->running
                      ? std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - p->started)
                            .count()
                      : p->seconds;
    sendJson(res, json::Object{{"running", p->running.load()},
                               {"phase", phase},
                               {"total", p->total.load()},
                               {"done", p->done.load()},
                               {"incomplete", p->incomplete.load()},
                               {"failed", p->failed.load()},
                               {"seconds", secs}});
  });

  svr.Delete("/api/analyze", [](const httplib::Request &, httplib::Response &res) {
    std::lock_guard<std::mutex> g(state.mu);
    if (state.analysis)
      state.analysis->cancel = true;
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Get("/api/summaries", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    std::string abi = req.get_param_value("abi");
    if (abi.empty())
      abi = s->defaultAbi();
    auto conv = common::parseConvention(abi);
    if (!conv || *conv == x86::Convention::None)
      return sendJson(res, json::Array{});
    json::Array arr;
    for (auto &[a, c] : s->summaries(*conv))
      arr.push_back(json::Array{hex(a), c.intArgs, c.fpArgs, c.stackArgs,
                                c.returnsRax, c.complete, c.source,
                                c.prototype(*conv), c.returnsFP});
    sendJson(res, std::move(arr));
  });

  svr.Post("/api/agent/name-all", [](const httplib::Request &req, httplib::Response &res) {
    // A JavaScript file: functions and their variables (see runJsNaming).
    if (auto j = state.currentJs()) {
      auto body = parseBody(req, res);
      if (!body)
        return;
      std::lock_guard<std::mutex> g(state.mu);
      if (state.naming && state.naming->running)
        return sendError(res, "naming is already running", 409);
      NamingOptions no;
      no.onlyObfuscated = body->getBoolean("onlyObfuscated").value_or(true);
      no.comments = body->getBoolean("comments").value_or(true);
      no.variables = body->getBoolean("variables").value_or(true);
      no.maxFunctions = unsigned(body->getInteger("maxFunctions").value_or(0));
      no.minConfidence = body->getNumber("minConfidence").value_or(0.0);
      auto job = std::make_shared<NamingJob>();
      state.naming = job;
      std::thread([j, job, no] { runJsNaming(j, job, no); }).detach();
      return sendJson(res, json::Object{{"ok", true}});
    }
    // A DEX/APK session: classes and methods (see runDexNaming).
    if (auto d = state.currentDex()) {
      auto body = parseBody(req, res);
      if (!body)
        return;
      std::lock_guard<std::mutex> g(state.mu);
      if (state.naming && state.naming->running)
        return sendError(res, "naming is already running", 409);
      NamingOptions no;
      no.onlyUnnamed = body->getBoolean("onlyUnnamed").value_or(true);
      no.onlyObfuscated = body->getBoolean("onlyObfuscated").value_or(true);
      no.comments = body->getBoolean("comments").value_or(true);
      no.maxFunctions = unsigned(body->getInteger("maxFunctions").value_or(0));
      no.parallel = unsigned(std::clamp<int64_t>(body->getInteger("parallel").value_or(1), 1, 16));
      no.minConfidence = body->getNumber("minConfidence").value_or(0.0);
      bool classes = body->getBoolean("classes").value_or(true);
      bool methods = body->getBoolean("methods").value_or(true);
      auto job = std::make_shared<NamingJob>();
      state.naming = job;
      std::thread([d, job, no, classes, methods] {
        runDexNaming(d, job, no, classes, methods);
      }).detach();
      return sendJson(res, json::Object{{"ok", true}});
    }
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    std::lock_guard<std::mutex> g(state.mu);
    if (state.naming && state.naming->running)
      return sendError(res, "naming is already running", 409);
    NamingOptions no;
    no.onlyUnnamed = body->getBoolean("onlyUnnamed").value_or(true);
    no.comments = body->getBoolean("comments").value_or(true);
    no.variables = body->getBoolean("variables").value_or(true);
    no.maxFunctions = unsigned(body->getInteger("maxFunctions").value_or(0));
    no.parallel = unsigned(std::clamp<int64_t>(body->getInteger("parallel").value_or(1), 1, 16));
    no.minConfidence = body->getNumber("minConfidence").value_or(0.0);
    auto job = std::make_shared<NamingJob>();
    state.naming = job;
    std::thread([s, job, no] { runNaming(s, job, no); }).detach();
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Get("/api/agent/name-all", [](const httplib::Request &, httplib::Response &res) {
    std::shared_ptr<NamingJob> j;
    {
      std::lock_guard<std::mutex> g(state.mu);
      j = state.naming;
    }
    if (!j)
      return sendJson(res, json::Object{{"running", false}});
    std::lock_guard<std::mutex> g(j->mu);
    sendJson(res, json::Object{
                      {"running", j->running.load()},
                      {"phase", j->phase},
                      {"current", j->current},
                      {"error", j->error},
                      {"total", j->total.load()},
                      {"done", j->done.load()},
                      {"renamed", j->renamed.load()},
                      {"variables", j->variables.load()},
                      {"skipped", j->skipped.load()},
                      {"failed", j->failed.load()},
                      {"seconds", std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - j->started)
                                      .count()},
                      {"log", json::Array(j->log)}});
  });

  svr.Delete("/api/agent/name-all", [](const httplib::Request &, httplib::Response &res) {
    std::lock_guard<std::mutex> g(state.mu);
    if (state.naming)
      state.naming->cancel = true;
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Post("/api/patch", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    PatchOptions po = patchOptions(*body);
    if (po.functions.empty())
      return sendError(res, "no functions selected");
    std::lock_guard<std::mutex> g(state.mu);
    if (state.patch && state.patch->running)
      return sendError(res, "a patch build is already running", 409);
    auto job = std::make_shared<PatchJob>();
    state.patch = job;
    std::thread([s, job, po] {
      job->result = buildPatchedBinary(*s, po, &job->cancel);
      job->running = false;
    }).detach();
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Get("/api/patch", [](const httplib::Request &, httplib::Response &res) {
    std::shared_ptr<PatchJob> j;
    {
      std::lock_guard<std::mutex> g(state.mu);
      j = state.patch;
    }
    if (!j)
      return sendJson(res, json::Object{{"running", false}});
    if (j->running)
      return sendJson(res, json::Object{
                               {"running", true},
                               {"elapsed", std::chrono::duration<double>(
                                               std::chrono::steady_clock::now() - j->started)
                                               .count()}});
    json::Object o{{"running", false}, {"result", patchResultJson(j->result)}};
    sendJson(res, std::move(o));
  });

  svr.Delete("/api/patch", [](const httplib::Request &, httplib::Response &res) {
    std::lock_guard<std::mutex> g(state.mu);
    if (state.patch)
      state.patch->cancel = true;
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Post("/api/patch/ir", [](const httplib::Request &req, httplib::Response &res) {
    NEED_SESSION(s);
    auto body = parseBody(req, res);
    if (!body)
      return;
    PatchOptions po = patchOptions(*body);
    if (po.functions.empty())
      return sendError(res, "no functions selected");
    std::string err;
    std::string ir = exportPatchIR(*s, po, err);
    if (ir.empty())
      return sendError(res, err);
    res.set_header("Content-Disposition",
                   "attachment; filename=\"" +
                       llvm::sys::path::filename(s->path()).str() +
                       ".kraftwerk.ll\"");
    res.set_content(ir, "text/plain");
  });

  svr.Get("/api/agent/config", [](const httplib::Request &, httplib::Response &res) {
    sendJson(res, agentConfigJson());
  });

  svr.Post("/api/agent/config", [](const httplib::Request &req, httplib::Response &res) {
    auto body = parseBody(req, res);
    if (!body)
      return;
    {
      std::lock_guard<std::mutex> g(state.mu);
      AgentConfig &c = state.agent;
      if (auto e = body->getString("endpoint"))
        c.endpoint = e->str();
      if (auto m = body->getString("model"))
        c.model = m->str();
      if (auto t = body->getNumber("temperature"))
        c.temperature = *t;
      if (auto n = body->getInteger("maxSteps"))
        c.maxSteps = unsigned(std::clamp<int64_t>(*n, 1, 200));
      if (auto n = body->getInteger("maxToolChars"))
        c.maxToolChars = unsigned(std::clamp<int64_t>(*n, 500, 200000));
      if (auto k = body->getString("apiKey"))
        c.apiKey = k->str();
    }
    sendJson(res, agentConfigJson());
  });

  svr.Get("/api/agent/models", [](const httplib::Request &, httplib::Response &res) {
    std::string endpoint;
    {
      std::lock_guard<std::mutex> g(state.mu);
      endpoint = state.agent.endpoint;
    }
    Endpoint ep = splitEndpoint(endpoint);
    httplib::Client cli(ep.origin);
    cli.set_connection_timeout(3);
    cli.set_read_timeout(10);
    auto r = cli.Get(ep.prefix + "/models");
    if (!r)
      return sendJson(res, json::Object{{"reachable", false},
                                        {"local", isLocalEndpoint(endpoint)},
                                        {"error", httplib::to_string(r.error())}});
    json::Array names;
    auto v = json::parse(r->body);
    if (v) {
      if (auto *o = v->getAsObject())
        if (auto *data = o->getArray("data"))
          for (auto &m : *data)
            if (auto *mo = m.getAsObject())
              if (auto id = mo->getString("id"))
                names.push_back(id->str());
    } else {
      llvm::consumeError(v.takeError());
    }
    sendJson(res, json::Object{{"reachable", r->status == 200},
                               {"local", isLocalEndpoint(endpoint)},
                               {"models", std::move(names)}});
  });

  svr.Get("/api/agent/tools", [](const httplib::Request &, httplib::Response &res) {
    sendJson(res, state.currentWasm() ? wasmToolSchemas()
                  : state.currentJs() ? jsToolSchemas()
                  : state.currentDex() ? dexToolSchemas()
                  : toolSchemas());
  });

  svr.Post("/api/agent/stop", [](const httplib::Request &, httplib::Response &res) {
    state.agentCancel = true;
    sendJson(res, json::Object{{"ok", true}});
  });

  svr.Post("/api/agent/tool", [](const httplib::Request &req, httplib::Response &res) {
    // Run one tool directly (UI testing and debugging of tools).
    auto body = parseBody(req, res);
    if (!body)
      return;
    std::string name = body->getString("name").value_or("").str();
    std::string args = "{}";
    if (const json::Value *a = body->get("arguments")) {
      llvm::raw_string_ostream os(args);
      args.clear();
      os << *a;
    }
    if (auto w = state.currentWasm()) {
      WasmToolContext wctx{*w, state.results, nullptr};
      return sendJson(res, json::Object{{"output", runWasmTool(wctx, name, args)}});
    }
    if (auto js = state.currentJs()) {
      JsToolContext jctx{*js, state.results, nullptr};
      return sendJson(res, json::Object{{"output", runJsTool(jctx, name, args)}});
    }
    if (auto dex = state.currentDex()) {
      DexToolContext dctx{*dex, state.results, nullptr};
      return sendJson(res, json::Object{{"output", runDexTool(dctx, name, args)}});
    }
    NEED_SESSION(s);
    std::atomic<bool> cancel{false};
    ToolContext tctx{*s, state.results, &cancel, nullptr, ""};
    sendJson(res, json::Object{{"output", runTool(tctx, name, args)}});
  });

  svr.Post("/api/agent", [](const httplib::Request &req, httplib::Response &res) {
    auto body = parseBody(req, res);
    if (!body)
      return;
    auto shared = std::make_shared<json::Object>(std::move(*body));
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_chunked_content_provider(
        "text/event-stream", [shared](size_t, httplib::DataSink &sink) {
          runAgent(std::move(*shared), sink);
          sink.done();
          return true;
        });
  });
}

} // namespace

namespace {
json::Object liftResultJson(const Job &job) {
    const LiftResult &r = job.result;
  json::Array diags;
  for (auto &d : r.diagnostics)
    diags.push_back(json::Object{{"addr", d.addr ? hex(d.addr) : std::string()},
                                 {"kind", d.kind},
                                 {"message", d.message}});
  return json::Object{
                    {"done", true},
                    {"ok", r.ok},
                    {"error", r.error},
                    {"addr", hex(job.addr)},
                    {"mach", viewJson(r.mach)},
                    {"llvm", viewJson(r.llvm)},
                    {"llvmOpt", viewJson(r.llvmOpt)},
                    {"asm", viewJson(r.assembly)},
                    {"pseudoC", viewJson(r.pseudoC)},
                    {"diagnostics", std::move(diags)},
                    {"stats", json::Object{{"iterations", r.stats.iterations},
                                           {"tables", r.stats.tables},
                                           {"constantTargets", r.stats.constantTargets},
                                           {"foldedBranches", r.stats.foldedBranches},
                                           {"provenBranches", r.stats.provenBranches},
                                           {"unresolved", r.stats.unresolved},
                                           {"revoked", r.stats.revoked}}},
                    {"mba", json::Object{{"ran", r.mba.ran},
                                         {"candidates", r.mba.candidates},
                                         {"simplified", r.mba.simplified},
                                         {"rejected", r.mba.rejected},
                                         {"llvmSimplified", r.mba.llvmSimplified},
                                         {"llvmOpaque", r.mba.llvmOpaque},
                                         {"small", r.mba.small}}},
                    // Only when resolution ran (otherwise every indirect
                    // jump would look unresolved).
                    {"resolution", r.stats.iterations
                                       ? json::Value(resolutionJson(r.stats))
                                       : json::Value(nullptr)},
                    {"instructions", r.instructions},
                    {"ops", r.ops},
                    {"seconds", r.seconds}};
}
} // namespace

int main(int argc, char **argv) {
  llvm::InitLLVM init(argc, argv);
  kraftwerk::installCopyrightVersion();
  llvm::cl::ParseCommandLineOptions(
      argc, argv, kraftwerk::withCopyright("Kraftwerk Studio server\n").c_str());
  initializeLiftPipeline();
  service::Session::setOpenAsSnapshot(snapshotOpt);
  BinaryImage::setPreferredSlice(sliceOpt);
  state.agent.endpoint = llmEndpoint;
  state.agent.model = llmModel;

  if (!oneTool.empty() || oneAnalyze || !onePatch.empty() || !oneCfg.empty() ||
      oneNameAll) {
    if (inputFile.empty()) {
      llvm::errs() << "need BINARY\n";
      return 1;
    }
    if (oneNameAll && JsSession::looksLikeJs(inputFile)) {
      auto opened = JsSession::open(inputFile);
      if (!opened) {
        llvm::errs() << inputFile << ": " << llvm::toString(opened.takeError()) << "\n";
        return 1;
      }
      std::shared_ptr<JsSession> jp(std::move(*opened));
      json::Object args;
      if (!oneToolArgs.empty()) {
        auto v = json::parse(oneToolArgs);
        if (!v || !v->getAsObject()) {
          llvm::errs() << "--tool-args must be a JSON object\n";
          return 1;
        }
        args = *v->getAsObject();
      }
      NamingOptions no;
      no.onlyObfuscated = args.getBoolean("onlyObfuscated").value_or(true);
      no.comments = args.getBoolean("comments").value_or(true);
      no.variables = args.getBoolean("variables").value_or(true);
      no.maxFunctions = unsigned(args.getInteger("maxFunctions").value_or(0));
      no.minConfidence = args.getNumber("minConfidence").value_or(0.0);
      auto job = std::make_shared<NamingJob>();
      runJsNaming(jp, job, no);
      for (const json::Value &e : job->log)
        if (const json::Object *o = e.getAsObject()) {
          llvm::outs() << "line " << o->getInteger("line").value_or(0) << " -> ";
          if (auto err = o->getString("error"))
            llvm::outs() << "error: " << *err;
          else
            llvm::outs() << o->getString("name").value_or("")
                         << (o->getBoolean("kept").value_or(false) ? " (kept)" : "")
                         << (o->getBoolean("skipped").value_or(false) ? " (skipped)" : "");
          if (auto nv = o->getInteger("variables"); nv && *nv)
            llvm::outs() << " (" << *nv << " variables)";
          llvm::outs() << "\n";
        }
      llvm::outs() << job->renamed << " renamed, " << job->variables << " variables named, "
                   << job->failed << " failed, " << job->skipped << " skipped of " << job->total << "\n";
      if (!job->error.empty())
        llvm::errs() << job->error << "\n";
      return job->error.empty() ? 0 : 1;
    }
    if (oneNameAll && !DexSession::looksLikeDex(inputFile)) {
      // Native: the same job as Studio's "Name functions…", printed.
      auto opened = Session::open(inputFile);
      if (!opened) {
        llvm::errs() << inputFile << ": " << llvm::toString(opened.takeError()) << "\n";
        return 1;
      }
      std::shared_ptr<Session> sp(std::move(*opened));
      json::Object args;
      if (!oneToolArgs.empty()) {
        auto v = json::parse(oneToolArgs);
        if (!v || !v->getAsObject()) {
          llvm::errs() << "--tool-args must be a JSON object\n";
          return 1;
        }
        args = *v->getAsObject();
      }
      NamingOptions no;
      no.onlyUnnamed = args.getBoolean("onlyUnnamed").value_or(true);
      no.comments = args.getBoolean("comments").value_or(true);
      no.variables = args.getBoolean("variables").value_or(true);
      no.maxFunctions = unsigned(args.getInteger("maxFunctions").value_or(0));
      no.minConfidence = args.getNumber("minConfidence").value_or(0.0);
      auto job = std::make_shared<NamingJob>();
      runNaming(sp, job, no);
      for (const json::Value &e : job->log)
        if (const json::Object *o = e.getAsObject()) {
          llvm::outs() << o->getString("addr").value_or("") << " -> ";
          if (auto err = o->getString("error"))
            llvm::outs() << "error: " << *err;
          else
            llvm::outs() << o->getString("name").value_or("")
                         << (o->getBoolean("skipped").value_or(false) ? " (skipped)" : "");
          if (auto nv = o->getInteger("variables"); nv && *nv)
            llvm::outs() << " (" << *nv << " variables)";
          llvm::outs() << "\n";
        }
      llvm::outs() << job->renamed << " renamed, " << job->variables << " variables named, "
                   << job->failed << " failed, " << job->skipped << " skipped of " << job->total << "\n";
      if (!job->error.empty())
        llvm::errs() << job->error << "\n";
      return job->error.empty() ? 0 : 1;
    }
    if (oneNameAll) {
      auto d = DexSession::open(inputFile);
      if (!d) {
        llvm::errs() << inputFile << ": " << llvm::toString(d.takeError()) << "\n";
        return 1;
      }
      std::shared_ptr<DexSession> dp = std::move(*d);
      json::Object args;
      if (!oneToolArgs.empty()) {
        auto v = json::parse(oneToolArgs);
        if (!v || !v->getAsObject()) {
          llvm::errs() << "--tool-args must be a JSON object\n";
          return 1;
        }
        args = *v->getAsObject();
      }
      NamingOptions no;
      no.onlyUnnamed = args.getBoolean("onlyUnnamed").value_or(true);
      no.onlyObfuscated = args.getBoolean("onlyObfuscated").value_or(true);
      no.comments = args.getBoolean("comments").value_or(true);
      no.maxFunctions = unsigned(args.getInteger("maxFunctions").value_or(0));
      no.minConfidence = args.getNumber("minConfidence").value_or(0.0);
      auto job = std::make_shared<NamingJob>();
      runDexNaming(dp, job, no, args.getBoolean("classes").value_or(true),
                   args.getBoolean("methods").value_or(true));
      for (const json::Value &e : job->log)
        if (const json::Object *o = e.getAsObject()) {
          llvm::outs() << o->getString("sym").value_or("") << " -> ";
          if (auto err = o->getString("error"))
            llvm::outs() << "error: " << *err;
          else
            llvm::outs() << o->getString("name").value_or("")
                         << (o->getBoolean("skipped").value_or(false) ? " (skipped)" : "");
          llvm::outs() << "\n";
        }
      llvm::outs() << job->renamed << " renamed, " << job->failed << " failed, "
                   << job->skipped << " skipped of " << job->total << "\n";
      if (!job->error.empty())
        llvm::errs() << job->error << "\n";
      return job->error.empty() ? 0 : 1;
    }
    if (!oneTool.empty() && WasmSession::looksLikeWasm(inputFile)) {
      auto w = WasmSession::open(inputFile);
      if (!w) {
        llvm::errs() << inputFile << ": " << llvm::toString(w.takeError()) << "\n";
        return 1;
      }
      WasmToolContext wctx{**w, state.results, nullptr};
      std::string out = runWasmTool(wctx, oneTool, oneToolArgs);
      llvm::outs() << out;
      return llvm::StringRef(out).starts_with("error:") ? 1 : 0;
    }
    if (!oneTool.empty() && JsSession::looksLikeJs(inputFile)) {
      auto j = JsSession::open(inputFile);
      if (!j) {
        llvm::errs() << inputFile << ": " << llvm::toString(j.takeError()) << "\n";
        return 1;
      }
      JsToolContext jctx{**j, state.results, nullptr};
      std::string out = runJsTool(jctx, oneTool, oneToolArgs);
      llvm::outs() << out;
      return llvm::StringRef(out).starts_with("error:") ? 1 : 0;
    }
    if (!oneTool.empty() && DexSession::looksLikeDex(inputFile)) {
      auto d = DexSession::open(inputFile);
      if (!d) {
        llvm::errs() << inputFile << ": " << llvm::toString(d.takeError()) << "\n";
        return 1;
      }
      DexToolContext dctx{**d, state.results, nullptr};
      std::string out = runDexTool(dctx, oneTool, oneToolArgs);
      llvm::outs() << out;
      return llvm::StringRef(out).starts_with("error:") ? 1 : 0;
    }
    auto opened = Session::open(inputFile);
    if (!opened) {
      llvm::errs() << inputFile << ": " << llvm::toString(opened.takeError())
                   << "\n";
      return 1;
    }
    Session &s = **opened;
    x86::Convention conv =
        s.defaultConvention();
    if (!oneTool.empty()) {
      std::atomic<bool> cancel{false};
      ToolContext tctx{s, state.results, &cancel, nullptr, ""};
      llvm::outs() << runTool(tctx, oneTool, oneToolArgs);
      return 0;
    }
    if (!oneCfg.empty()) {
      auto a = s.addressOf(oneCfg);
      if (!a) {
        llvm::errs() << "unknown function " << oneCfg << "\n";
        return 1;
      }
      std::shared_ptr<Session> sp = std::move(*opened);
      state.session = sp;
      json::Object body{{"addr", hex(*a)}};
      if (oneCfgResolve) {
        LiftRequest lr;
        lr.addr = *a;
        lr.abi = sp->defaultAbi();
        lr.resolve = true;
        lr.mba = oneCfgMBA;
        lr.wantLLVM = lr.wantLLVMOpt = lr.wantAsm = false;
        LiftResult r = runLift(*sp->image(), lr);
        if (r.stats.iterations)
          body["resolution"] = resolutionJson(r.stats);
      }
      httplib::Request rq;
      rq.method = "POST";
      rq.body = formatv("{0}", json::Value(std::move(body))).str();
      httplib::Response rs;
      handleCfg(rq, rs);
      llvm::outs() << rs.body << "\n";
      return rs.status >= 400 ? 1 : 0;
    }
    if (oneAnalyze) {
      AnalysisOptions ao;
      ao.convention = conv;
      ao.reuse = false;
      AnalysisProgress prog;
      runAnalysis(s, ao, prog);
      for (auto &[a, c] : s.summaries(conv))
        llvm::outs() << hex(a) << " " << s.displayName(a) << ": "
                     << c.prototype(conv)
                     << (c.complete ? "" : "  ? " + c.source) << "\n";
      return 0;
    }
    PatchOptions po;
    llvm::SmallVector<llvm::StringRef> parts;
    llvm::StringRef(onePatch).split(parts, ',', -1, false);
    for (llvm::StringRef p : parts) {
      auto a = s.addressOf(p.trim().str());
      if (!a) {
        llvm::errs() << "unknown function " << p << "\n";
        return 1;
      }
      po.functions.push_back(*a);
    }
    po.wipeOriginal = onePatchWipe;
    po.output = onePatchOut;
    PatchResult r = buildPatchedBinary(s, po);
    if (!r.ok) {
      llvm::outs() << "error: " << r.error << "\n";
      for (auto &f : r.functions)
        llvm::outs() << f.name << ": " << f.status << "\n";
      return 1;
    }
    for (auto &f : r.functions)
      llvm::outs() << f.name << ": " << f.status << (f.wiped ? ", wiped" : "")
                   << "; " << f.verification << "\n";
    for (auto &n : r.notes)
      llvm::outs() << "note: " << n << "\n";
    return 0;
  }

  if (!inputFile.empty()) {
    std::string err;
    if (!openSession(inputFile, err)) {
      llvm::errs() << inputFile << ": " << err << "\n";
      return 1;
    }
  }

  httplib::Server svr;
  // No SO_REUSEPORT (httplib's default): a second server on the same port
  // must fail instead of silently sharing connections with the first.
  svr.set_socket_options([](socket_t sock) {
    int yes = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR,
               reinterpret_cast<const char *>(&yes), sizeof(yes));
  });
  svr.set_payload_max_length(512ull << 20);
  svr.set_read_timeout(60);
  svr.set_write_timeout(900);
  // Requests only from this server's own pages and from non-browser
  // clients. The API opens and reads any file this user can read and
  // writes files, so:
  // - the Host header must name this server (a DNS-rebinding page has its
  //   own host name there, while resolving it to 127.0.0.1);
  // - a state-changing request from a browser (it sends Origin) must come
  //   from this server's origin: other sites may POST here without a CORS
  //   preflight ("simple" requests), and the server would act on them.
  // curl and the tools send no Origin and are not affected.
  svr.set_pre_routing_handler([](const httplib::Request &req,
                                 httplib::Response &res) {
    std::string p = std::to_string(unsigned(port));
    std::vector<std::string> hosts = {"127.0.0.1:" + p, "localhost:" + p,
                                      "[::1]:" + p};
    std::string h = host;
    hosts.push_back((h.find(':') != std::string::npos ? "[" + h + "]" : h) +
                    ":" + p);
    std::string reqHost = req.get_header_value("Host");
    bool hostOk = llvm::is_contained(hosts, reqHost);
    if (!hostOk) {
      res.status = 403;
      res.set_content("forbidden: unexpected Host header '" + reqHost +
                          "' (open Studio as http://127.0.0.1:" + p + "/)",
                      "text/plain");
      return httplib::Server::HandlerResponse::Handled;
    }
    bool safe = req.method == "GET" || req.method == "HEAD" ||
                req.method == "OPTIONS";
    if (!safe && req.has_header("Origin")) {
      std::string origin = req.get_header_value("Origin");
      bool originOk = false;
      for (const std::string &hp : hosts)
        originOk |= origin == "http://" + hp;
      if (!originOk) {
        res.status = 403;
        res.set_content("forbidden: cross-origin request from '" + origin + "'",
                        "text/plain");
        return httplib::Server::HandlerResponse::Handled;
      }
    }
    return httplib::Server::HandlerResponse::Unhandled;
  });
  addRoutes(svr);

  std::string web = webDir;
  if (web.empty()) {
    // An installed release: share/kraftwerk/web next to bin/, or web/ next
    // to the executable; then the source tree when run from a build.
    std::string exe = llvm::sys::fs::getMainExecutable(
        argv[0], reinterpret_cast<void *>(&addRoutes));
    llvm::StringRef bin = llvm::sys::path::parent_path(exe);
    llvm::SmallString<256> share(bin), local(bin);
    llvm::sys::path::append(share, "..", "share", "kraftwerk", "web");
    llvm::sys::path::append(local, "web");
    for (std::string g : {std::string(share), std::string(local),
                          std::string(KRAFTWERK_WEB_DIST)})
      if (llvm::sys::fs::exists(g + "/index.html")) {
        web = g;
        break;
      }
  }
  if (!web.empty() && llvm::sys::fs::is_directory(web)) {
    // Revalidate on every load: after a rebuild of the frontend, a plain
    // reload gets the new index.html (and through it the new hashed
    // assets) instead of a heuristically cached old one.
    svr.set_mount_point("/", web, {{"Cache-Control", "no-cache"}});
  } else {
    svr.Get("/", [](const httplib::Request &, httplib::Response &res) {
      res.set_content(
          "<h1>Kraftwerk Studio</h1><p>The frontend is not built. Run "
          "<code>npm install &amp;&amp; npm run build</code> in "
          "<code>web/</code>, or pass <code>--web=DIR</code>.</p>",
          "text/html");
    });
  }

  if (host != "127.0.0.1" && host != "localhost" && host != "::1")
    llvm::errs() << "warning: listening on " << host
                 << "; the API can read any file this user can read\n";
  llvm::outs() << "Kraftwerk " << kraftwerk::kVersion << "  " << kraftwerk::kCopyright << "\n";
  llvm::outs() << "Kraftwerk Studio on http://" << host << ":" << port
               << (web.empty() ? " (frontend not built)" : "") << "\n";
  llvm::outs().flush();
  if (!svr.listen(host.c_str(), int(port))) {
    llvm::errs() << "cannot listen on " << host << ":" << port
                 << " (is another kraftwerk-server running?)\n";
    return 1;
  }
  return 0;
}
