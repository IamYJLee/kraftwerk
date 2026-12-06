//===- WasmTools.cpp - Agent tools for WebAssembly sessions ---------------===//

#include "kraftwerk/Service/WasmTools.h"

#include "llvm/Support/FormatVariadic.h"

using namespace kraftwerk::service;
using namespace kraftwerk::wasm;
namespace json = llvm::json;
using llvm::formatv;

namespace {

json::Object prop(const char *type, const char *desc) {
  return json::Object{{"type", type}, {"description", desc}};
}

json::Object schema(std::initializer_list<std::pair<const char *, json::Object>> props,
                    std::initializer_list<const char *> req) {
  json::Object p;
  for (auto &[k, v] : props) p[k] = json::Object(v);
  json::Array r;
  for (const char *k : req) r.push_back(k);
  return json::Object{{"type", "object"}, {"properties", std::move(p)}, {"required", std::move(r)}};
}

std::optional<uint32_t> resolveFunc(WasmSession &s, const json::Object &a) {
  if (auto n = a.getInteger("index")) {
    if (*n >= 0 && static_cast<uint32_t>(*n) < s.module().totalFuncCount())
      return static_cast<uint32_t>(*n);
  }
  if (auto nm = a.getString("function")) {
    if (auto idx = s.module().findFunc(*nm))
      return idx;
    for (const auto &[k, v] : s.funcNames())
      if (v == *nm) return k;
  }
  return std::nullopt;
}

} // namespace

json::Array kraftwerk::service::wasmToolSchemas() {
  auto mk = [](const char *name, const char *desc, json::Object params) {
    return json::Object{
        {"type", "function"},
        {"function", json::Object{{"name", name}, {"description", desc}, {"parameters", std::move(params)}}}};
  };
  json::Array arr;
  arr.push_back(mk("list_functions", "List functions in the WebAssembly module (optional substring filter).",
                   schema({{"filter", prop("string", "case-insensitive substring filter")}}, {})));
  arr.push_back(mk("view_wat", "Disassemble a function as WebAssembly Text (WAT) with file offsets.",
                   schema({{"function", prop("string", "function name or index")}}, {"function"})));
  arr.push_back(mk("lift", "Lift a Wasm function to Pseudo C, wasm IR, or LLVM IR (with optional deobfuscation/MBA).",
                   schema({{"function", prop("string", "function name or index")},
                           {"view", prop("string", "c (default) | ir | llvm | llvm_opt")},
                           {"deobfuscate", prop("boolean", "run deobfuscation passes (default true)")},
                           {"mba", prop("boolean", "run SiMBA++ & Z3 opaque predicates (default true)")},
                           {"run_start", prop("boolean", "run start/__wasm_call_ctors first (default false)")},
                           {"devirtualize", prop("boolean", "devirtualize bytecode interpreters over constant data (default false)")}},
                          {"function"})));
  arr.push_back(mk("xrefs", "Find callers and funcref references to a function.",
                   schema({{"function", prop("string", "function name or index")}}, {"function"})));
  arr.push_back(mk("strings", "Extract printable strings from linear memory (optionally after running start/init).",
                   schema({{"filter", prop("string", "substring filter")},
                           {"run_start", prop("boolean", "run start/__wasm_call_ctors first")}}, {})));
  arr.push_back(mk("emulate", "Run a Wasm function in the sandboxed interpreter (no host execution).",
                   schema({{"function", prop("string", "function name or index")},
                           {"args", prop("string", "comma-separated numeric arguments")},
                           {"run_start", prop("boolean", "run start/__wasm_call_ctors first")}},
                          {"function"})));
  arr.push_back(mk("libraries", "Identify toolchains, runtimes (WASI, Emscripten, Rust, Go), and crypto constants.",
                   schema({}, {})));
  arr.push_back(mk("rename", "Rename a function (saved in the project database).",
                   schema({{"function", prop("string", "current function name or index")},
                           {"new_name", prop("string", "new name")}},
                          {"function", "new_name"})));
  arr.push_back(mk("comment", "Attach a comment at a byte offset in the WAT view.",
                   schema({{"offset", prop("integer", "file byte offset")},
                           {"comment", prop("string", "comment text")}},
                          {"offset", "comment"})));
  return arr;
}

std::string kraftwerk::service::runWasmTool(WasmToolContext &ctx,
                                            llvm::StringRef name,
                                            llvm::StringRef argumentsJson) {
  auto parsed = json::parse(argumentsJson.empty() ? "{}" : argumentsJson);
  if (!parsed)
    return "error: invalid JSON arguments";
  const json::Object *a = parsed->getAsObject();
  if (!a)
    return "error: arguments must be a JSON object";

  if (name == "list_functions") {
    std::string flt = a->getString("filter").value_or("").lower();
    std::string out;
    unsigned shown = 0;
    for (const auto &f : ctx.session.functions()) {
      if (!flt.empty() && llvm::StringRef(f.name).lower().find(flt) == std::string::npos)
        continue;
      out += formatv("{0,4}  {1,-6}  {2,-28}  {3}  [{4}B]\n",
                     f.index, f.imported ? "import" : (f.exported ? "export" : "def"),
                     f.name, f.signature, f.byteSize).str();
      if (++shown >= 200) break;
    }
    return out.empty() ? "(no matching functions)\n" : out;
  }

  if (name == "view_wat") {
    auto idx = resolveFunc(ctx.session, *a);
    if (!idx) return "error: function not found";
    return ctx.session.wat(*idx, true).text;
  }

  if (name == "lift") {
    auto idx = resolveFunc(ctx.session, *a);
    if (!idx) return "error: function not found";
    bool deobf = a->getBoolean("deobfuscate").value_or(true);
    bool mba = a->getBoolean("mba").value_or(true);
    bool runStart = a->getBoolean("run_start").value_or(false);
    bool devirt = a->getBoolean("devirtualize").value_or(false);
    std::string view = a->getString("view").value_or("c").str();
    auto res = ctx.session.lift(*idx, deobf, mba, runStart, devirt);
    if (!res.ok) return "error: " + res.error;
    std::string hdr = res.stats.empty() ? "" : ("; " + res.stats + "\n");
    if (view == "ir") return hdr + res.ir;
    if (view == "llvm") return hdr + res.llvm;
    if (view == "llvm_opt") return hdr + res.llvmOpt;
    return hdr + res.pseudoC;
  }

  if (name == "xrefs") {
    auto idx = resolveFunc(ctx.session, *a);
    if (!idx) return "error: function not found";
    auto xr = ctx.session.xrefsTo(*idx);
    if (xr.empty()) return "(no xrefs)\n";
    std::string out;
    for (const auto &x : xr)
      out += formatv("[{0}]  func {1} ({2}) @ 0x{3:x-}\n", x.kind, x.funcIdx, x.funcName, x.offset).str();
    return out;
  }

  if (name == "strings") {
    std::string flt = a->getString("filter").value_or("").lower();
    bool runStart = a->getBoolean("run_start").value_or(false);
    std::string out;
    unsigned shown = 0;
    for (const auto &s : ctx.session.strings(runStart)) {
      if (!flt.empty() && llvm::StringRef(s.value).lower().find(flt) == std::string::npos)
        continue;
      out += formatv("0x{0:x-6}  \"{1}\"\n", s.addr, s.value).str();
      if (++shown >= 200) break;
    }
    return out.empty() ? "(no matching strings)\n" : out;
  }

  if (name == "emulate") {
    auto idx = resolveFunc(ctx.session, *a);
    if (!idx) return "error: function not found";
    bool runStart = a->getBoolean("run_start").value_or(false);
    const FuncType *ft = ctx.session.module().funcType(*idx);
    std::vector<WasmVal> args;
    auto pushArg = [&](size_t i, llvm::StringRef tok) {
      tok = tok.trim();
      ValType vt = (ft && i < ft->params.size()) ? ft->params[i] : ValType::I32;
      if (vt == ValType::I64) {
        int64_t v = 0; tok.getAsInteger(0, v); args.push_back(WasmVal::i64(v));
      } else if (vt == ValType::F64) {
        args.push_back(WasmVal::f64(std::stod(tok.str())));
      } else if (vt == ValType::F32) {
        args.push_back(WasmVal::f32(std::stof(tok.str())));
      } else {
        int64_t v = 0; tok.getAsInteger(0, v); args.push_back(WasmVal::i32(static_cast<int32_t>(v)));
      }
    };
    if (const json::Array *arr = a->getArray("args")) {
      for (size_t i = 0; i < arr->size(); ++i) {
        const json::Value &v = (*arr)[i];
        ValType vt = (ft && i < ft->params.size()) ? ft->params[i] : ValType::I32;
        if (auto n = v.getAsInteger()) {
          if (vt == ValType::I64) args.push_back(WasmVal::i64(*n));
          else if (vt == ValType::F64) args.push_back(WasmVal::f64(static_cast<double>(*n)));
          else if (vt == ValType::F32) args.push_back(WasmVal::f32(static_cast<float>(*n)));
          else args.push_back(WasmVal::i32(static_cast<int32_t>(*n)));
        } else if (auto d = v.getAsNumber()) {
          if (vt == ValType::F32) args.push_back(WasmVal::f32(static_cast<float>(*d)));
          else args.push_back(WasmVal::f64(*d));
        } else if (auto s = v.getAsString()) {
          pushArg(i, *s);
        }
      }
    } else if (llvm::StringRef argStr = a->getString("args").value_or(""); !argStr.empty()) {
      llvm::SmallVector<llvm::StringRef> parts;
      argStr.split(parts, ',');
      for (size_t i = 0; i < parts.size(); ++i)
        pushArg(i, parts[i]);
    }
    auto res = ctx.session.emulate(*idx, args, runStart);
    if (!res.ok) return "error: " + res.error;
    std::string out = ctx.session.displayName(*idx) + " -> ";
    if (res.results.empty()) out += "void";
    for (size_t i = 0; i < res.results.size(); ++i) {
      if (i) out += ", ";
      out += res.results[i].format();
    }
    return out + formatv(" ({0} steps)\n", res.steps).str();
  }

  if (name == "libraries") {
    auto libs = ctx.session.libraries();
    if (libs.empty()) return "; no recognized toolchains, runtimes, or crypto constants\n";
    std::string out;
    for (const auto &m : libs)
      out += m.kind + "\t" + m.name + "\t" + m.detail + "\n";
    return out;
  }

  if (name == "rename") {
    auto idx = resolveFunc(ctx.session, *a);
    if (!idx) return "error: function not found";
    std::string nn = a->getString("new_name").value_or(a->getString("name").value_or("")).str();
    ctx.session.renameFunc(*idx, nn);
    if (ctx.emit) ctx.emit("annotate", json::Object{{"wasm", true}});
    return formatv("renamed func {0} to {1}\n", *idx, nn).str();
  }

  if (name == "comment") {
    auto off = a->getInteger("offset");
    if (!off || *off < 0) return "error: missing offset";
    std::string cmt = a->getString("comment").value_or("").str();
    ctx.session.setComment(static_cast<uint32_t>(*off), cmt);
    if (ctx.emit) ctx.emit("annotate", json::Object{{"wasm", true}});
    return formatv("commented 0x{0:x-}: {1}\n", *off, cmt).str();
  }

  return "error: unknown tool " + name.str();
}

std::string kraftwerk::service::wasmAgentSystemPrompt(WasmSession &session) {
  return formatv(
             "You are a reverse-engineering assistant inside Kraftwerk Studio analyzing a WebAssembly module ({0}, {1} functions, {2} imports, {3} exports). "
             "Use list_functions, view_wat, lift, xrefs, strings, emulate, libraries, rename, and comment to inspect the module before answering.",
             session.name(), session.module().totalFuncCount(),
             session.module().importedFuncCount, session.module().exports.size())
      .str();
}
