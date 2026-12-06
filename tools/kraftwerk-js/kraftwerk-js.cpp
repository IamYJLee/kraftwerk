//===- kraftwerk-js.cpp - JavaScript front end driver ---------------------===//
//
// kraftwerk-js FILE [--module|--script] [--deobfuscate] [--rename=LINE:COL=NAME ...]
//              --emit=js|canonical|estree|estree-pos|scopes|roundtrip|jsir
//
//   js         the program formatted (with the renames)
//   canonical  the tree in the form the Babel oracle writes (tests)
//   scopes     every binding: kind, name, scope, declarations, references
//   roundtrip  checks that printing and parsing again gives the same tree
//   jsir       the operator trees in the js dialect, before folding
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/JS/AST.h"
#include "kraftwerk/JS/Bundles.h"
#include "kraftwerk/JS/Deobfuscate.h"
#include "kraftwerk/JS/Parser.h"
#include "kraftwerk/JS/Printer.h"
#include "kraftwerk/JS/SSA.h"
#include "kraftwerk/JS/Scope.h"
#include "kraftwerk/Support/Copyright.h"

#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include <optional>
#include <set>

using namespace llvm;
using namespace kraftwerk::js;

static cl::opt<std::string> inputFile(cl::Positional, cl::desc("<file.js>"), cl::Required);
static cl::opt<bool> moduleOpt("module", cl::desc("parse as an ES module"));
static cl::opt<bool> scriptOpt("script", cl::desc("parse as a script"));
static cl::opt<std::string> emitOpt("emit", cl::desc("js | canonical | estree | estree-pos | scopes | roundtrip"),
                                    cl::init("js"));
static cl::opt<bool> deobfuscateOpt("deobfuscate", cl::desc("deobfuscate (strings, proxies, unflattening, protections, unpacking, MBA, VM)"));
static cl::opt<bool> removeConsoleDisableOpt("remove-console-disable", cl::desc("with --deobfuscate: also remove disableConsoleOutput wrappers"));
static cl::opt<bool> statsOpt("deobfuscate-stats", cl::desc("with --deobfuscate: what changed, on stderr"));
static cl::list<std::string> renameOpt("rename", cl::desc("LINE:COL=NAME: rename the binding at that position"));
static cl::opt<std::string> extractWasmDir("extract-wasm", cl::desc("extract any embedded .wasm modules into this directory"));

/// The byte offset of 1-based line:column (columns in bytes).
static std::optional<uint32_t> offsetOf(StringRef src, unsigned line, unsigned col) {
  uint32_t off = 0;
  for (unsigned l = 1; l < line; ++l) {
    size_t nl = src.find('\n', off);
    if (nl == StringRef::npos)
      return std::nullopt;
    off = uint32_t(nl + 1);
  }
  return off + col - 1;
}

int main(int argc, char **argv) {
  InitLLVM init(argc, argv);
  kraftwerk::installCopyrightVersion();
  cl::ParseCommandLineOptions(argc, argv, kraftwerk::withCopyright("Kraftwerk JavaScript front end\n").c_str());
  auto buf = MemoryBuffer::getFileOrSTDIN(inputFile, /*IsText=*/false);
  if (!buf) {
    errs() << inputFile << ": " << buf.getError().message() << "\n";
    return 1;
  }
  StringRef rawSrc = (*buf)->getBuffer();
  std::string extractedHtml;
  bool isHtml = StringRef(inputFile).ends_with_insensitive(".html") || StringRef(inputFile).ends_with_insensitive(".htm");
  if (isHtml)
    extractedHtml = extractHTMLScripts(rawSrc);
  StringRef src = isHtml ? StringRef(extractedHtml) : rawSrc;
  ParseOptions po;
  po.module = moduleOpt || (!scriptOpt && looksLikeModule(src));
  int rc = 0;
  runWithLargeStack([&] {
    auto ast = parse(src, po);
    if (!ast) {
      errs() << inputFile << ":" << toString(ast.takeError()) << "\n";
      rc = 1;
      return;
    }
    AST &a = **ast;
    auto scopes = analyzeScopes(a);
    std::string ir, vmIR;
    if (deobfuscateOpt || emitOpt == "jsir" || emitOpt == "vmir") {
      DeobfuscateOptions dopts;
      dopts.removeConsoleDisable = removeConsoleDisableOpt;
      DeobfuscateStats st =
          deobfuscate(a, dopts, emitOpt == "jsir" ? &ir : nullptr, emitOpt == "vmir" ? &vmIR : nullptr);
      if (statsOpt) {
        if (st.decoders)
          errs() << st.decoders << " string-array functions, " << st.decoded << " calls decoded"
                 << (st.machineryRemoved ? ", machinery removed" : "") << "\n";
        if (!st.decodeNote.empty())
          errs() << "strings not decoded: " << st.decodeNote << "\n";
        if (st.proxyUses || st.unflattened || st.proxyObjects)
          errs() << st.proxyUses << " proxy uses inlined, " << st.proxyObjects << " proxy objects removed, "
                 << st.unflattened << " dispatch loops undone\n";
        if (st.protections || st.unpacked || st.mbaSimplified || st.opaqueProved || st.vmDevirtualized)
          errs() << st.protections << " protections disarmed, " << st.unpacked << " unpacked, "
                 << st.mbaSimplified << " MBA simplified, " << st.opaqueProved << " opaque predicates proved"
                 << (st.vmDevirtualized ? (", " + std::to_string(st.vmDevirtualized) + " VMs devirtualised (" +
                                           std::to_string(st.vmInsns) + " insns)")
                                        : "")
                 << "\n";
        errs() << st.expressions << " expressions, " << st.folded << " folded, " << st.literals
               << " literals printed plainly, " << st.deadBranches << " dead branches removed\n";
      }
      scopes = analyzeScopes(a); // the tree changed
      if (emitOpt == "jsir") {
        outs() << ir;
        return;
      }
      if (emitOpt == "vmir") {
        outs() << vmIR;
        return;
      }
    }
    for (const std::string &r : renameOpt) {
      StringRef pos, name;
      std::tie(pos, name) = StringRef(r).split('=');
      unsigned line = 0, col = 0;
      StringRef ls, cs;
      std::tie(ls, cs) = pos.split(':');
      std::optional<uint32_t> off;
      if (!ls.getAsInteger(10, line) && !cs.getAsInteger(10, col))
        off = offsetOf(a.source, line, col);
      const Binding *b = off ? scopes->bindingAt(*off) : nullptr;
      if (!b) {
        errs() << "--rename=" << r << ": no variable at " << pos << "\n";
        rc = 1;
        return;
      }
      if (Error e = scopes->rename(b, name.str())) {
        errs() << "--rename=" << r << ": " << toString(std::move(e)) << "\n";
        rc = 1;
        return;
      }
    }
    if (!extractWasmDir.empty()) {
      auto embedded = extractEmbeddedWasm(a);
      if (auto ec = sys::fs::create_directories(extractWasmDir)) {
        errs() << "cannot create " << extractWasmDir << ": " << ec.message() << "\n";
        rc = 1;
        return;
      }
      for (size_t i = 0; i < embedded.size(); ++i) {
        std::string p = extractWasmDir + "/embedded_" + std::to_string(i) + ".wasm";
        std::error_code ec;
        raw_fd_ostream os(p, ec, sys::fs::OF_None);
        if (ec) {
          errs() << "cannot write " << p << ": " << ec.message() << "\n";
          rc = 1;
          return;
        }
        os.write(reinterpret_cast<const char *>(embedded[i].bytes.data()),
                 embedded[i].bytes.size());
        outs() << p << "\t" << embedded[i].encoding << "\t" << embedded[i].bytes.size() << " bytes\n";
      }
      return;
    }
    if (emitOpt == "js") {
      PrintOptions popts;
      popts.names = scopes.get();
      outs() << printJS(a.root, popts).text;
    } else if (emitOpt == "scopes") {
      for (const Binding &b : scopes->allBindings()) {
        if (b.kind == Binding::Arguments && b.refs.empty())
          continue;
        auto [line, col] = b.decls.empty() ? std::make_pair(0u, 0u) : a.lineColumn(b.decls[0]->start);
        outs() << bindingKindName(b.kind) << " " << scopes->nameOf(&b);
        if (scopes->nameOf(&b) != b.name)
          outs() << " (was " << b.name << ")";
        if (line)
          outs() << " at " << line << ":" << col;
        outs() << ", " << b.refs.size() << " references";
        if (b.global)
          outs() << ", global";
        if (b.exported)
          outs() << ", exported";
        if (b.dynamic)
          outs() << ", reachable by name (eval/with)";
        outs() << "\n";
      }
      std::set<std::string> globals;
      for (const Node *g : scopes->globals())
        globals.insert(g->str);
      if (!globals.empty()) {
        outs() << "globals:";
        for (const std::string &g : globals)
          outs() << " " << g;
        outs() << "\n";
      }
    } else if (emitOpt == "roundtrip") {
      std::string before, after;
      raw_string_ostream bos(before), aos(after);
      writeCanonical(bos, a.root);
      std::string printed = printJS(a.root).text;
      auto again = parse(printed, po);
      if (!again) {
        errs() << "printed code does not parse: " << toString(again.takeError()) << "\n";
        rc = 2;
        return;
      }
      writeCanonical(aos, (*again)->root);
      if (before != after) {
        // the first differing line, with a little context
        size_t i = 0;
        while (i < before.size() && i < after.size() && before[i] == after[i])
          ++i;
        size_t ls = before.rfind('\n', i);
        errs() << "the tree changed after printing, at:\n  before: "
               << StringRef(before).substr(ls == std::string::npos ? 0 : ls + 1, 120) << "\n  after:  "
               << StringRef(after).substr(ls == std::string::npos ? 0 : ls + 1, 120) << "\n";
        rc = 3;
        return;
      }
      outs() << "same tree\n";
    } else if (emitOpt == "canonical") {
      writeCanonical(outs(), (*ast)->root);
    } else if (emitOpt == "jsir-ssa") {
      outs() << emitFunctionJSIR(a, *scopes, /*optimize=*/deobfuscateOpt);
    } else if (emitOpt == "libraries") {
      auto libs = identifyLibraries(a, *scopes);
      if (libs.empty()) {
        outs() << "; no recognized bundles, helpers, or libraries\n";
      } else {
        for (const auto &m : libs) {
          auto [line, col] = a.lineColumn(m.offset);
          outs() << m.kind << "\t" << m.name << "\tline " << line << "\t" << m.detail << "\n";
        }
      }
    } else if (emitOpt == "estree" || emitOpt == "estree-pos") {
      writeESTree(outs(), (*ast)->root, emitOpt == "estree-pos");
      outs() << "\n";
    } else {
      errs() << "unknown --emit=" << emitOpt << "\n";
      rc = 1;
    }
  });
  return rc;
}
