//===- WasmSession.cpp - An open WebAssembly module in Studio -------------===//

#include "kraftwerk/Service/WasmSession.h"
#include "kraftwerk/Conversion/WasmToLLVM.h"
#include "kraftwerk/Service/PseudoC.h"
#include "kraftwerk/Target/Wasm/Deobfuscate.h"
#include "kraftwerk/Target/Wasm/LiftWasm.h"
#include "kraftwerk/Target/Wasm/VMDevirt.h"
#include "kraftwerk/Wasm/Decoder.h"

#include "mlir/IR/MLIRContext.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

#include <sqlite3.h>

using namespace kraftwerk::service;
using namespace kraftwerk::wasm;

bool WasmSession::looksLikeWasm(llvm::StringRef path) {
  return llvm::sys::path::extension(path).equals_insensitive(".wasm");
}

llvm::Expected<std::unique_ptr<WasmSession>>
WasmSession::open(const std::string &path) {
  auto buf = llvm::MemoryBuffer::getFile(path);
  if (!buf)
    return llvm::createStringError(buf.getError(), "cannot read " + path);
  llvm::ArrayRef<uint8_t> bytes(
      reinterpret_cast<const uint8_t *>((*buf)->getBufferStart()),
      (*buf)->getBufferSize());
  auto modOrErr = decodeModule(bytes);
  if (!modOrErr)
    return modOrErr.takeError();

  auto s = std::unique_ptr<WasmSession>(new WasmSession());
  s->filePath = path;
  s->mod = std::move(*modOrErr);
  s->openDatabase();
  return s;
}

WasmSession::~WasmSession() {
  if (db)
    sqlite3_close(db);
}

std::string WasmSession::name() const {
  return llvm::sys::path::filename(filePath).str();
}

void WasmSession::openDatabase() {
  std::string dbPath = filePath + ".kraftwerk.db";
  if (sqlite3_open(dbPath.c_str(), &db) != SQLITE_OK) {
    if (db) sqlite3_close(db);
    db = nullptr;
    return;
  }
  const char *schema =
      "CREATE TABLE IF NOT EXISTS wasm_names(idx INTEGER PRIMARY KEY, name TEXT NOT NULL);"
      "CREATE TABLE IF NOT EXISTS wasm_comments(off INTEGER PRIMARY KEY, comment TEXT NOT NULL);"
      "CREATE TABLE IF NOT EXISTS extra(k TEXT PRIMARY KEY, v TEXT NOT NULL);";
  sqlite3_exec(db, schema, nullptr, nullptr, nullptr);

  sqlite3_stmt *st = nullptr;
  if (sqlite3_prepare_v2(db, "SELECT idx, name FROM wasm_names", -1, &st, nullptr) == SQLITE_OK) {
    while (sqlite3_step(st) == SQLITE_ROW) {
      uint32_t idx = static_cast<uint32_t>(sqlite3_column_int64(st, 0));
      const char *nm = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
      if (nm && *nm) userFuncNames[idx] = nm;
    }
    sqlite3_finalize(st);
  }
  if (sqlite3_prepare_v2(db, "SELECT off, comment FROM wasm_comments", -1, &st, nullptr) == SQLITE_OK) {
    while (sqlite3_step(st) == SQLITE_ROW) {
      uint32_t off = static_cast<uint32_t>(sqlite3_column_int64(st, 0));
      const char *cm = reinterpret_cast<const char *>(sqlite3_column_text(st, 1));
      if (cm && *cm) userComments[off] = cm;
    }
    sqlite3_finalize(st);
  }
}

std::string WasmSession::displayName(uint32_t funcIdx) const {
  std::lock_guard<std::mutex> g(mu);
  auto it = userFuncNames.find(funcIdx);
  if (it != userFuncNames.end() && !it->second.empty())
    return it->second;
  return mod->funcDisplayName(funcIdx);
}

std::map<uint32_t, std::string> WasmSession::funcNames() const {
  std::lock_guard<std::mutex> g(mu);
  return userFuncNames;
}

std::map<uint32_t, std::string> WasmSession::comments() const {
  std::lock_guard<std::mutex> g(mu);
  return userComments;
}

void WasmSession::renameFunc(uint32_t funcIdx, const std::string &newName) {
  std::lock_guard<std::mutex> g(mu);
  if (newName.empty())
    userFuncNames.erase(funcIdx);
  else
    userFuncNames[funcIdx] = newName;
  if (!db) return;
  sqlite3_stmt *st = nullptr;
  if (newName.empty()) {
    if (sqlite3_prepare_v2(db, "DELETE FROM wasm_names WHERE idx=?", -1, &st, nullptr) == SQLITE_OK) {
      sqlite3_bind_int64(st, 1, funcIdx);
      sqlite3_step(st);
      sqlite3_finalize(st);
    }
  } else {
    if (sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO wasm_names(idx, name) VALUES(?, ?)", -1, &st, nullptr) == SQLITE_OK) {
      sqlite3_bind_int64(st, 1, funcIdx);
      sqlite3_bind_text(st, 2, newName.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_step(st);
      sqlite3_finalize(st);
    }
  }
}

void WasmSession::setComment(uint32_t offset, const std::string &comment) {
  std::lock_guard<std::mutex> g(mu);
  if (comment.empty())
    userComments.erase(offset);
  else
    userComments[offset] = comment;
  if (!db) return;
  sqlite3_stmt *st = nullptr;
  if (comment.empty()) {
    if (sqlite3_prepare_v2(db, "DELETE FROM wasm_comments WHERE off=?", -1, &st, nullptr) == SQLITE_OK) {
      sqlite3_bind_int64(st, 1, offset);
      sqlite3_step(st);
      sqlite3_finalize(st);
    }
  } else {
    if (sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO wasm_comments(off, comment) VALUES(?, ?)", -1, &st, nullptr) == SQLITE_OK) {
      sqlite3_bind_int64(st, 1, offset);
      sqlite3_bind_text(st, 2, comment.c_str(), -1, SQLITE_TRANSIENT);
      sqlite3_step(st);
      sqlite3_finalize(st);
    }
  }
}

std::string WasmSession::extra(const std::string &key) const {
  std::lock_guard<std::mutex> g(mu);
  if (!db) return "";
  std::string val;
  sqlite3_stmt *st = nullptr;
  if (sqlite3_prepare_v2(db, "SELECT v FROM extra WHERE k=?", -1, &st, nullptr) == SQLITE_OK) {
    sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
    if (sqlite3_step(st) == SQLITE_ROW) {
      const char *t = reinterpret_cast<const char *>(sqlite3_column_text(st, 0));
      if (t) val = t;
    }
    sqlite3_finalize(st);
  }
  return val;
}

void WasmSession::setExtra(const std::string &key, const std::string &json) {
  std::lock_guard<std::mutex> g(mu);
  if (!db) return;
  sqlite3_stmt *st = nullptr;
  if (sqlite3_prepare_v2(db, "INSERT OR REPLACE INTO extra(k, v) VALUES(?, ?)", -1, &st, nullptr) == SQLITE_OK) {
    sqlite3_bind_text(st, 1, key.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_bind_text(st, 2, json.c_str(), -1, SQLITE_TRANSIENT);
    sqlite3_step(st);
    sqlite3_finalize(st);
  }
}

std::vector<WasmSession::FunctionRow> WasmSession::functions() const {
  std::vector<FunctionRow> out;
  out.reserve(mod->totalFuncCount());
  auto names = funcNames();
  for (uint32_t i = 0; i < mod->totalFuncCount(); ++i) {
    FunctionRow row;
    row.index = i;
    auto it = names.find(i);
    row.name = (it != names.end() && !it->second.empty()) ? it->second : mod->funcDisplayName(i);
    if (const FuncType *ft = mod->funcType(i))
      row.signature = ft->format();
    row.imported = mod->isImportedFunc(i);
    row.exported = mod->exportFuncNames.count(i) > 0;
    if (const FuncBody *fb = mod->funcBody(i)) {
      row.byteSize = fb->byteSize;
      row.insns = static_cast<uint32_t>(fb->insns.size());
    }
    out.push_back(std::move(row));
  }
  return out;
}

WATOutput WasmSession::wat(uint32_t funcIdx, bool showOffsets) const {
  auto fnames = funcNames();
  auto cmts = comments();
  WATPrintOptions popts;
  popts.showOffsets = showOffsets;
  popts.funcNames = &fnames;
  popts.comments = &cmts;
  return printFunctionWAT(*mod, funcIdx, popts);
}

WasmLiftOutput WasmSession::lift(uint32_t funcIdx, bool deobfuscate,
                                 bool mba, bool runStart,
                                 bool devirtualize) const {
  WasmLiftOutput out;
  mlir::MLIRContext ctx;
  LiftOptions lopts;
  lopts.cleanup = true;
  auto mlirMod = liftFunction(ctx, *mod, funcIdx, lopts);
  if (!mlirMod) {
    out.error = llvm::toString(mlirMod.takeError());
    return out;
  }

  std::unique_ptr<Interpreter> startInterp;
  if (runStart && (deobfuscate || devirtualize)) {
    startInterp = std::make_unique<Interpreter>(*mod);
    if (!startInterp->runInit().ok)
      startInterp.reset();
  }

  std::string devirtNote;
  if (devirtualize) {
    VMDevirtOptions vopts;
    std::map<uint32_t, std::vector<uint8_t>> snap;
    if (startInterp) {
      for (uint32_t p = 0; p < 16; ++p)
        if (auto sl = startInterp->readSlice(static_cast<uint64_t>(p) * 65536, 65536))
          snap[p] = std::move(*sl);
      vopts.memorySnapshot = &snap;
    }
    auto vr = devirtualizeWasmFunction(*mod, funcIdx, **mlirMod, vopts);
    if (vr.devirtualized)
      devirtNote = vr.note;
  }

  if (deobfuscate) {
    DeobfuscateOptions dopts;
    dopts.mba = mba;
    dopts.opaquePredicates = mba;
    dopts.snapshot = runStart;
    if (startInterp) {
      dopts.readSnapshotBytes = [&startInterp](uint64_t addr, size_t len) {
        return startInterp->readSlice(addr, len);
      };
    }
    auto st = deobfuscateWasmIR(**mlirMod, *mod, dopts);
    out.stats = st.format();
  }
  if (!devirtNote.empty())
    out.stats = out.stats.empty() ? devirtNote : (devirtNote + " | " + out.stats);

  {
    llvm::raw_string_ostream os(out.ir);
    (*mlirMod)->print(os);
  }

  llvm::LLVMContext llvmCtx;
  WasmToLLVMOptions topts;
  topts.optimize = false;
  auto rawLLVM = translateWasmToLLVM(**mlirMod, *mod, llvmCtx, topts);
  if (!rawLLVM) {
    out.error = llvm::toString(rawLLVM.takeError());
    return out;
  }
  {
    llvm::raw_string_ostream os(out.llvm);
    (*rawLLVM)->print(os, nullptr);
  }

  optimizeLLVMModule(**rawLLVM);
  {
    llvm::raw_string_ostream os(out.llvmOpt);
    (*rawLLVM)->print(os, nullptr);
  }

  for (llvm::Function &f : **rawLLVM) {
    if (f.isDeclaration() || f.getName().starts_with("__wasm_"))
      continue;
    out.pseudoC += printPseudoC(f, 0).text;
    out.pseudoC += "\n";
  }
  out.ok = true;
  return out;
}

std::vector<DataString> WasmSession::strings(bool runStart) const {
  if (runStart) {
    Interpreter interp(*mod);
    auto ir = interp.runInit();
    if (ir.ok)
      return interp.extractMemoryStrings();
  }
  return mod->extractStrings();
}

std::vector<WasmXref> WasmSession::xrefsTo(uint32_t funcIdx) const {
  std::vector<WasmXref> out;
  for (const FuncBody &fn : mod->functions) {
    for (const Insn &ins : fn.insns) {
      if ((ins.opcode == op::Call || ins.opcode == op::ReturnCall) &&
          static_cast<uint32_t>(ins.imm) == funcIdx) {
        out.push_back({fn.funcIdx, displayName(fn.funcIdx), ins.offset, "call"});
      } else if (ins.opcode == op::RefFunc &&
                 static_cast<uint32_t>(ins.imm) == funcIdx) {
        out.push_back({fn.funcIdx, displayName(fn.funcIdx), ins.offset, "ref"});
      }
    }
  }
  return out;
}

std::vector<FingerprintMatch> WasmSession::libraries() const {
  return identifyWasmLibraries(*mod);
}

ExecResult WasmSession::emulate(uint32_t funcIdx, llvm::ArrayRef<WasmVal> args,
                                bool runStart) const {
  Interpreter interp(*mod);
  if (runStart)
    (void)interp.runInit();
  return interp.call(funcIdx, args);
}

std::optional<std::vector<uint8_t>>
WasmSession::readMemory(uint64_t addr, size_t len, bool runStart) const {
  if (runStart) {
    Interpreter interp(*mod);
    (void)interp.runInit();
    return interp.readSlice(addr, len);
  }
  Interpreter interp(*mod);
  return interp.readSlice(addr, len);
}
