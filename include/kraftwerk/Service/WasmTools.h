//===- WasmTools.h - Agent tools for WebAssembly sessions --------*- C++ -*-===//

#ifndef KRAFTWERK_SERVICE_WASMTOOLS_H
#define KRAFTWERK_SERVICE_WASMTOOLS_H

#include "kraftwerk/Service/Tools.h"
#include "kraftwerk/Service/WasmSession.h"

#include "llvm/Support/JSON.h"

#include <functional>
#include <string>

namespace kraftwerk::service {

struct WasmToolContext {
  WasmSession &session;
  ResultStore &store;
  std::function<void(const std::string &type, llvm::json::Value data)> emit;
};

llvm::json::Array wasmToolSchemas();
std::string runWasmTool(WasmToolContext &ctx, llvm::StringRef name,
                        llvm::StringRef argumentsJson);
std::string wasmAgentSystemPrompt(WasmSession &session);

} // namespace kraftwerk::service

#endif
