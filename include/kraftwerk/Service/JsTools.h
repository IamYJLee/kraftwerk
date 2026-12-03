//===- JsTools.h - Agent tools for JavaScript sessions -----------*- C++ -*-===//
//
// The Studio agent's tools when a JavaScript file is open: the formatted
// code (by lines or by function), the function list, the variables of a
// function, and renaming variables (saved in the project database).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_JSTOOLS_H
#define KRAFTWERK_SERVICE_JSTOOLS_H

#include "kraftwerk/Service/JsSession.h"
#include "kraftwerk/Service/Tools.h"

#include "llvm/Support/JSON.h"

#include <functional>
#include <string>

namespace kraftwerk::service {

struct JsToolContext {
  JsSession &session;
  ResultStore &store;
  /// UI events: "annotate" {js: true}, "goto_line" {line}.
  std::function<void(const std::string &type, llvm::json::Value data)> emit;
};

llvm::json::Array jsToolSchemas();
/// Runs a tool; errors come back as text starting with "error:".
std::string runJsTool(JsToolContext &ctx, llvm::StringRef name, llvm::StringRef argumentsJson);
std::string jsAgentSystemPrompt(JsSession &session);

} // namespace kraftwerk::service

#endif
