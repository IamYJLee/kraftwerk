//===- Analysis.h - Summaries of many functions in parallel ----*- C++ -*-===//
//
// Lifts functions bottom-up over the direct call graph (calls and tail
// calls) and stores a CallSummary for each in the session, so callers see
// how many arguments their callees take. Strongly connected components are
// scheduled as soon as everything they call is done, on a pool of threads;
// calls inside a component (recursion) are treated as unknown, which is
// conservative.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_ANALYSIS_H
#define KRAFTWERK_SERVICE_ANALYSIS_H

#include "kraftwerk/Service/Session.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace kraftwerk::service {

struct AnalysisOptions {
  x86::Convention convention = x86::Convention::Win64;
  /// Start here and follow calls up to `depth` levels; empty: every known
  /// function (and what they call).
  std::vector<uint64_t> roots;
  unsigned depth = std::numeric_limits<unsigned>::max();
  /// Do not summarize the roots themselves (lifting them is the caller's
  /// job).
  bool skipRoots = false;
  /// Keep summaries already in the session.
  bool reuse = true;
  bool resolve = true;
  /// Optional override for memory snapshot mode during summary lifting.
  std::optional<bool> snapshot;
  /// Worker threads; 0: hardware concurrency.
  unsigned threads = 0;
};

struct AnalysisProgress {
  std::atomic<unsigned> total{0}, done{0}, incomplete{0}, failed{0};
  std::atomic<bool> cancel{false}, running{false};
  std::chrono::steady_clock::time_point started;
  double seconds = 0;
  std::mutex mu;
  std::string phase; // "call graph", "lifting", "done", "cancelled"
};

/// Every known function (and what they call), callees before callers
/// (members of a recursive component in any order).
std::vector<uint64_t> bottomUpOrder(Session &session, unsigned threads = 0);

/// Runs the analysis (blocking; call from a worker thread for the UI).
void runAnalysis(Session &session, const AnalysisOptions &options,
                 AnalysisProgress &progress);

} // namespace kraftwerk::service

#endif
