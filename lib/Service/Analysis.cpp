//===- Analysis.cpp - Summaries of many functions in parallel -------------===//

#include "kraftwerk/Service/Analysis.h"
#include "kraftwerk/Target/Common/Convention.h"

#include "kraftwerk/Service/LiftPipeline.h"

#include "llvm/ADT/DenseMap.h"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <map>
#include <set>
#include <thread>

using namespace kraftwerk;
using namespace kraftwerk::service;

namespace {

struct Graph {
  std::vector<uint64_t> nodes;
  llvm::DenseMap<uint64_t, unsigned> index;
  std::vector<std::vector<unsigned>> succ; // callees

  unsigned add(uint64_t a) {
    auto [it, fresh] = index.try_emplace(a, unsigned(nodes.size()));
    if (fresh) {
      nodes.push_back(a);
      succ.emplace_back();
    }
    return it->second;
  }
};

unsigned threadCount(unsigned asked) {
  unsigned n = asked ? asked : std::thread::hardware_concurrency();
  return std::max(1u, std::min(n, 64u));
}

/// Runs `fn(i)` for i in [0, n) on `threads` threads.
template <typename Fn>
void parallelFor(unsigned n, unsigned threads, const std::atomic<bool> &cancel,
                 Fn fn) {
  std::atomic<unsigned> next{0};
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      for (unsigned i; (i = next++) < n && !cancel.load();)
        fn(i);
    });
  for (auto &th : pool)
    th.join();
}

/// Tarjan's algorithm, iterative. Components come out callees first.
std::vector<std::vector<unsigned>> components(const Graph &g) {
  unsigned n = g.nodes.size();
  std::vector<int> idx(n, -1), low(n, 0);
  std::vector<bool> onStack(n, false);
  std::vector<unsigned> stack;
  std::vector<std::vector<unsigned>> out;
  int counter = 0;
  struct Frame {
    unsigned v;
    unsigned next;
  };
  for (unsigned root = 0; root < n; ++root) {
    if (idx[root] >= 0)
      continue;
    std::vector<Frame> call{{root, 0}};
    idx[root] = low[root] = counter++;
    stack.push_back(root);
    onStack[root] = true;
    while (!call.empty()) {
      Frame &f = call.back();
      if (f.next < g.succ[f.v].size()) {
        unsigned w = g.succ[f.v][f.next++];
        if (idx[w] < 0) {
          idx[w] = low[w] = counter++;
          stack.push_back(w);
          onStack[w] = true;
          call.push_back({w, 0});
        } else if (onStack[w]) {
          low[f.v] = std::min(low[f.v], idx[w]);
        }
        continue;
      }
      unsigned v = f.v;
      call.pop_back();
      if (!call.empty())
        low[call.back().v] = std::min(low[call.back().v], low[v]);
      if (low[v] == idx[v]) {
        std::vector<unsigned> comp;
        unsigned w;
        do {
          w = stack.back();
          stack.pop_back();
          onStack[w] = false;
          comp.push_back(w);
        } while (w != v);
        out.push_back(std::move(comp));
      }
    }
  }
  return out;
}

} // namespace

std::vector<uint64_t> service::bottomUpOrder(Session &session,
                                              unsigned threads) {
  auto img = session.image();
  const Disassembler &dis = session.disassembler();
  Graph g;
  for (const FunctionInfo &f : session.functions())
    g.add(f.addr);
  // Close over call targets that are not known starts (no .pdata entry).
  std::atomic<bool> never{false};
  std::vector<std::vector<uint64_t>> callees;
  for (unsigned begin = 0; begin < g.nodes.size();) {
    unsigned end = g.nodes.size();
    callees.resize(end);
    parallelFor(end - begin, threadCount(threads), never, [&](unsigned k) {
      FunctionExtent ext = dis.walk(*img, g.nodes[begin + k], 20000);
      for (const std::set<uint64_t> *set : {&ext.calls, &ext.tailCalls})
        for (uint64_t c : *set)
          if (img->isExecutable(c))
            callees[begin + k].push_back(c);
    });
    for (unsigned k = begin; k < end; ++k)
      for (uint64_t c : callees[k])
        g.add(c);
    begin = end;
  }
  for (unsigned k = 0; k < callees.size(); ++k)
    for (uint64_t c : callees[k])
      g.succ[k].push_back(g.index[c]);
  std::vector<uint64_t> out;
  for (auto &comp : components(g))
    for (unsigned v : comp)
      out.push_back(g.nodes[v]);
  return out;
}

void service::runAnalysis(Session &session, const AnalysisOptions &opts,
                          AnalysisProgress &progress) {
  progress.running = true;
  progress.started = std::chrono::steady_clock::now();
  auto setPhase = [&](const char *p) {
    std::lock_guard<std::mutex> g(progress.mu);
    progress.phase = p;
  };
  setPhase("call graph");
  initializeLiftPipeline();
  auto img = session.image();
  const Disassembler &dis = session.disassembler();
  unsigned threads = threadCount(opts.threads);

  // 1. Call graph (direct calls and tail calls into executable code).
  Graph g;
  std::vector<unsigned> depthOf;
  std::set<uint64_t> rootSet(opts.roots.begin(), opts.roots.end());
  if (opts.roots.empty()) {
    for (const FunctionInfo &f : session.functions())
      g.add(f.addr);
    // Functions only reached through vtables (virtual calls are typed by
    // their slot's functions in step 3).
    for (const auto &slot : img->vtableSlots())
      for (uint64_t f : slot)
        if (img->isExecutable(f))
          g.add(f);
  } else {
    for (uint64_t r : opts.roots)
      g.add(r);
  }
  depthOf.assign(g.nodes.size(), 0);
  // Breadth-first by level; each level's walks run in parallel.
  std::vector<unsigned> level;
  for (unsigned i = 0; i < g.nodes.size(); ++i)
    level.push_back(i);
  while (!level.empty() && !progress.cancel) {
    std::vector<std::vector<uint64_t>> callees(level.size());
    parallelFor(level.size(), threads, progress.cancel, [&](unsigned k) {
      FunctionExtent ext = dis.walk(*img, g.nodes[level[k]], 20000);
      for (uint64_t c : ext.calls)
        if (img->isExecutable(c))
          callees[k].push_back(c);
      for (uint64_t c : ext.tailCalls)
        if (img->isExecutable(c))
          callees[k].push_back(c);
    });
    std::vector<unsigned> next;
    for (unsigned k = 0; k < level.size(); ++k) {
      unsigned v = level[k];
      bool expand = depthOf[v] < opts.depth;
      for (uint64_t c : callees[k]) {
        bool known = g.index.count(c);
        if (!known && !expand)
          continue;
        unsigned w = g.add(c);
        if (!known) {
          depthOf.push_back(depthOf[v] + 1);
          next.push_back(w);
        }
        g.succ[v].push_back(w);
      }
    }
    level = std::move(next);
  }
  for (auto &s : g.succ) {
    llvm::sort(s);
    s.erase(std::unique(s.begin(), s.end()), s.end());
  }

  // 2. Components, scheduled bottom-up.
  std::vector<std::vector<unsigned>> comps = components(g);
  std::vector<unsigned> compOf(g.nodes.size());
  for (unsigned c = 0; c < comps.size(); ++c)
    for (unsigned v : comps[c])
      compOf[v] = c;
  std::vector<unsigned> pending(comps.size(), 0);
  std::vector<std::vector<unsigned>> dependents(comps.size());
  for (unsigned c = 0; c < comps.size(); ++c) {
    std::set<unsigned> deps;
    for (unsigned v : comps[c])
      for (unsigned w : g.succ[v])
        if (compOf[w] != c)
          deps.insert(compOf[w]);
    pending[c] = deps.size();
    for (unsigned d : deps)
      dependents[d].push_back(c);
  }
  auto needed = [&](unsigned v) {
    uint64_t a = g.nodes[v];
    if (opts.skipRoots && rootSet.count(a))
      return false;
    return !(opts.reuse && session.summary(opts.convention, a));
  };
  unsigned total = 0;
  for (unsigned v = 0; v < g.nodes.size(); ++v)
    total += needed(v);
  progress.total = total;
  setPhase("lifting");

  std::mutex qmu;
  std::condition_variable qcv;
  std::deque<unsigned> ready;
  unsigned remaining = comps.size();
  for (unsigned c = 0; c < comps.size(); ++c)
    if (!pending[c])
      ready.push_back(c);

  SummaryLookup lookup = [&](uint64_t t) {
    return session.summary(opts.convention, t);
  };
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t)
    pool.emplace_back([&] {
      BinaryImage::ScopedSnapshot snap(opts.snapshot);
      // Bottom-up along direct calls only: vtable slot functions are not
      // ordered before their callers, so their unions wait for step 3.
      setVtableUnion(false);
      std::vector<std::pair<uint64_t, CallSummary>> batch;
      auto flush = [&] {
        if (!batch.empty())
          session.setSummaries(opts.convention, batch);
        batch.clear();
      };
      for (;;) {
        unsigned c;
        {
          std::unique_lock<std::mutex> l(qmu);
          qcv.wait(l, [&] {
            return !ready.empty() || remaining == 0 || progress.cancel;
          });
          if (remaining == 0 || progress.cancel)
            break;
          c = ready.front();
          ready.pop_front();
        }
        for (unsigned v : comps[c]) {
          if (progress.cancel)
            break;
          if (!needed(v))
            continue;
          CallSummary s = summarizeFunction(*img, g.nodes[v], opts.convention,
                                            lookup, opts.resolve,
                                            &progress.cancel);
          if (!s.complete)
            ++progress.incomplete;
          if (s.source.rfind("lift failed", 0) == 0)
            ++progress.failed;
          // Members of a recursive component must see each other's
          // results only once they exist: publish right away.
          batch.push_back({g.nodes[v], s});
          if (comps[c].size() > 1 || batch.size() >= 64)
            flush();
          ++progress.done;
        }
        flush();
        {
          std::lock_guard<std::mutex> l(qmu);
          --remaining;
          for (unsigned d : dependents[c])
            if (--pending[d] == 0)
              ready.push_back(d);
        }
        qcv.notify_all();
      }
      flush();
    });
  for (auto &th : pool)
    th.join();

  // 3. Virtual calls: functions that still take every argument register
  // (an unknown call passes them all on) are summarized again with virtual
  // calls typed by their vtable slot (the union of what the image's tables
  // have there), then the callers of what changed. Each round reads only
  // the previous round's results, so the outcome does not depend on
  // scheduling.
  if (!progress.cancel && img->vtableCount()) {
    setPhase("virtual calls");
    common::ConventionInfo ci = common::conventionInfo(opts.convention);
    auto allRegs = [&](const CallSummary &cs) {
      return cs.intArgs >= ci.intArgs.size() && cs.fpArgs >= ci.fpArgs.size();
    };
    std::vector<std::vector<unsigned>> preds(g.nodes.size());
    for (unsigned v = 0; v < g.nodes.size(); ++v)
      for (unsigned w : g.succ[v])
        preds[w].push_back(v);
    std::vector<unsigned> todo;
    for (unsigned v = 0; v < g.nodes.size(); ++v)
      if (auto cs = session.summary(opts.convention, g.nodes[v]);
          cs && allRegs(*cs))
        todo.push_back(v);
    auto same = [](const CallSummary &a, const CallSummary &b) {
      return a.intArgs == b.intArgs && a.fpArgs == b.fpArgs &&
             a.stackArgs == b.stackArgs && a.returnsRax == b.returnsRax &&
             a.returnsPair == b.returnsPair && a.returnsFP == b.returnsFP &&
             a.complete == b.complete;
    };
    for (unsigned round = 0; round < 4 && !todo.empty() && !progress.cancel;
         ++round) {
      std::vector<CallSummary> results(todo.size());
      parallelFor(todo.size(), threads, progress.cancel, [&](unsigned k) {
        BinaryImage::ScopedSnapshot snap(opts.snapshot);
        setVtableUnion(true);
        results[k] = summarizeFunction(*img, g.nodes[todo[k]], opts.convention,
                                       lookup, opts.resolve, &progress.cancel);
      });
      std::vector<std::pair<uint64_t, CallSummary>> batch;
      std::set<unsigned> next;
      for (unsigned k = 0; k < todo.size(); ++k) {
        auto old = session.summary(opts.convention, g.nodes[todo[k]]);
        if (old && same(*old, results[k]))
          continue;
        batch.push_back({g.nodes[todo[k]], results[k]});
        for (unsigned p : preds[todo[k]])
          next.insert(p);
      }
      if (progress.cancel)
        break;
      session.setSummaries(opts.convention, batch);
      todo.assign(next.begin(), next.end());
    }
  }
  progress.seconds = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - progress.started)
                         .count();
  setPhase(progress.cancel ? "cancelled" : "done");
  progress.running = false;
}
