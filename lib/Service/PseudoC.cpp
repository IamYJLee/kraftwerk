//===- PseudoC.cpp - Readable C from the C view's LLVM IR -----------------===//
//
// Based on remill-ir2c (remill's bin/ir2c/IR2C.cpp, Apache-2.0), the
// printer from the user's SICE work. Its original description follows; in
// Kraftwerk it prints the optimized C view (a plain function, not remill's
// flat ABI, whose paths are kept but never taken), and it was extended with
// calls to named or computed functions, the function's own stack (allocas),
// fields of the structs Kraftwerk names (`%_STARTUPINFOW.dwFlags`), and the
// instruction address of every printed line.
//
//===----------------------------------------------------------------------===//

/*
 * remill-ir2c: print a lifted LLVM function as readable C.
 *
 * Made for SICE's !LIFT (PLAN_LIFT_C.md in SICE): the input is one optimized,
 * flat-lifted function -- usually a single basic block of integer arithmetic,
 * loads and stores, ending in a tail call to __remill_flat_jump. The output
 * is compilable C99 that reads like the computation:
 *
 *   - the flat ABI's register arguments become `struct cpu` fields, copied
 *     into locals when read, and the __remill_flat_jump exit becomes
 *     assignments to the registers that changed;
 *   - remill's bookkeeping is dropped: the stores to %PC / %NEXT_PC and the
 *     memory token (a load from %PC is the entry rip);
 *   - memory reads as memory: *(uint32_t *)(rsp - 0x28);
 *   - a value used once is folded into its user (a load only if no write to
 *     memory lies between them, so memory order never changes);
 *   - LLVM's signless integers become unsigned C types, with casts where a
 *     signed operation needs them;
 *   - a vector is its bits (an XMM register: unsigned __int128); lanes are
 *     shifted and masked out of it, double / float bit casts go through
 *     memcpy, so scalar SSE math reads as C doubles;
 *   - a call SICE kept (a "sice.call" function of the whole register state,
 *     returning all of them) is `name(c);`: the registers that changed are
 *     stored to c first, and the results used are read back right after;
 *   - anything not understood is printed as UNSUPPORTED("<IR>"), which is
 *     left undefined so the C does not compile -- never silently wrong.
 *
 * Any other function (not the flat ABI) is printed as a plain C function of
 * its integer arguments.
 *
 *   remill-ir2c-21 --ir in.ll [--function NAME] [--out out.c]
 */

#include <llvm/ADT/APFloat.h>
#include "kraftwerk/Support/Copyright.h"
#include <llvm/ADT/BitVector.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <functional>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Dominators.h>
#include <llvm/Analysis/PostDominators.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>
#include "kraftwerk/Service/PseudoC.h"
#include "kraftwerk/Service/Prototypes.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// remill's flat block ABI (remill/BC/ABI.h); Kraftwerk never prints that
// ABI (IsFlat() is false), the names only keep the original code intact.
namespace remill {
constexpr unsigned kFlatPCArgNum = 0, kFlatMemoryPointerArgNum = 1,
                   kFlatNextPCArgNum = 2, kFlatFirstRegArgNum = 3,
                   kFlatNumRegs = 17 + 4 + 7 + 8 + 16 + 8,
                   kNumFlatBlockArgs = kFlatFirstRegArgNum + kFlatNumRegs;
inline bool FlatRegIsFlag(size_t idx) { return idx >= 21 && idx < 28; }
inline bool FlatRegIsXMM(size_t idx) { return idx >= 36 && idx < 52; }
inline bool FlatRegIsX87(size_t idx) { return idx >= 52 && idx < 60; }
inline constexpr size_t kFlatRSPIndex = 6, kFlatRIPIndex = 16;
struct NoNames {
  const char *operator[](size_t) const { return ""; }
};
inline constexpr NoNames kFlatRegNames{};
} // namespace remill

namespace {

// C operator precedence, higher binds tighter.
enum Prec : int {
  kTernary = 3,
  kLogOr = 4,
  kLogAnd = 5,
  kBitOr = 6,
  kBitXor = 7,
  kBitAnd = 8,
  kEquality = 9,
  kRelational = 10,
  kShift = 11,
  kAdditive = 12,
  kMultiplicative = 13,
  kUnary = 15,
  kPrimary = 16,
};

struct Expr {
  std::string s;
  int prec = kPrimary;
};

std::string Paren(const Expr &e, int min_prec) {
  return e.prec >= min_prec ? e.s : "(" + e.s + ")";
}

Expr Bin(const Expr &a, const char *op, const Expr &b, int prec) {
  // inside a bitwise or shift operator, a different binary operator gets
  // parentheses even where C's precedence would do (x & 1 ^ 1 reads badly,
  // and is what -Wparentheses flags)
  const bool strict = prec == kBitAnd || prec == kBitXor || prec == kBitOr || prec == kShift;
  auto side = [&](const Expr &e, int min) {
    if (strict && e.prec < kUnary && e.prec != prec) {
      return "(" + e.s + ")";
    }
    return Paren(e, min);
  };
  return {side(a, prec) + " " + op + " " + side(b, prec + 1), prec};
}

std::string Hex(uint64_t v) {
  if (v < 10) {
    return std::to_string(v);
  }
  char buf[32];
  std::snprintf(buf, sizeof buf, "0x%llx", static_cast<unsigned long long>(v));
  return buf;
}

std::string IRText(const llvm::Value *v) {
  std::string s;
  llvm::raw_string_ostream os(s);
  v->print(os);
  // trim, and make it safe inside a C string literal
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
    }
    out += c == '\n' ? ' ' : c;
  }
  const auto b = out.find_first_not_of(' ');
  return b == std::string::npos ? out : out.substr(b);
}

class Printer {
 public:
  Printer(llvm::Function &F) : F(F), DL(F.getParent()->getDataLayout()) {}

  std::string Print();
  int unsupported = 0;
  uint64_t base = 0; // Kraftwerk: image base (debug line = address - base + 1)
  std::string display_name; // Kraftwerk: the function's readable name
  std::vector<std::string> param_types; // Kraftwerk: prototype spellings
  std::vector<std::string> param_first_fields;
  // Kraftwerk: induction variables of loops (header -> IV), detected before
  // naming; disabled_ivs are headers a goto reaches (the for's init and
  // step would be skipped): printPseudoC prints again without them.
  struct IV {
    const llvm::PHINode *phi;
    const llvm::Value *init;
    const llvm::Instruction *next; // phi's value from the latch
    int64_t step;                  // constant step (when stepVal is null)
    const llvm::Value *stepVal = nullptr;  // loop-invariant step
    bool down = false;             // stepVal subtracted
  };
  std::map<const llvm::BasicBlock *, std::vector<IV>> ivs;
  std::set<const llvm::BasicBlock *> disabled_ivs, iv_conflicts;
  const IV *IVOf(const llvm::PHINode *phi) const {
    auto it = ivs.find(phi->getParent());
    if (it == ivs.end())
      return nullptr;
    for (const IV &iv : it->second)
      if (iv.phi == phi)
        return &iv;
    return nullptr;
  }
  void FindIVs(llvm::LoopInfo &LI) {
    static const char *intNames[] = {"i", "j", "k", "l", "m", "n"};
    for (const llvm::Loop *L : LI.getLoopsInPreorder()) {
      const llvm::BasicBlock *H = L->getHeader(), *latch = L->getLoopLatch(),
                             *pre = L->getLoopPredecessor();
      if (!latch || !pre || disabled_ivs.count(H))
        continue;
      bool named = false;
      for (const llvm::PHINode &P : H->phis()) {
        if (!live.count(&P) || P.getNumIncomingValues() != 2 || CType(P.getType()).empty())
          continue;
        const llvm::Value *init = P.getIncomingValueForBlock(pre);
        auto *next = llvm::dyn_cast<llvm::Instruction>(P.getIncomingValueForBlock(latch));
        if (!next)
          continue;
        IV iv{&P, init, next, 0};
        bool ok = false;
        if (auto *bo = llvm::dyn_cast<llvm::BinaryOperator>(next)) {
          const llvm::Value *other = nullptr;
          if (bo->getOpcode() == llvm::Instruction::Add)
            other = bo->getOperand(0) == &P ? bo->getOperand(1)
                    : bo->getOperand(1) == &P ? bo->getOperand(0) : nullptr;
          else if (bo->getOpcode() == llvm::Instruction::Sub && bo->getOperand(0) == &P)
            other = bo->getOperand(1);
          if (other) {
            if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(other); k && k->getBitWidth() <= 64) {
              iv.step = bo->getOpcode() == llvm::Instruction::Sub ? -k->getSExtValue() : k->getSExtValue();
              ok = iv.step != 0;
            } else if (L->isLoopInvariant(other)) {
              iv.stepVal = other;
              iv.down = bo->getOpcode() == llvm::Instruction::Sub;
              ok = true;
            }
          }
        } else if (auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(next);
                   g && g->getPointerOperand() == &P) {
          llvm::APInt off(64, 0);
          if (g->accumulateConstantOffset(DL, off)) {
            iv.step = off.getSExtValue();
            ok = iv.step != 0;
          }
        }
        if (!ok)
          continue;
        ivs[H].push_back(iv);
        // The first one with a constant step is i, j, k by nesting depth
        // (p, q, r when it is dereferenced: a pointer).
        if (!named && !iv.stepVal) {
          named = true;
          auto deref = [&](const llvm::Value *v) {
            for (const llvm::User *u : v->users())
              if (auto *ip = llvm::dyn_cast<llvm::IntToPtrInst>(u))
                for (const llvm::User *w : ip->users())
                  if (llvm::isa<llvm::LoadInst, llvm::StoreInst>(w))
                    return true;
            return false;
          };
          bool ptr = P.getType()->isPointerTy() || deref(&P);
          for (const llvm::User *u : P.users())
            if (auto *add = llvm::dyn_cast<llvm::BinaryOperator>(u);
                add && add->getOpcode() == llvm::Instruction::Add &&
                llvm::isa<llvm::ConstantInt>(add->getOperand(1)) && deref(add))
              ptr = true;
          static const char *ptrNames[] = {"p", "q", "r", "s"};
          std::string base = ptr ? ptrNames[std::min<unsigned>(L->getLoopDepth() - 1, 3)]
                                 : intNames[std::min<unsigned>(L->getLoopDepth() - 1, 5)];
          std::string name = base;
          for (int n = 2; taken.count(name); ++n)
            name = base + std::to_string(n);
          taken.insert(name);
          names[&P] = name;
        }
      }
      // Next values nothing else reads are the steps only.
      for (const IV &iv : ivs[H]) {
        bool other = false;
        for (const llvm::User *u : iv.next->users())
          other |= u != iv.phi;
        if (!other)
          live.erase(iv.next);
      }
      if (ivs[H].empty())
        ivs.erase(H);
    }
  }
  std::string StepText(const IV &iv) {
    if (!names.count(iv.phi))
      names[iv.phi] = NewName(iv.phi);
    const std::string &n = names[iv.phi];
    if (iv.stepVal)
      return n + (iv.down ? " -= " : " += ") + Value(iv.stepVal).s;
    if (iv.step == 1)
      return n + "++";
    if (iv.step == -1)
      return n + "--";
    return iv.step > 0 ? n + " += " + Hex(uint64_t(iv.step)) : n + " -= " + Hex(uint64_t(-iv.step));
  }
  // "for (i = 0, p = a; COND; i++, p += 4) {"
  std::string ForHeader(const std::vector<IV> &list, const std::string &cond) {
    std::string init, step;
    for (const IV &iv : list) {
      if (!names.count(iv.phi))
        names[iv.phi] = NewName(iv.phi);
      init += (init.empty() ? "" : ", ") + names[iv.phi] + " = " + Value(iv.init).s;
      step += (step.empty() ? "" : ", ") + StepText(iv);
    }
    return "for (" + init + "; " + cond + "; " + step + ") {";
  }
  std::string ret_type;

 private:
  // ---- types
  static unsigned Width(llvm::Type *t) {
    if (t->isPointerTy()) {
      return 64;
    }
    if (auto *v = llvm::dyn_cast<llvm::FixedVectorType>(t)) {  // a vector is its bits
      const unsigned b = static_cast<unsigned>(v->getPrimitiveSizeInBits().getFixedValue());
      return b == 8 || b == 16 || b == 32 || b == 64 || b == 128 ? b : 0;
    }
    return t->isIntegerTy() ? t->getIntegerBitWidth() : 0;
  }
  static bool IsFP(llvm::Type *t) {
    return t->isDoubleTy() || t->isFloatTy() || t->isX86_FP80Ty();
  }
  // a vector's lane: its type and width
  static llvm::Type *Lane(llvm::Type *t) { return llvm::cast<llvm::FixedVectorType>(t)->getElementType(); }
  static unsigned LaneWidth(llvm::Type *t) {
    return static_cast<unsigned>(Lane(t)->getPrimitiveSizeInBits().getFixedValue());
  }
  // Kraftwerk: the machine state (calls of unknown functions that keep
  // all of it): a struct with one field per register, flag and vector.
  static bool IsState(llvm::Type *t) {
    auto *st = llvm::dyn_cast<llvm::StructType>(t);
    return st && st->getNumElements() == 57;
  }
  static std::string StateField(unsigned i) {
    static const char *gprs[] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi",
                                 "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"};
    static const char *flags[] = {"cf", "pf", "af", "zf", "sf", "of"};
    if (i < 16) return gprs[i];
    if (i < 22) return flags[i - 16];
    if (i < 38) return "xmm" + std::to_string(i - 22);
    if (i == 38) return "fsbase";
    if (i == 39) return "gsbase";
    if (i < 56) return "ymmh" + std::to_string(i - 40);
    return "mem";
  }
  bool uses_state = false;
  static std::string CType(llvm::Type *t) {
    if (IsState(t))
      return "struct state";
    if (t->isDoubleTy()) {
      return "double";
    }
    if (t->isFloatTy()) {
      return "float";
    }
    if (t->isX86_FP80Ty()) {
      return "long double"; // x87 (i386 st0)
    }
    switch (Width(t)) {
      case 1: return "bool";
      case 8: return "uint8_t";
      case 16: return "uint16_t";
      case 32: return "uint32_t";
      case 64: return "uint64_t";
      case 128: return "unsigned __int128";
      default: return "";
    }
  }
  static std::string SType(unsigned w) {
    switch (w) {
      case 8: return "int8_t";
      case 16: return "int16_t";
      case 32: return "int32_t";
      case 64: return "int64_t";
      case 128: return "__int128";
      default: return "";
    }
  }
  static std::string UType(unsigned w) {
    switch (w) {
      case 1: return "bool";
      case 8: return "uint8_t";
      case 16: return "uint16_t";
      case 32: return "uint32_t";
      case 64: return "uint64_t";
      case 128: return "unsigned __int128";
      default: return "";
    }
  }

  // ---- the flat ABI
  bool IsFlat() const {
    if (true || F.arg_size() != remill::kNumFlatBlockArgs) {  // Kraftwerk: never
      return false;
    }
    return F.getArg(remill::kFlatPCArgNum)->getType()->isPointerTy() &&
           F.getArg(remill::kFlatNextPCArgNum)->getType()->isPointerTy();
  }
  // the register index of a flat argument, or -1
  int RegIndex(const llvm::Value *v) const {
    auto *a = llvm::dyn_cast<llvm::Argument>(v);
    if (!flat || !a || a->getParent() != &F) {
      return -1;
    }
    const int i = static_cast<int>(a->getArgNo()) - remill::kFlatFirstRegArgNum;
    return i >= 0 && i < static_cast<int>(remill::kFlatNumRegs) ? i : -1;
  }
  static std::string RegName(int i) {
    std::string s = remill::kFlatRegNames[i];
    for (auto &c : s) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
  }
  static std::string RegCType(int i) {
    if (remill::FlatRegIsFlag(i)) {
      return "uint8_t";
    }
    if (remill::FlatRegIsXMM(i) || remill::FlatRegIsX87(i)) {
      return "unsigned __int128";
    }
    return "uint64_t";
  }
  bool IsPCPointer(const llvm::Value *p) const {
    return flat && (p == F.getArg(remill::kFlatPCArgNum) ||
                    p == F.getArg(remill::kFlatNextPCArgNum));
  }
  // A seeded input (SICE !LIFT renames it X.in and records its live value as
  // the "sice.seed" parameter attribute): an output still equal to that
  // value is unchanged, not a write.
  bool EqualsSeed(const llvm::Value *v, const llvm::Argument *in) const {
    const auto a = F.getAttributes().getParamAttr(in->getArgNo(), "sice.seed");
    if (!a.isStringAttribute()) {
      return false;
    }
    if (auto *ce = llvm::dyn_cast<llvm::ConstantExpr>(v);
        ce && (ce->getOpcode() == llvm::Instruction::PtrToInt || ce->getOpcode() == llvm::Instruction::IntToPtr)) {
      v = ce->getOperand(0);
    }
    const std::string seed = a.getValueAsString().str();
    if (v->getType()->isVectorTy()) {  // an XMM register: "low,high"
      const auto bits = VectorBits(llvm::dyn_cast<llvm::Constant>(v));
      if (!bits || bits->getBitWidth() != 128) {
        return false;
      }
      return std::to_string(bits->trunc(64).getZExtValue()) + "," +
                 std::to_string(bits->lshr(64).trunc(64).getZExtValue()) ==
             seed;
    }
    auto *c = llvm::dyn_cast<llvm::ConstantInt>(v);
    if (!c || c->getBitWidth() > 64) {
      return false;
    }
    return std::to_string(c->getZExtValue()) == seed;
  }
  // A vector constant's bits (undef / poison lanes as 0), or nothing.
  static std::optional<llvm::APInt> VectorBits(const llvm::Constant *c) {
    auto *vt = c ? llvm::dyn_cast<llvm::FixedVectorType>(c->getType()) : nullptr;
    if (!vt) {
      return std::nullopt;
    }
    const unsigned ew = LaneWidth(vt), n = vt->getNumElements();
    llvm::APInt bits(ew * n, 0);
    for (unsigned k = 0; k < n; ++k) {
      const llvm::Constant *e = c->getAggregateElement(k);
      llvm::APInt lane(ew, 0);
      if (auto *ci = llvm::dyn_cast_or_null<llvm::ConstantInt>(e)) {
        lane = ci->getValue();
      } else if (auto *cf = llvm::dyn_cast_or_null<llvm::ConstantFP>(e)) {
        lane = cf->getValueAPF().bitcastToAPInt();
      } else if (!e || !llvm::isa<llvm::UndefValue>(e)) {
        return std::nullopt;
      }
      bits.insertBits(lane, k * ew);
    }
    return bits;
  }
  static const llvm::Function *Callee(const llvm::CallBase *c) {
    // match through the operand: getCalledFunction() is not reliable here
    return llvm::dyn_cast<llvm::Function>(c->getCalledOperand()->stripPointerCasts());
  }
  // a call SICE's !LIFT kept: an opaque function of all registers
  static const llvm::CallBase *KeptCall(const llvm::Value *v) {
    auto *c = llvm::dyn_cast<llvm::CallBase>(v);
    auto *f = c ? Callee(c) : nullptr;
    return f && f->hasFnAttribute("sice.call") && c->getType()->isStructTy() ? c : nullptr;
  }
  // its result for register r (what c->r holds after it)
  static bool IsKeptResult(const llvm::Value *v, int r) {
    auto *e = llvm::dyn_cast<llvm::ExtractValueInst>(v);
    return e && KeptCall(e->getAggregateOperand()) && e->getNumIndices() == 1 &&
           e->getIndices()[0] == static_cast<unsigned>(r);
  }
  // what c->r already holds: the input (or its seed), or a kept call's result
  bool InCpu(const llvm::Value *v, int r) const {
    const unsigned an = remill::kFlatFirstRegArgNum + r;
    const llvm::Value *stripped = v;
    if (auto *fr = llvm::dyn_cast<llvm::FreezeInst>(stripped)) {  // freeze(x) is x
      stripped = fr->getOperand(0);
    }
    if (auto *p = llvm::dyn_cast<llvm::PtrToIntOperator>(stripped)) {  // RSP/RBP
      stripped = p->getPointerOperand();
    }
    if (auto it = holds.find(r); it != holds.end() && (it->second == v || it->second == stripped)) {
      return true;
    }
    return stripped == F.getArg(an) || EqualsSeed(v, F.getArg(an)) || IsKeptResult(stripped, r);
  }
  // after a kept call, c holds what it got for each register it didn't
  // change (SICE passes those by it unchanged)
  std::map<int, const llvm::Value *> holds;
  // (the call's "sice.changed" attribute lists the registers it returns
  // changed; without it, every register is its result)
  static std::set<int> Changed(const llvm::CallBase *kc) {
    std::set<int> changed;
    const auto attr = kc->getFnAttr("sice.changed");
    if (!attr.isStringAttribute()) {
      for (int r = 0; r < static_cast<int>(remill::kFlatNumRegs); ++r) {
        changed.insert(r);
      }
    } else {
      std::istringstream list(attr.getValueAsString().str());
      for (std::string n; std::getline(list, n, ',');) {
        if (!n.empty()) {
          changed.insert(std::atoi(n.c_str()));
        }
      }
    }
    return changed;
  }
  void PassedBy(const llvm::CallBase *kc) {
    const std::set<int> changed = Changed(kc);
    for (int r = 0; r < static_cast<int>(remill::kFlatNumRegs); ++r) {
      const unsigned an = remill::kFlatFirstRegArgNum + r;
      if (an < kc->arg_size() && !changed.count(r)) {
        holds[r] = kc->getArgOperand(an);
      } else {
        holds.erase(r);
      }
    }
  }
  std::set<std::string> kept_calls;  // their prototypes

  // ---- a kept call SICE knew the callee's prototype of: a typed call
  // (call-site attributes: "sice.fn", "sice.ret", "sice.args" =
  // "type@where;..." with where a register or "rsp+0x8", the stack at the
  // call; "sice.header" or "sice.decl"; "sice.str" = "arg:addr:hex;..."
  // the text of const char * arguments as the call ran)
  static std::string Attr(const llvm::CallBase *kc, const char *name) {
    const auto a = kc->getFnAttr(name);
    return a.isStringAttribute() ? a.getValueAsString().str() : "";
  }
  static int RegByName(const std::string &n) {
    for (int r = 0; r < static_cast<int>(remill::kFlatNumRegs); ++r) {
      if (RegName(r) == n) {
        return r;
      }
    }
    return -1;
  }
  struct TypedArg {
    std::string type;
    int reg = -1;         // in this register, else
    uint64_t stack = 0;   // at rsp + stack
    std::optional<std::pair<uint64_t, std::string>> text;
  };
  // its arguments; nullopt when it isn't typed (or the attribute is off)
  static std::optional<std::vector<TypedArg>> TypedArgs(const llvm::CallBase *kc) {
    if (Attr(kc, "sice.fn").empty()) {
      return std::nullopt;
    }
    std::vector<TypedArg> out;
    std::istringstream list(Attr(kc, "sice.args"));
    for (std::string a; std::getline(list, a, ';');) {
      const size_t at = a.rfind('@');
      if (at == std::string::npos) {
        return std::nullopt;
      }
      TypedArg t;
      t.type = a.substr(0, at);
      const std::string where = a.substr(at + 1);
      if (where.rfind("rsp+", 0) == 0) {
        t.stack = std::strtoull(where.c_str() + 4, nullptr, 16);
      } else if ((t.reg = RegByName(where)) < 0) {
        return std::nullopt;
      }
      out.push_back(t);
    }
    std::istringstream strs(Attr(kc, "sice.str"));
    for (std::string e; std::getline(strs, e, ';');) {
      const size_t c1 = e.find(':'), c2 = e.find(':', c1 + 1);
      if (c1 == std::string::npos || c2 == std::string::npos) {
        continue;
      }
      const size_t k = std::strtoull(e.c_str(), nullptr, 10);
      std::string text;
      for (size_t i = c2 + 1; i + 1 < e.size(); i += 2) {
        text += static_cast<char>(std::strtoul(e.substr(i, 2).c_str(), nullptr, 16));
      }
      if (k < out.size()) {
        out[k].text = std::pair{std::strtoull(e.c_str() + c1 + 1, nullptr, 16), text};
      }
    }
    return out;
  }
  // A value known to be a constant: a literal, or a seeded input's seed.
  std::optional<uint64_t> ConstOf(const llvm::Value *v) const {
    if (auto *ce = llvm::dyn_cast<llvm::ConstantExpr>(v);
        ce && (ce->getOpcode() == llvm::Instruction::PtrToInt || ce->getOpcode() == llvm::Instruction::IntToPtr)) {
      v = ce->getOperand(0);
    }
    if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(v); c && c->getBitWidth() <= 64) {
      return c->getZExtValue();
    }
    if (auto *a = llvm::dyn_cast<llvm::Argument>(v); a && a->getParent() == &F) {
      const auto seed = F.getAttributes().getParamAttr(a->getArgNo(), "sice.seed");
      if (seed.isStringAttribute() && !a->getType()->isVectorTy()) {
        return std::strtoull(seed.getValueAsString().str().c_str(), nullptr, 10);
      }
    }
    return std::nullopt;
  }
  static std::string CString(const std::string &s) {
    std::string out = "\"";
    for (const char ch : s) {
      const auto u = static_cast<unsigned char>(ch);
      switch (ch) {
        case '\n': out += "\\n"; break;
        case '\t': out += "\\t"; break;
        case '\r': out += "\\r"; break;
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        default:
          if (u < 0x20 || u >= 0x7f) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\%03o", u);
            out += buf;
          } else {
            out += ch;
          }
      }
    }
    return out + "\"";
  }
  // register r's value going into kc: c->r when c holds it (and it isn't
  // just a name or a literal), else the value
  Expr RegArg(const llvm::CallBase *kc, int r, const std::set<int> &stored, unsigned bits = 64) {
    const llvm::Value *v = kc->getArgOperand(remill::kFlatFirstRegArgNum + r);
    // for a narrower argument, the bits above it don't matter: x & 0xffffffff, zext x
    for (bool more = bits < 64; more;) {
      more = false;
      if (auto *a = llvm::dyn_cast<llvm::BinaryOperator>(v); a && a->getOpcode() == llvm::Instruction::And) {
        auto *m = llvm::dyn_cast<llvm::ConstantInt>(a->getOperand(1));
        if (m && m->getValue().countr_one() >= bits && (folded.count(a) || !live.count(a))) {
          v = a->getOperand(0);
          more = true;
        }
      } else if (auto *z = llvm::dyn_cast<llvm::ZExtInst>(v);
                 z && Width(z->getSrcTy()) >= bits && (folded.count(z) || !live.count(z))) {
        v = z->getOperand(0);
        more = true;
      }
    }
    if (llvm::isa<llvm::ConstantInt>(v)) {
      return Value(v);
    }
    auto *in = llvm::dyn_cast<llvm::Instruction>(v);
    if (stored.count(r) && in && !folded.count(in)) {
      return Value(v);  // its name
    }
    if (v == kc->getArgOperand(remill::kFlatFirstRegArgNum + r) && (stored.count(r) || InCpu(v, r))) {
      regs_written.insert(r);  // a field of struct cpu
      return {"c->" + RegName(r), kPrimary};
    }
    return Value(v);
  }
  // the index of the parenthesis closing the one at `open`
  static size_t Closes(const std::string &s, size_t open) {
    int depth = 0;
    for (size_t k = open; k < s.size(); ++k) {
      depth += s[k] == '(' ? 1 : s[k] == ')' ? -1 : 0;
      if (depth == 0) {
        return k;
      }
    }
    return std::string::npos;
  }
  // an integer C type's width (0: not one we know)
  static unsigned IntBits(const std::string &t) {
    static const std::map<std::string, unsigned> w = {
        {"char", 8}, {"signed char", 8}, {"unsigned char", 8}, {"_Bool", 8}, {"short", 16},
        {"unsigned short", 16}, {"int", 32}, {"unsigned int", 32}, {"long", 64}, {"unsigned long", 64},
        {"long long", 64}, {"unsigned long long", 64}, {"size_t", 64}, {"ssize_t", 64}, {"int8_t", 8},
        {"uint8_t", 8}, {"int16_t", 16}, {"uint16_t", 16}, {"int32_t", 32}, {"uint32_t", 32},
        {"int64_t", 64}, {"uint64_t", 64}, {"time_t", 64}, {"off_t", 64}, {"pid_t", 32}};
    const auto it = w.find(t);
    return it == w.end() ? 0 : it->second;
  }
  // the typed call: its value, the C expression of the call itself
  Expr TypedCall(const llvm::CallBase *kc, const std::vector<TypedArg> &args, const std::set<int> &stored) {
    std::string call = Attr(kc, "sice.fn") + "(";
    for (size_t k = 0; k < args.size(); ++k) {
      const TypedArg &a = args[k];
      const bool fp = a.type == "double" || a.type == "float";
      Expr e;
      if (a.reg < 0) {  // on the stack
        const Expr rsp = RegArg(kc, static_cast<int>(remill::kFlatRSPIndex), stored);
        e = {"*(" + a.type + (a.type.back() == '*' ? "" : " ") + "*)(" + Bin(rsp, "+", {Hex(a.stack), kPrimary}, kAdditive).s + ")", kUnary};
      } else if (fp) {
        const Expr bits = RegArg(kc, a.reg, stored);
        // a value just made from a double's bits: the double
        const std::string from = a.type == "double" ? "(unsigned __int128)bits_f64(" : "(unsigned __int128)bits_f32(";
        if (bits.s.rfind(from, 0) == 0 && Closes(bits.s, from.size() - 1) == bits.s.size() - 1) {
          e = {bits.s.substr(from.size(), bits.s.size() - from.size() - 1), kTernary};
        } else {
          e = a.type == "double" ? FromBits(llvm::Type::getDoubleTy(F.getContext()), Cast("uint64_t", bits))
                                 : FromBits(llvm::Type::getFloatTy(F.getContext()), Cast("uint32_t", bits));
        }
      } else {
        const llvm::Value *v = kc->getArgOperand(remill::kFlatFirstRegArgNum + a.reg);
        const auto c = ConstOf(v);
        const unsigned bits = IntBits(a.type);
        if (a.text && c && *c == a.text->first) {
          e = {CString(a.text->second), kPrimary};  // the string itself
        } else if (llvm::isa<llvm::ConstantInt>(v) && a.type.back() != '*' && bits) {
          // a literal: as the parameter's type takes it (-1 for an int's 0xffffffff)
          const uint64_t low = bits == 64 ? *c : *c & ((uint64_t(1) << bits) - 1);
          const bool neg = a.type.rfind("unsigned", 0) != 0 && a.type.rfind("uint", 0) != 0 && a.type != "size_t" &&
                           a.type != "_Bool" && low >> (bits - 1);
          e = neg ? Expr{"-" + Hex((bits == 64 ? 0 : uint64_t(1) << bits) - low), kUnary} : Expr{Hex(low), kPrimary};
          if (neg && bits == 64 && low == uint64_t(1) << 63) {
            e = Cast(a.type, Value(v));  // (no literal for INT64_MIN)
          }
        } else {
          e = Cast(a.type, RegArg(kc, a.reg, stored, bits ? bits : 64));
          if (a.text) {
            std::string t = CString(a.text->second.size() > 40 ? a.text->second.substr(0, 40) + "..." : a.text->second);
            for (size_t p = t.find("*/"); p != std::string::npos; p = t.find("*/", p)) {
              t.replace(p, 2, "*\\/");  // (it can't end the comment)
            }
            e.s += " /* " + t + " */";
          }
        }
      }
      call += (k ? ", " : "") + e.s;
    }
    return {call + ")", kPrimary};
  }
  std::set<std::string> c_headers, c_decls;  // what the typed calls need
  static bool IsFlatJump(const llvm::Instruction *i) {
    auto *c = llvm::dyn_cast<llvm::CallBase>(i);
    auto *f = c ? Callee(c) : nullptr;
    return f && f->getName() == "__remill_flat_jump";
  }

  // ---- values
  Expr Value(const llvm::Value *v);
  Expr Constant(const llvm::ConstantInt *c);
  Expr Constant(const llvm::APInt &v);
  Expr Float(const llvm::ConstantFP *c);
  Expr FCompare(const llvm::FCmpInst *c);
  Expr Vector(const llvm::Instruction *i);
  std::optional<Expr> TableLoad(const llvm::LoadInst *l);
  // a vector value's lane k, as its C type (FP lanes as double / float)
  Expr LaneOf(const llvm::Value *v, unsigned k);
  // bits as the lane type, and back: double <-> uint64_t through memcpy
  Expr FromBits(llvm::Type *t, const Expr &bits);
  Expr ToBits(llvm::Type *t, const Expr &v);
  void Need(const std::string &name, const std::string &def) {
    if (helpers_needed.insert(name).second) {
      helper_defs.push_back(def);
    }
  }
  Expr Compute(const llvm::Instruction *i);
  Expr Compare(const llvm::ICmpInst *c, llvm::CmpInst::Predicate pred);
  Expr Negate(const llvm::Value *cond);
  const llvm::Instruction *computing = nullptr;  // the sext being printed (Signed)
  Expr Unsupported(const llvm::Value *v) {
    ++unsupported;
    return {"UNSUPPORTED(\"" + IRText(v) + "\")", kPrimary};
  }
  Expr Address(const llvm::Value *ptr) { return Value(ptr); }
  Expr Deref(llvm::Type *t, const llvm::Value *ptr) {
    // Kraftwerk: a named struct field is an lvalue of its own.
    if (auto f = StructName(ptr); f && IsField(*f))
      return {*f, kPrimary};
    if (auto f = StructName(ptr); f && !FirstField(ptr).empty())
      return {*f + "." + FirstField(ptr), kPrimary};  // offset 0: the first field
    if (auto *a = llvm::dyn_cast<llvm::Argument>(ptr);
        a && a->getArgNo() < param_first_fields.size() && !param_first_fields[a->getArgNo()].empty())
      return {names[a] + "->" + param_first_fields[a->getArgNo()], kPrimary};
    // Kraftwerk: a slot of the own stack that is a local.
    if (const Local *l = LocalAt(ptr); l && l->type == t)
      return {l->name, kPrimary};
    // Kraftwerk: a global accessed as its own type is just its name.
    if (auto *g = llvm::dyn_cast<llvm::GlobalVariable>(ptr);
        g && g->getValueType() == t && !StructName(g))
      return {GlobalName(g), kPrimary};
    const Expr a = Address(ptr);
    return {"*(" + CType(t) + " *)" + Paren(a, kUnary), kUnary};
  }
  static std::string GlobalName(const llvm::GlobalValue *g) {
    std::string n;
    for (char c : g->getName())
      n += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
    return n;
  }
  // A parameter printed with a pointer type (its arithmetic needs casts).
  bool TypedPointerArg(const llvm::Value *v) const {
    auto *a = llvm::dyn_cast<llvm::Argument>(v);
    return a && a->getType()->isPointerTy();
  }
  static std::string FirstField(const llvm::Value *v) {
    const llvm::MDNode *md = nullptr;
    if (auto *i = llvm::dyn_cast<llvm::Instruction>(v))
      md = i->getMetadata("kraftwerk.struct");
    else if (auto *g = llvm::dyn_cast<llvm::GlobalVariable>(v))
      md = g->getMetadata("kraftwerk.struct");
    if (md && md->getNumOperands() == 1)
      if (auto *s = llvm::dyn_cast<llvm::MDString>(md->getOperand(0)))
        return s->getString().str();
    return "";
  }
  static bool IsField(const std::string &n) {
    return n.find('.') != std::string::npos || n.find("->") != std::string::npos;
  }
  // Kraftwerk: a struct object or field it named (`kraftwerk.struct`
  // metadata on the address): "_STARTUPINFOW" or "_STARTUPINFOW.dwFlags".
  static std::optional<std::string> StructName(const llvm::Value *v) {
    const llvm::MDNode *md = nullptr;
    if (auto *i = llvm::dyn_cast<llvm::Instruction>(v))
      md = i->getMetadata("kraftwerk.struct");
    else if (auto *g = llvm::dyn_cast<llvm::GlobalVariable>(v))
      md = g->getMetadata("kraftwerk.struct");
    if (!md || !v->hasName())
      return std::nullopt;
    return v->getName().str();
  }
  // Kraftwerk: calls of named functions (imports, its own functions under
  // their readable names) and through pointers (a vftable slot named
  // "vfn.Class::method" prints as that method).
  Expr GenericCall(const llvm::CallBase *c) {
    // An indirect jump the lift could not resolve: its target only.
    if (const llvm::Function *f = Callee(c);
        f && f->getName() == "__kraftwerk_jump_indirect" && c->arg_size() > 0)
      return {"jump_indirect(" + Value(c->getArgOperand(0)).s + ") /* unresolved */", kPrimary};
    // A call that keeps the whole state: call_state(target).
    if (const llvm::Function *f = Callee(c);
        f && f->getName().starts_with("__kraftwerk_call") && c->arg_size() > 0)
      return {"call_state(" + Value(c->getArgOperand(0)).s + ")", kPrimary};
    std::string callee;
    if (const llvm::Function *f = Callee(c)) {
      callee = f->getName().str();
    } else {
      const llvm::Value *t = c->getCalledOperand();
      if (t->hasName() && t->getName().starts_with("vfn."))
        callee = "/* virtual */ " + t->getName().drop_front(4).str();
      else if (t->hasName() && t->getName().starts_with("env->"))
        callee = "(*env)->" + t->getName().drop_front(5).str(); // JNI
      else
        callee = "(*(void (*)())" + Paren(Value(t), kUnary) + ")";
    }
    std::string s = callee + "(";
    for (unsigned k = 0; k < c->arg_size(); ++k)
      s += (k ? ", " : "") + Value(c->getArgOperand(k)).s;
    return {s + ")", kPrimary};
  }
  std::vector<std::string> alloca_decls; // uint8_t stack[N];
  // Kraftwerk: slots of the own stack as locals. stack_base is the alloca,
  // entry_rsp the offset of the entry rsp in it; a local is a slot below
  // every escaping address, accessed with one type only; one never read is
  // dead (its stores are not printed).
  const llvm::AllocaInst *stack_base = nullptr;
  int64_t entry_rsp = 0;
  struct Local {
    llvm::Type *type = nullptr;
    unsigned size = 0;
    bool loaded = false, mixed = false;
    std::string name;
  };
  std::map<int64_t, Local> locals;
  std::optional<int64_t> StackOff(const llvm::Value *p) const {
    if (!stack_base)
      return std::nullopt;
    if (p == stack_base)
      return 0;
    if (auto *g = llvm::dyn_cast<llvm::GEPOperator>(p)) {
      llvm::APInt off(64, 0);
      if (g->getPointerOperand() == stack_base && g->accumulateConstantOffset(DL, off))
        return off.getSExtValue();
      return std::nullopt;
    }
    const llvm::Value *x = nullptr;
    if (auto *ip = llvm::dyn_cast<llvm::IntToPtrInst>(p))
      x = ip->getOperand(0);
    else if (auto *ce = llvm::dyn_cast<llvm::ConstantExpr>(p);
             ce && ce->getOpcode() == llvm::Instruction::IntToPtr)
      x = ce->getOperand(0);
    if (!x)
      return std::nullopt;
    int64_t off = 0;
    if (auto *add = llvm::dyn_cast<llvm::BinaryOperator>(x);
        add && add->getOpcode() == llvm::Instruction::Add)
      if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1))) {
        off = k->getSExtValue();
        x = add->getOperand(0);
      }
    if (auto *pi = llvm::dyn_cast<llvm::PtrToIntInst>(x); pi && pi->getOperand(0) == stack_base)
      return off;
    return std::nullopt;
  }
  // A stack address as an integer: ptrtoint(stack) [+ C].
  std::optional<int64_t> IntOff(const llvm::Value *x) const {
    if (!stack_base)
      return std::nullopt;
    int64_t off = 0;
    if (auto *add = llvm::dyn_cast<llvm::BinaryOperator>(x);
        add && add->getOpcode() == llvm::Instruction::Add)
      if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(add->getOperand(1))) {
        off = k->getSExtValue();
        x = add->getOperand(0);
      }
    if (auto *pi = llvm::dyn_cast<llvm::PtrToIntInst>(x); pi && pi->getOperand(0) == stack_base)
      return off;
    return std::nullopt;
  }
  const Local *LocalAt(const llvm::Value *p) const {
    auto off = StackOff(p);
    if (!off)
      return nullptr;
    auto it = locals.find(*off);
    return it != locals.end() && !it->second.mixed ? &it->second : nullptr;
  }
  bool DeadStore(const llvm::StoreInst *s) const {
    const Local *l = LocalAt(s->getPointerOperand());
    return l && !l->loaded;
  }
  void FindLocals() {
    for (auto &i : F.getEntryBlock())
      if (auto *a = llvm::dyn_cast<llvm::AllocaInst>(&i)) {
        stack_base = a;
        break;
      }
    if (!stack_base)
      return;
    uint64_t size = DL.getTypeAllocSize(stack_base->getAllocatedType()).getFixedValue();
    entry_rsp = int64_t(size) - 72;  // the C view's own stack (addCWrapper)
    // Escapes: any use of a stack address but as the address of a load or
    // store makes what lies at and above it reachable from outside.
    int64_t floor = INT64_MAX;
    std::vector<const llvm::Value *> work{stack_base};
    std::set<const llvm::Value *> seen;
    while (!work.empty()) {
      const llvm::Value *v = work.back();
      work.pop_back();
      if (!seen.insert(v).second)
        continue;
      for (const llvm::User *u : v->users()) {
        auto *ui = llvm::dyn_cast<llvm::Instruction>(u);
        if (!ui)
          continue;
        auto off = StackOff(ui);
        if (off) {  // another address into the stack
          work.push_back(ui);
          continue;
        }
        if (llvm::isa<llvm::PtrToIntInst>(ui) ||
            (llvm::isa<llvm::BinaryOperator>(ui) &&
             llvm::cast<llvm::BinaryOperator>(ui)->getOpcode() == llvm::Instruction::Add &&
             llvm::isa<llvm::ConstantInt>(ui->getOperand(1)))) {
          work.push_back(ui);  // part of an address computation
          continue;
        }
        auto vo = StackOff(v);
        if (!vo)
          vo = IntOff(v);
        if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(ui); ld && vo && ld->getPointerOperand() == v)
          continue;
        if (auto *st = llvm::dyn_cast<llvm::StoreInst>(ui);
            st && vo && st->getPointerOperand() == v && st->getValueOperand() != v)
          continue;
        floor = std::min(floor, vo ? *vo : INT64_MIN);
      }
    }
    for (auto &bb : F)
      for (auto &i : bb) {
        const llvm::Value *ptr = nullptr;
        llvm::Type *t = nullptr;
        bool load = false;
        if (auto *ld = llvm::dyn_cast<llvm::LoadInst>(&i)) {
          ptr = ld->getPointerOperand();
          t = ld->getType();
          load = true;
        } else if (auto *st = llvm::dyn_cast<llvm::StoreInst>(&i)) {
          ptr = st->getPointerOperand();
          t = st->getValueOperand()->getType();
        }
        auto off = ptr ? StackOff(ptr) : std::nullopt;
        if (!off || *off >= floor || CType(t).empty())
          continue;
        Local &l = locals[*off];
        if (l.type && l.type != t)
          l.mixed = true;
        l.type = t;
        l.size = unsigned(DL.getTypeStoreSize(t).getFixedValue());
        l.loaded |= load;
      }
    // Overlapping slots stay memory.
    for (auto it = locals.begin(); it != locals.end(); ++it) {
      auto next = std::next(it);
      if (next != locals.end() && it->first + int64_t(it->second.size) > next->first)
        it->second.mixed = next->second.mixed = true;
      if (it->first + int64_t(it->second.size) > floor)
        it->second.mixed = true;
    }
    for (auto &[off, l] : locals) {
      int64_t rel = entry_rsp - off;
      l.name = rel > 0 ? "local_" + llvm::utohexstr(uint64_t(rel), true)
               : rel == 0 ? "retaddr"
                          : "arg_" + llvm::utohexstr(uint64_t(-rel), true);
    }
  }
  // Kraftwerk: the instruction a printed line comes from (its address).
  const llvm::Instruction *current = nullptr;
  Expr Cast(const std::string &type, const Expr &e) {
    return {"(" + type + ")" + Paren(e, kUnary), kUnary};
  }
  // a narrow (< 32 bit) arithmetic result, truncated back to its type
  Expr Narrow(llvm::Type *t, Expr e) {
    const unsigned w = Width(t);
    return w > 1 && w < 32 ? Cast(CType(t), e) : e;
  }
  Expr Signed(const llvm::Value *v) {
    if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(v); c && c->getBitWidth() <= 64 && c->getBitWidth() > 1) {
      const int64_t s = c->getSExtValue();  // a literal needs no cast
      return s < 0 ? Expr{"-" + Hex(uint64_t(-(s + 1)) + 1), kUnary} : Expr{Hex(uint64_t(s)), kPrimary};
    }
    if (auto *x = llvm::dyn_cast<llvm::SExtInst>(v);
        x && (folded.count(x) || computing == x) && Width(x->getSrcTy()) > 1) {
      return Cast(SType(Width(v->getType())), Signed(x->getOperand(0)));  // (int64_t)(int32_t)d
    }
    return Cast(SType(Width(v->getType())), Value(v));
  }
  Expr Helper(const std::string &name, unsigned w, std::vector<Expr> args);
  Expr Intrinsic(const llvm::CallBase *c, const llvm::Function *f);

  // ---- naming and folding
  void DecideFolding();
  void DecideLiveness();
  std::set<const llvm::Instruction *> live;
  std::map<const llvm::AtomicCmpXchgInst *, std::pair<std::string, std::string>> cmpxchg_names;  // old, ok
  std::string NewName(const llvm::Value *v);

  llvm::Function &F;
  const llvm::DataLayout &DL;
  bool flat = false;
  std::map<const llvm::Value *, std::string> names;
  std::set<const llvm::Instruction *> folded;
  std::set<std::string> taken;
  std::set<std::string> helpers_needed;
  std::vector<std::string> helper_defs;
  std::set<int> regs_read, regs_written;
  bool reads_rip = false;
  // the last value remill's bookkeeping stored to %PC / %NEXT_PC
  std::map<const llvm::Value *, const llvm::Value *> pc_store;
  int temps = 0;
};

Expr Printer::Constant(const llvm::ConstantInt *c) { return Constant(c->getValue()); }

Expr Printer::Constant(const llvm::APInt &v) {
  const unsigned w = v.getBitWidth();
  if (w == 1) {
    return {v.isZero() ? "0" : "1", kPrimary};
  }
  if (w <= 64) {
    return {Hex(v.getZExtValue()), kPrimary};
  }
  if (v.getActiveBits() <= 64) {
    return {"(unsigned __int128)" + Hex(v.getZExtValue()), kUnary};
  }
  const uint64_t hi = v.lshr(64).trunc(64).getZExtValue(), lo = v.trunc(64).getZExtValue();
  if (!lo) {
    return {"((unsigned __int128)" + Hex(hi) + " << 64)", kPrimary};
  }
  return {"((unsigned __int128)" + Hex(hi) + " << 64 | " + Hex(lo) + ")", kPrimary};
}

// A double / float literal: the shortest decimal that reads back exactly.
Expr Printer::Float(const llvm::ConstantFP *c) {
  const bool f32 = c->getType()->isFloatTy();
  if (c->getType()->isX86_FP80Ty()) {
    // Exactly, with all 64 mantissa bits.
    const llvm::APFloat &a = c->getValueAPF();
    if (a.isNaN())
      return {"__builtin_nanl(\"\")", kPrimary};
    if (a.isInfinity())
      return a.isNegative() ? Expr{"-__builtin_infl()", kUnary} : Expr{"__builtin_infl()", kPrimary};
    llvm::SmallString<40> str;
    a.toString(str, /*FormatPrecision=*/0, /*FormatMaxPadding=*/0);
    std::string t = str.str().str();
    if (t.find_first_of(".eE") == std::string::npos)
      t += ".0";
    return {t + "L", t[0] == '-' ? kUnary : kPrimary};
  }
  if (!f32 && !c->getType()->isDoubleTy()) {
    return Unsupported(c);
  }
  const llvm::APFloat &a = c->getValueAPF();
  const std::string sfx = f32 ? "f" : "";
  if (a.isNaN()) {
    return {"__builtin_nan" + sfx + "(\"\")", kPrimary};
  }
  if (a.isInfinity()) {
    return a.isNegative() ? Expr{"-__builtin_inf" + sfx + "()", kUnary} : Expr{"__builtin_inf" + sfx + "()", kPrimary};
  }
  const double d = f32 ? static_cast<double>(a.convertToFloat()) : a.convertToDouble();
  char buf[64] = {};
  for (int prec = 1; prec <= 17; ++prec) {
    std::snprintf(buf, sizeof buf, "%.*g", prec, d);
    if (f32 ? std::strtof(buf, nullptr) == static_cast<float>(d) : std::strtod(buf, nullptr) == d) {
      break;
    }
  }
  std::string s = buf;
  if (s.find_first_of(".en") == std::string::npos) {
    s += ".0";
  }
  return {s + sfx, s[0] == '-' ? kUnary : kPrimary};
}

Expr Printer::FromBits(llvm::Type *t, const Expr &bits) {
  if (t->isDoubleTy()) {
    Need("f64_bits", "static inline double f64_bits(uint64_t x) { double d; __builtin_memcpy(&d, &x, 8); return d; }");
    return {"f64_bits(" + bits.s + ")", kPrimary};
  }
  if (t->isFloatTy()) {
    Need("f32_bits", "static inline float f32_bits(uint32_t x) { float f; __builtin_memcpy(&f, &x, 4); return f; }");
    return {"f32_bits(" + bits.s + ")", kPrimary};
  }
  if (t->isX86_FP80Ty()) {
    Need("f80_bits", "static inline long double f80_bits(unsigned __int128 x) { long double d = 0; __builtin_memcpy(&d, &x, 10); return d; }");
    return {"f80_bits(" + bits.s + ")", kPrimary};
  }
  return Cast(CType(t), bits);
}

Expr Printer::ToBits(llvm::Type *t, const Expr &v) {
  if (t->isDoubleTy()) {
    Need("bits_f64", "static inline uint64_t bits_f64(double d) { uint64_t x; __builtin_memcpy(&x, &d, 8); return x; }");
    return {"bits_f64(" + v.s + ")", kPrimary};
  }
  if (t->isFloatTy()) {
    Need("bits_f32", "static inline uint32_t bits_f32(float f) { uint32_t x; __builtin_memcpy(&x, &f, 4); return x; }");
    return {"bits_f32(" + v.s + ")", kPrimary};
  }
  if (t->isX86_FP80Ty()) {
    Need("bits_f80", "static inline unsigned __int128 bits_f80(long double d) { unsigned __int128 x = 0; __builtin_memcpy(&x, &d, 10); return x; }");
    return {"bits_f80(" + v.s + ")", kPrimary};
  }
  return v;
}

Expr Printer::LaneOf(const llvm::Value *v, unsigned k) {
  llvm::Type *lt = Lane(v->getType());
  const unsigned ew = LaneWidth(v->getType());
  const Expr whole = Value(v);
  const Expr bits = k == 0 ? Cast(UType(ew), whole)
                           : Cast(UType(ew), Bin(whole, ">>", {std::to_string(k * ew), kPrimary}, kShift));
  return lt->isIntegerTy() ? bits : FromBits(lt, bits);
}

// A load from a constant integer table (LLVM's switch.table globals):
// ((const T[]){a, b, ...})[index].
std::optional<Expr> Printer::TableLoad(const llvm::LoadInst *l) {
  auto *g = llvm::dyn_cast<llvm::GEPOperator>(l->getPointerOperand());
  if (!g || g->getNumIndices() != 2) {
    return std::nullopt;
  }
  auto *gv = llvm::dyn_cast<llvm::GlobalVariable>(g->getPointerOperand());
  auto *z = llvm::dyn_cast<llvm::ConstantInt>(g->getOperand(1));
  if (!gv || !gv->isConstant() || !gv->hasDefinitiveInitializer() || !z || !z->isZero()) {
    return std::nullopt;
  }
  // integer elements (poison reads as 0), loaded whole -- as an integer or as a vector's bits
  auto *at = llvm::dyn_cast<llvm::ArrayType>(gv->getValueType());
  llvm::Type *et = at ? at->getElementType() : nullptr;
  if (!et || !et->isIntegerTy() || Width(et) > 64 || Width(et) != Width(l->getType()) ||
      !UType(Width(et)).size()) {
    return std::nullopt;
  }
  std::string s = "((const " + UType(Width(et)) + "[]){";
  for (unsigned k = 0; k < at->getNumElements(); ++k) {
    auto *e = llvm::dyn_cast_or_null<llvm::ConstantInt>(gv->getInitializer()->getAggregateElement(k));
    s += (k ? ", " : "") + (e ? Hex(e->getZExtValue()) : std::string("0"));
  }
  return Expr{s + "})[" + Value(g->getOperand(2)).s + "]", kPrimary};
}

// Vector instructions, on the vector's bits: lanes in and out by shifts.
Expr Printer::Vector(const llvm::Instruction *i) {
  using llvm::Instruction;
  llvm::Type *t = i->getType();
  const unsigned W = Width(t);
  auto *vt = llvm::dyn_cast<llvm::FixedVectorType>(t);
  if (!W || !vt || !UType(LaneWidth(t)).size() || !CType(Lane(t)).size()) {
    return Unsupported(i);
  }
  const unsigned ew = LaneWidth(t), n = vt->getNumElements();
  llvm::Type *lt = Lane(t);
  // lane k's value (a C expression of the lane type) placed at its bits
  auto place = [&](const Expr &lane, unsigned k) {
    const Expr bits = Cast(UType(W), lt->isIntegerTy() ? lane : ToBits(lt, lane));  // unsigned: zero-extends
    return k == 0 ? bits : Bin(bits, "<<", {std::to_string(k * ew), kPrimary}, kShift);
  };
  auto pack = [&](const std::vector<std::optional<Expr>> &lanes) {
    std::optional<Expr> out;
    for (unsigned k = 0; k < lanes.size(); ++k) {
      if (lanes[k]) {
        const Expr p = place(*lanes[k], k);
        out = out ? Bin(*out, "|", p, kBitOr) : p;
      }
    }
    return out ? *out : Expr{"0", kPrimary};
  };
  if (auto *ie = llvm::dyn_cast<llvm::InsertElementInst>(i)) {
    auto *idx = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2));
    if (!idx || idx->getZExtValue() >= n) {
      return Unsupported(i);
    }
    const unsigned k = static_cast<unsigned>(idx->getZExtValue());
    const Expr lane = place(Value(ie->getOperand(1)), k);
    const llvm::Value *base = ie->getOperand(0);
    if (auto *bc = llvm::dyn_cast<llvm::Constant>(base)) {
      if (auto bits = VectorBits(bc)) {
        bits->insertBits(llvm::APInt(ew, 0), k * ew);  // the lane being replaced
        return bits->isZero() ? lane : Bin(Constant(*bits), "|", lane, kBitOr);
      }
    }
    llvm::APInt keep = ~llvm::APInt::getBitsSet(W, k * ew, k * ew + ew);
    return Bin(Bin(Value(base), "&", Constant(keep), kBitAnd), "|", lane, kBitOr);
  }
  if (auto *sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(i)) {
    const unsigned in_n = llvm::cast<llvm::FixedVectorType>(sv->getOperand(0)->getType())->getNumElements();
    std::vector<std::optional<Expr>> lanes(n);
    for (unsigned k = 0; k < n; ++k) {
      const int m = sv->getMaskValue(k);
      if (m < 0) {
        continue;  // undef lane: 0
      }
      const llvm::Value *src = sv->getOperand(static_cast<unsigned>(m) < in_n ? 0 : 1);
      if (auto *sc = llvm::dyn_cast<llvm::Constant>(src); sc && VectorBits(sc) && VectorBits(sc)->isZero()) {
        continue;
      }
      lanes[k] = LaneOf(src, static_cast<unsigned>(m) % in_n);
    }
    return pack(lanes);
  }
  if (auto *b = llvm::dyn_cast<llvm::BinaryOperator>(i)) {
    switch (b->getOpcode()) {  // bitwise: on the whole vector
      case Instruction::And: return Bin(Value(b->getOperand(0)), "&", Value(b->getOperand(1)), kBitAnd);
      case Instruction::Or: return Bin(Value(b->getOperand(0)), "|", Value(b->getOperand(1)), kBitOr);
      case Instruction::Xor: return Bin(Value(b->getOperand(0)), "^", Value(b->getOperand(1)), kBitXor);
      default: break;
    }
    const char *op = nullptr;
    int prec = kAdditive;
    switch (b->getOpcode()) {  // lane by lane
      case Instruction::Add: case Instruction::FAdd: op = "+"; break;
      case Instruction::Sub: case Instruction::FSub: op = "-"; break;
      case Instruction::Mul: case Instruction::FMul: op = "*"; prec = kMultiplicative; break;
      case Instruction::FDiv: op = "/"; prec = kMultiplicative; break;
      case Instruction::Shl: case Instruction::LShr: case Instruction::AShr: {  // lane by lane, in the lane type
        if (!lt->isIntegerTy()) {
          return Unsupported(i);
        }
        std::vector<std::optional<Expr>> lanes(n);
        for (unsigned k = 0; k < n; ++k) {
          const Expr cnt = LaneOf(b->getOperand(1), k);
          Expr l = LaneOf(b->getOperand(0), k);
          if (b->getOpcode() == Instruction::AShr) {
            l = Cast("int" + std::to_string(ew) + "_t", l);
          } else if (ew < 32) {
            l = Cast("uint32_t", l);
          }
          lanes[k] = Cast(CType(lt), Bin(l, b->getOpcode() == Instruction::Shl ? "<<" : ">>", cnt, kShift));
        }
        return pack(lanes);
      }
      default: return Unsupported(i);
    }
    std::vector<std::optional<Expr>> lanes(n);
    for (unsigned k = 0; k < n; ++k) {
      Expr l = LaneOf(b->getOperand(0), k);
      if (lt->isIntegerTy() && ew < 32) {
        l = Cast("uint32_t", l);
      }
      lanes[k] = Bin(l, op, LaneOf(b->getOperand(1), k), prec);
    }
    return pack(lanes);
  }
  if (auto *c = llvm::dyn_cast<llvm::CastInst>(i); c && c->getOpcode() == Instruction::BitCast) {
    llvm::Type *from = c->getOperand(0)->getType();
    if (Width(from) == W) {
      return Value(c->getOperand(0));  // vector <-> vector / integer: the same bits
    }
    if (IsFP(from) && from->getPrimitiveSizeInBits() == W) {
      return Cast(UType(W), ToBits(from, Value(c->getOperand(0))));
    }
  }
  return Unsupported(i);
}

Expr Printer::FCompare(const llvm::FCmpInst *c) {
  const Expr a = Value(c->getOperand(0)), b = Value(c->getOperand(1));
  auto call = [&](const char *fn) { return Expr{std::string(fn) + "(" + a.s + ", " + b.s + ")", kPrimary}; };
  auto not_ = [&](const Expr &e) { return Expr{"!" + Paren(e, kUnary), kUnary}; };
  switch (c->getPredicate()) {
    case llvm::CmpInst::FCMP_FALSE: return {"0", kPrimary};
    case llvm::CmpInst::FCMP_TRUE: return {"1", kPrimary};
    case llvm::CmpInst::FCMP_OEQ: return Bin(a, "==", b, kEquality);
    case llvm::CmpInst::FCMP_OGT: return Bin(a, ">", b, kRelational);
    case llvm::CmpInst::FCMP_OGE: return Bin(a, ">=", b, kRelational);
    case llvm::CmpInst::FCMP_OLT: return Bin(a, "<", b, kRelational);
    case llvm::CmpInst::FCMP_OLE: return Bin(a, "<=", b, kRelational);
    case llvm::CmpInst::FCMP_ONE: return call("__builtin_islessgreater");
    case llvm::CmpInst::FCMP_ORD: return not_(call("__builtin_isunordered"));
    case llvm::CmpInst::FCMP_UNO: return call("__builtin_isunordered");
    case llvm::CmpInst::FCMP_UEQ: return not_(call("__builtin_islessgreater"));
    case llvm::CmpInst::FCMP_UGT: return not_(Bin(a, "<=", b, kRelational));
    case llvm::CmpInst::FCMP_UGE: return not_(Bin(a, "<", b, kRelational));
    case llvm::CmpInst::FCMP_ULT: return not_(Bin(a, ">=", b, kRelational));
    case llvm::CmpInst::FCMP_ULE: return not_(Bin(a, ">", b, kRelational));
    case llvm::CmpInst::FCMP_UNE: return Bin(a, "!=", b, kEquality);
    default: return Unsupported(c);
  }
}

std::string Printer::NewName(const llvm::Value *v) {
  // a short, meaningful LLVM name is kept (v.i -> v_i); the rest are tN
  std::string base;
  // Kraftwerk: parameters keep their names (xmm0, this).
  if (llvm::isa<llvm::Argument>(v) && v->hasName()) {
    for (char c : v->getName())
      base += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
    if (!base.empty() && !std::isdigit(static_cast<unsigned char>(base[0])) &&
        !taken.count(base)) {
      taken.insert(base);
      return base;
    }
    base.clear();
  }
  if (v->hasName()) {
    for (char c : v->getName()) {
      base += std::isalnum(static_cast<unsigned char>(c)) ? c : '_';
    }
    for (bool more = true; more;) {
      more = false;
      while (base.size() > 1 && std::isdigit(static_cast<unsigned char>(base.back()))) {
        base.pop_back();  // rsp_slot248 -> rsp_slot (LLVM's numbering)
      }
      if (base.size() > 2 && base.compare(base.size() - 2, 2, "_i") == 0) {
        base.resize(base.size() - 2);  // rsp_next.i -> rsp_next (the inliner's suffix)
        more = true;
      }
    }
    while (!base.empty() && base.back() == '_') {
      base.pop_back();
    }
    if (base.size() > 40 || base.find("sroa") != std::string::npos ||
        base.find("insert") != std::string::npos || base.find("extract") != std::string::npos ||
        std::isdigit(static_cast<unsigned char>(base[0]))) {
      base.clear();
    }
  }
  if (flat && base == "c") {
    base.clear();  // the struct cpu pointer
  }
  static const std::set<std::string> reserved = {
      "cpu", "bool", "int", "char", "long", "short", "unsigned", "signed", "if", "else", "for",
      "while", "do", "return", "goto", "switch", "case", "default", "break", "continue", "struct",
      "union", "enum", "void", "const", "static", "inline", "sizeof", "true", "false"};
  std::string name = base.empty() ? "t" + std::to_string(++temps) : base;
  for (int n = 2; taken.count(name) || reserved.count(name); ++n) {
    name = (base.empty() ? "t" + std::to_string(++temps) : base + "_" + std::to_string(n));
  }
  taken.insert(name);
  return name;
}

Expr Printer::Value(const llvm::Value *v) {
  if (auto f = StructName(v))
    return {"&" + *f, kUnary};
  if (auto *g = llvm::dyn_cast<llvm::GlobalValue>(v))  // Kraftwerk: globals by name
    return {"&" + GlobalName(g), kUnary};
  if (auto *i = llvm::dyn_cast<llvm::Instruction>(v)) {
    if (folded.count(i)) {
      return Compute(i);
    }
    auto it = names.find(i);
    return it != names.end() ? Expr{it->second, kPrimary} : Unsupported(v);
  }
  if (auto *a = llvm::dyn_cast<llvm::Argument>(v)) {
    const int r = RegIndex(a);
    if (r >= 0) {
      regs_read.insert(r);
      return {RegName(r), kPrimary};
    }
    auto it = names.find(a);
    if (it != names.end()) {
      return {it->second, kPrimary};
    }
    if (flat && a == F.getArg(remill::kFlatMemoryPointerArgNum)) {
      return {"0 /* memory */", kPrimary};
    }
    return Unsupported(v);
  }
  if (auto *k = llvm::dyn_cast<llvm::Constant>(v); k && v->getType()->isVectorTy()) {
    if (const auto bits = VectorBits(k); bits && Width(v->getType())) {
      return Constant(*bits);
    }
    return Unsupported(v);
  }
  if (auto *c = llvm::dyn_cast<llvm::ConstantInt>(v)) {
    return Constant(c);
  }
  if (auto *f = llvm::dyn_cast<llvm::ConstantFP>(v)) {
    return Float(f);
  }
  if (llvm::isa<llvm::ConstantPointerNull>(v)) {
    return {"0", kPrimary};
  }
  if (llvm::isa<llvm::UndefValue>(v)) {  // undef and poison
    return {"0 /* undef */", kPrimary};
  }
  if (auto *ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
    switch (ce->getOpcode()) {
      case llvm::Instruction::IntToPtr:
      case llvm::Instruction::PtrToInt:
      case llvm::Instruction::BitCast:
      case llvm::Instruction::AddrSpaceCast:
        return Value(ce->getOperand(0));
      case llvm::Instruction::GetElementPtr: {
        llvm::APInt off(64, 0);
        auto *gep = llvm::cast<llvm::GEPOperator>(ce);
        if (gep->accumulateConstantOffset(DL, off)) {
          const Expr base = Value(gep->getPointerOperand());
          if (off.isZero()) {
            return base;
          }
          const int64_t s = off.getSExtValue();
          return s < 0 ? Bin(base, "-", {Hex(uint64_t(-s)), kPrimary}, kAdditive)
                       : Bin(base, "+", {Hex(uint64_t(s)), kPrimary}, kAdditive);
        }
        break;
      }
      default:
        break;
    }
  }
  return Unsupported(v);
}

Expr Printer::Helper(const std::string &name, unsigned w, std::vector<Expr> args) {
  const std::string fn = name + std::to_string(w);
  if (!helpers_needed.count(fn)) {
    helpers_needed.insert(fn);
    const std::string u = UType(w), s = SType(w), W = std::to_string(w);
    std::string body;
    if (name == "rotl" || name == "fshl") {
      body = "static inline " + u + " " + fn + "(" + u + " a, " + u + " b, " + u + " n) {\n"
             "    n %= " + W + "; return n ? (" + u + ")(a << n | b >> (" + W + " - n)) : a;\n}";
    } else if (name == "fshr") {
      body = "static inline " + u + " " + fn + "(" + u + " a, " + u + " b, " + u + " n) {\n"
             "    n %= " + W + "; return n ? (" + u + ")(a << (" + W + " - n) | b >> n) : b;\n}";
    } else if (name == "umin" || name == "umax") {
      body = "static inline " + u + " " + fn + "(" + u + " a, " + u + " b) { return a " +
             (name == "umin" ? "<" : ">") + " b ? a : b; }";
    } else if (name == "smin" || name == "smax") {
      body = "static inline " + u + " " + fn + "(" + u + " a, " + u + " b) { return (" + s +
             ")a " + (name == "smin" ? "<" : ">") + " (" + s + ")b ? a : b; }";
    } else if (name == "abs") {
      body = "static inline " + u + " " + fn + "(" + u + " a) { return (" + s +
             ")a < 0 ? (" + u + ")-a : a; }";
    } else {  // the overflow bits: uadd_ov, sadd_ov, usub_ov, ssub_ov, umul_ov, smul_ov
      const bool sgn = name[0] == 's';
      const std::string op = name.substr(1, 3), t = sgn ? s : u;
      body = "static inline bool " + fn + "(" + u + " a, " + u + " b) { " + t + " r; return __builtin_" +
             op + "_overflow((" + t + ")a, (" + t + ")b, &r); }";
    }
    helper_defs.push_back(body);
  }
  std::string s = fn + "(";
  for (size_t i = 0; i < args.size(); ++i) {
    s += (i ? ", " : "") + args[i].s;
  }
  return {s + ")", kPrimary};
}

Expr Printer::Intrinsic(const llvm::CallBase *c, const llvm::Function *f) {
  const auto id = f->getIntrinsicID();
  const unsigned w = Width(c->getType());
  auto arg = [&](unsigned n) {
    auto *k = llvm::dyn_cast<llvm::ConstantInt>(c->getArgOperand(n));
    if (n == 2 && k && k->getBitWidth() <= 64) {  // a funnel shift / rotate count
      return Expr{std::to_string(k->getZExtValue()), kPrimary};
    }
    return Value(c->getArgOperand(n));
  };
  switch (id) {
    case llvm::Intrinsic::scmp:  // Kraftwerk: three-way compares
    case llvm::Intrinsic::ucmp: {
      const bool sg = id == llvm::Intrinsic::scmp;
      const llvm::Value *a0 = c->getArgOperand(0), *a1 = c->getArgOperand(1);
      const std::string t = sg ? SType(Width(a0->getType())) : CType(a0->getType());
      const std::string x = "(" + t + ")" + Paren(Value(a0), kUnary);
      const std::string y = "(" + t + ")" + Paren(Value(a1), kUnary);
      return Cast(CType(c->getType()), {"(" + x + " > " + y + ") - (" + x + " < " + y + ")", kAdditive});
    }
    case llvm::Intrinsic::ctpop:
      return Cast(CType(c->getType()), {"__builtin_popcountll(" + arg(0).s + ")", kPrimary});
    case llvm::Intrinsic::bswap:
      if (w == 16 || w == 32 || w == 64) {
        return {"__builtin_bswap" + std::to_string(w) + "(" + arg(0).s + ")", kPrimary};
      }
      break;
    case llvm::Intrinsic::fshl:
      if (c->getArgOperand(0) == c->getArgOperand(1)) {
        return Helper("rotl", w, {arg(0), arg(1), arg(2)});
      }
      return Helper("fshl", w, {arg(0), arg(1), arg(2)});
    case llvm::Intrinsic::fshr:
      return Helper("fshr", w, {arg(0), arg(1), arg(2)});
    case llvm::Intrinsic::umin: return Helper("umin", w, {arg(0), arg(1)});
    case llvm::Intrinsic::umax: return Helper("umax", w, {arg(0), arg(1)});
    case llvm::Intrinsic::smin: return Helper("smin", w, {arg(0), arg(1)});
    case llvm::Intrinsic::smax: return Helper("smax", w, {arg(0), arg(1)});
    case llvm::Intrinsic::abs: return Helper("abs", w, {arg(0)});
    default:
      break;
  }
  if (IsFP(c->getType())) {  // the libm-like intrinsics: a builtin each
    const std::string f32 = c->getType()->isFloatTy()      ? "f"
                            : c->getType()->isX86_FP80Ty() ? "l"
                                                           : "";
    const char *fn = nullptr;
    switch (id) {
      case llvm::Intrinsic::fabs: fn = "fabs"; break;
      case llvm::Intrinsic::sqrt: fn = "sqrt"; break;
      case llvm::Intrinsic::floor: fn = "floor"; break;
      case llvm::Intrinsic::ceil: fn = "ceil"; break;
      case llvm::Intrinsic::trunc: fn = "trunc"; break;
      case llvm::Intrinsic::round: fn = "round"; break;
      case llvm::Intrinsic::rint: fn = "rint"; break;
      case llvm::Intrinsic::nearbyint: fn = "nearbyint"; break;
      case llvm::Intrinsic::minnum: fn = "fmin"; break;
      case llvm::Intrinsic::maxnum: fn = "fmax"; break;
      case llvm::Intrinsic::copysign: fn = "copysign"; break;
      case llvm::Intrinsic::fma: fn = "fma"; break;
      default: break;
    }
    if (fn) {
      std::string s = "__builtin_" + std::string(fn) + f32 + "(";
      for (unsigned k = 0; k < c->arg_size(); ++k) {
        s += (k ? ", " : "") + Value(c->getArgOperand(k)).s;
      }
      return {s + ")", kPrimary};
    }
  }
  return Unsupported(c);
}

Expr Printer::Compare(const llvm::ICmpInst *c, llvm::CmpInst::Predicate pred) {
  const llvm::Value *l = c->getOperand(0), *r = c->getOperand(1);
  if (!CType(l->getType()).size()) {
    return Unsupported(c);
  }
  switch (pred) {
    case llvm::CmpInst::ICMP_EQ: return Bin(Value(l), "==", Value(r), kEquality);
    case llvm::CmpInst::ICMP_NE: return Bin(Value(l), "!=", Value(r), kEquality);
    case llvm::CmpInst::ICMP_ULT: return Bin(Value(l), "<", Value(r), kRelational);
    case llvm::CmpInst::ICMP_ULE: return Bin(Value(l), "<=", Value(r), kRelational);
    case llvm::CmpInst::ICMP_UGT: return Bin(Value(l), ">", Value(r), kRelational);
    case llvm::CmpInst::ICMP_UGE: return Bin(Value(l), ">=", Value(r), kRelational);
    case llvm::CmpInst::ICMP_SLT: return Bin(Signed(l), "<", Signed(r), kRelational);
    case llvm::CmpInst::ICMP_SLE: return Bin(Signed(l), "<=", Signed(r), kRelational);
    case llvm::CmpInst::ICMP_SGT: return Bin(Signed(l), ">", Signed(r), kRelational);
    case llvm::CmpInst::ICMP_SGE: return Bin(Signed(l), ">=", Signed(r), kRelational);
    default: return Unsupported(c);
  }
}

// The condition, negated: a folded comparison flips its operator.
Expr Printer::Negate(const llvm::Value *cond) {
  if (auto *c = llvm::dyn_cast<llvm::ICmpInst>(cond); c && folded.count(c)) {
    return Compare(c, c->getInversePredicate());
  }
  return {"!" + Paren(Value(cond), kUnary), kUnary};
}

Expr Printer::Compute(const llvm::Instruction *i) {
  using llvm::Instruction;
  const unsigned w = Width(i->getType());
  if (i->getType()->isVectorTy() && !llvm::isa<llvm::LoadInst>(i) && !llvm::isa<llvm::FreezeInst>(i) &&
      !llvm::isa<llvm::SelectInst>(i) && !llvm::isa<llvm::PHINode>(i)) {
    return Vector(i);
  }
  if (auto *s = llvm::dyn_cast<llvm::SelectInst>(i); s && s->getCondition()->getType()->isVectorTy()) {
    return Unsupported(i);  // a lane-wise select
  }
  if (auto *e = llvm::dyn_cast<llvm::ExtractElementInst>(i)) {
    auto *idx = llvm::dyn_cast<llvm::ConstantInt>(e->getIndexOperand());
    if (!idx || !Width(e->getVectorOperandType())) {
      return Unsupported(i);
    }
    return LaneOf(e->getVectorOperand(), static_cast<unsigned>(idx->getZExtValue()));
  }
  if (auto *c = llvm::dyn_cast<llvm::FCmpInst>(i)) {
    return FCompare(c);
  }
  if (auto *u = llvm::dyn_cast<llvm::UnaryOperator>(i); u && u->getOpcode() == Instruction::FNeg) {
    return {"-" + Paren(Value(u->getOperand(0)), kUnary), kUnary};
  }
  if (auto *b = llvm::dyn_cast<llvm::BinaryOperator>(i); b && IsFP(i->getType())) {
    const Expr l = Value(b->getOperand(0)), r = Value(b->getOperand(1));
    switch (b->getOpcode()) {
      case Instruction::FAdd: return Bin(l, "+", r, kAdditive);
      case Instruction::FSub: return Bin(l, "-", r, kAdditive);
      case Instruction::FMul: return Bin(l, "*", r, kMultiplicative);
      case Instruction::FDiv: return Bin(l, "/", r, kMultiplicative);
      case Instruction::FRem:
        return {std::string(i->getType()->isFloatTy() ? "__builtin_fmodf(" : "__builtin_fmod(") + l.s + ", " + r.s +
                    ")",
                kPrimary};
      default: return Unsupported(i);
    }
  }
  if (auto *b = llvm::dyn_cast<llvm::BinaryOperator>(i)) {
    const llvm::Value *l = b->getOperand(0), *r = b->getOperand(1);
    auto rc = llvm::dyn_cast<llvm::ConstantInt>(r);
    // x + -8 reads better as x - 8 (and x - -8 as x + 8)
    const bool neg = rc && w <= 64 && w > 1 && rc->getValue().isNegative() &&
                     !rc->getValue().isMinSignedValue();
    // Kraftwerk: small constants of data arithmetic read best in decimal
    // (x * 10 - 48); offsets added to addresses stay hex.
    auto addressy = [&]() {
      for (const llvm::User *u : i->users())
        if (llvm::isa<llvm::IntToPtrInst>(u))
          return true;
      for (const llvm::Value *o : {l, r})
        if (llvm::isa<llvm::PtrToIntInst>(o) || o->getType()->isPointerTy() || StackOff(o) ||
            IntOff(o))
          return true;
      return false;
    };
    const bool data = b->getOpcode() == Instruction::Mul || b->getOpcode() == Instruction::UDiv ||
                      b->getOpcode() == Instruction::URem || b->getOpcode() == Instruction::SDiv ||
                      b->getOpcode() == Instruction::SRem ||
                      ((b->getOpcode() == Instruction::Add || b->getOpcode() == Instruction::Sub) &&
                       !addressy());
    auto dec = [&](uint64_t v) -> Expr {
      return data && v < 0x10000 ? Expr{std::to_string(v), kPrimary} : Expr{Hex(v), kPrimary};
    };
    auto absc = [&] { return dec(rc->getValue().abs().getZExtValue()); };
    auto Value = [&](const llvm::Value *v) -> Expr {
      if (auto *k = llvm::dyn_cast<llvm::ConstantInt>(v); k && data && k->getBitWidth() <= 64 && v == r)
        return dec(k->getZExtValue());
      return this->Value(v);
    };
    // a constant shift count reads best in decimal
    auto count = [&] {
      return rc && rc->getValue().getActiveBits() <= 64 ? Expr{std::to_string(rc->getZExtValue()), kPrimary}
                                                         : Value(r);
    };
    // narrow multiply / shift: compute in 32 bits (int promotion could overflow)
    auto wide = [&](const llvm::Value *v) {
      return w > 1 && w < 32 ? Cast("uint32_t", Value(v)) : Value(v);
    };
    switch (b->getOpcode()) {
      case Instruction::Add:
        return Narrow(i->getType(), neg ? Bin(Value(l), "-", absc(), kAdditive)
                                        : Bin(Value(l), "+", Value(r), kAdditive));
      case Instruction::Sub:
        return Narrow(i->getType(), neg ? Bin(Value(l), "+", absc(), kAdditive)
                                        : Bin(Value(l), "-", Value(r), kAdditive));
      case Instruction::Mul: return Narrow(i->getType(), Bin(wide(l), "*", Value(r), kMultiplicative));
      case Instruction::UDiv: return Narrow(i->getType(), Bin(Value(l), "/", Value(r), kMultiplicative));
      case Instruction::URem: return Narrow(i->getType(), Bin(Value(l), "%", Value(r), kMultiplicative));
      case Instruction::SDiv:
        return Cast(CType(i->getType()), Bin(Signed(l), "/", Signed(r), kMultiplicative));
      case Instruction::SRem:
        return Cast(CType(i->getType()), Bin(Signed(l), "%", Signed(r), kMultiplicative));
      case Instruction::Shl: return Narrow(i->getType(), Bin(wide(l), "<<", count(), kShift));
      case Instruction::LShr: return Narrow(i->getType(), Bin(Value(l), ">>", count(), kShift));
      case Instruction::AShr:
        return Cast(CType(i->getType()), Bin(Signed(l), ">>", count(), kShift));
      case Instruction::And: return Bin(Value(l), "&", Value(r), kBitAnd);
      case Instruction::Or: return Bin(Value(l), "|", Value(r), kBitOr);
      case Instruction::Xor:
        if (rc && rc->isAllOnesValue() && w > 1) {  // ~x
          return Narrow(i->getType(), {"~" + Paren(Value(l), kUnary), kUnary});
        }
        if (rc && rc->isOne() && w == 1) {
          return {"!" + Paren(Value(l), kUnary), kUnary};
        }
        return Bin(Value(l), "^", Value(r), kBitXor);
      default:
        return Unsupported(i);
    }
  }
  if (auto *c = llvm::dyn_cast<llvm::ICmpInst>(i)) {
    return Compare(c, c->getPredicate());
  }
  if (auto *s = llvm::dyn_cast<llvm::SelectInst>(i)) {
    if (!CType(i->getType()).size()) {
      return Unsupported(i);
    }
    return {Paren(Value(s->getCondition()), kLogOr) + " ? " + Paren(Value(s->getTrueValue()), kLogOr) +
                " : " + Paren(Value(s->getFalseValue()), kTernary),
            kTernary};
  }
  if (auto *c = llvm::dyn_cast<llvm::CastInst>(i)) {
    const llvm::Value *o = c->getOperand(0);
    const unsigned from = Width(o->getType());
    switch (c->getOpcode()) {
      case Instruction::ZExt: return Cast(CType(i->getType()), Value(o));
      case Instruction::SExt:
        computing = i;
        if (from == 1) {  // i1 -1 / 0
          return Cast(CType(i->getType()), {"-" + Paren(Cast(SType(w), Value(o)), kUnary), kUnary});
        }
        return Cast(CType(i->getType()), Signed(i));
      case Instruction::Trunc:
        if (w == 1) {
          return Cast("bool", Bin(Value(o), "&", {"1", kPrimary}, kBitAnd));
        }
        return Cast(CType(i->getType()), Value(o));
      case Instruction::PtrToInt:
        // Kraftwerk: a typed pointer parameter in integer arithmetic.
        if (TypedPointerArg(o))
          return Cast("uintptr_t", Value(o));
        return w == 64 ? Value(o) : Cast(CType(i->getType()), Value(o));
      case Instruction::IntToPtr:
        return w == 64 ? Value(o) : Cast(CType(i->getType()), Value(o));
      case Instruction::BitCast:
        if (from && from == w) {
          return Value(o);
        }
        if (IsFP(i->getType()) && from == i->getType()->getPrimitiveSizeInBits()) {
          return FromBits(i->getType(), Value(o));  // the bits as a double / float
        }
        if (IsFP(o->getType()) && w == o->getType()->getPrimitiveSizeInBits()) {
          return ToBits(o->getType(), Value(o));
        }
        return Unsupported(i);
      case Instruction::SIToFP:
        return Cast(CType(i->getType()), from == 1 ? Cast("int", Value(o)) : Signed(o));
      case Instruction::UIToFP:
      case Instruction::FPExt:
      case Instruction::FPTrunc:
        return Cast(CType(i->getType()), Value(o));
      case Instruction::FPToSI:
        return Cast(CType(i->getType()), Cast(SType(w), Value(o)));
      case Instruction::FPToUI:
        return Cast(CType(i->getType()), Value(o));
      default:
        return Unsupported(i);
    }
  }
  if (auto *a = llvm::dyn_cast<llvm::AtomicRMWInst>(i)) {
    const char *fn = nullptr;
    switch (a->getOperation()) {
      case llvm::AtomicRMWInst::Xchg: fn = "__atomic_exchange_n"; break;
      case llvm::AtomicRMWInst::Add: fn = "__atomic_fetch_add"; break;
      case llvm::AtomicRMWInst::Sub: fn = "__atomic_fetch_sub"; break;
      case llvm::AtomicRMWInst::And: fn = "__atomic_fetch_and"; break;
      case llvm::AtomicRMWInst::Or: fn = "__atomic_fetch_or"; break;
      case llvm::AtomicRMWInst::Xor: fn = "__atomic_fetch_xor"; break;
      case llvm::AtomicRMWInst::Nand: fn = "__atomic_fetch_nand"; break;
      default: return Unsupported(i);
    }
    return {std::string(fn) + "((" + CType(i->getType()) + " *)" + Paren(Address(a->getPointerOperand()), kUnary) +
                ", " + Value(a->getValOperand()).s + ", __ATOMIC_SEQ_CST)",
            kPrimary};
  }
  if (auto *f = llvm::dyn_cast<llvm::FreezeInst>(i)) {
    return Value(f->getOperand(0));
  }
  if (auto *l = llvm::dyn_cast<llvm::LoadInst>(i)) {
    if (IsPCPointer(l->getPointerOperand())) {  // remill's PC: the entry rip, or what was stored
      auto it = pc_store.find(l->getPointerOperand());
      if (it != pc_store.end()) {
        return Value(it->second);
      }
      reads_rip = true;
      return {"rip", kPrimary};
    }
    if (!CType(i->getType()).size()) {
      return Unsupported(i);
    }
    if (auto t = TableLoad(l)) {
      return *t;
    }
    return Deref(i->getType(), l->getPointerOperand());
  }
  if (auto *g = llvm::dyn_cast<llvm::GetElementPtrInst>(i)) {
    llvm::APInt off(64, 0);
    // Kraftwerk: byte offsets from a typed pointer parameter.
    const Expr base = TypedPointerArg(g->getPointerOperand())
                          ? Cast("uint8_t *", Value(g->getPointerOperand()))
                          : Value(g->getPointerOperand());
    if (g->accumulateConstantOffset(DL, off)) {
      if (off.isZero()) {
        return base;
      }
      const int64_t s = off.getSExtValue();
      return s < 0 ? Bin(base, "-", {Hex(uint64_t(-s)), kPrimary}, kAdditive)
                   : Bin(base, "+", {Hex(uint64_t(s)), kPrimary}, kAdditive);
    }
    if (g->getNumIndices() == 1) {  // base + index * element size
      const uint64_t size = DL.getTypeAllocSize(g->getSourceElementType());
      Expr idx = Value(g->getOperand(1));
      if (size != 1) {
        idx = Bin(idx, "*", {Hex(size), kPrimary}, kMultiplicative);
      }
      return Bin(base, "+", idx, kAdditive);
    }
    return Unsupported(i);
  }
  if (auto *c = llvm::dyn_cast<llvm::CallBase>(i)) {
    if (auto *f = Callee(c); f && f->isIntrinsic()) {
      return Intrinsic(c, f);
    }
    if (auto *f = Callee(c); f && f->getName().starts_with("__remill_undefined_")) {
      return {"0 /* undefined */", kPrimary};
    }
    return GenericCall(c);
  }
  if (auto *e = llvm::dyn_cast<llvm::ExtractValueInst>(i);
      e && IsState(e->getAggregateOperand()->getType()) && e->getNumIndices() == 1)
    return {Paren(Value(e->getAggregateOperand()), kPrimary) + "." + StateField(e->getIndices()[0]),
            kPrimary};
  if (auto *e = llvm::dyn_cast<llvm::ExtractValueInst>(i)) {
    if (auto *cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(e->getAggregateOperand());
        cx && e->getNumIndices() == 1 && cmpxchg_names.count(cx)) {  // {old value, success}
      return {e->getIndices()[0] == 0 ? cmpxchg_names[cx].first : cmpxchg_names[cx].second, kPrimary};
    }
    // {result, overflow} of an *.with.overflow intrinsic
    auto *c = llvm::dyn_cast<llvm::CallBase>(e->getAggregateOperand());
    auto *f = c ? Callee(c) : nullptr;
    if (f && e->getNumIndices() == 1) {
      const unsigned ow = Width(c->getArgOperand(0)->getType());
      const auto a = Value(c->getArgOperand(0)), b = Value(c->getArgOperand(1));
      struct Ov {
        llvm::Intrinsic::ID id;
        const char *helper, *op;
        int prec;
      };
      static const Ov ovs[] = {
          {llvm::Intrinsic::uadd_with_overflow, "uadd_ov", "+", kAdditive},
          {llvm::Intrinsic::sadd_with_overflow, "sadd_ov", "+", kAdditive},
          {llvm::Intrinsic::usub_with_overflow, "usub_ov", "-", kAdditive},
          {llvm::Intrinsic::ssub_with_overflow, "ssub_ov", "-", kAdditive},
          {llvm::Intrinsic::umul_with_overflow, "umul_ov", "*", kMultiplicative},
          {llvm::Intrinsic::smul_with_overflow, "smul_ov", "*", kMultiplicative}};
      for (const auto &o : ovs) {
        if (f->getIntrinsicID() != o.id) {
          continue;
        }
        if (e->getIndices()[0] == 0) {
          const Expr l = std::string(o.op) == "*" && ow < 32 ? Cast("uint32_t", a) : a;
          return Narrow(c->getArgOperand(0)->getType(), Bin(l, o.op, b, o.prec));
        }
        return Helper(o.helper, ow, {a, b});
      }
    }
    return Unsupported(i);
  }
  return Unsupported(i);
}

// Which values fold into their user: a single use in the same block, pure --
// or a load with no write to memory between it and where it is printed.
void Printer::DecideFolding() {
  std::map<const llvm::Instruction *, size_t> pos;
  size_t n = 0;
  for (auto &bb : F) {
    for (auto &i : bb) {
      pos[&i] = n++;
    }
  }
  auto pure = [&](const llvm::Instruction &i) {
    if (llvm::isa<llvm::LoadInst>(i)) {
      return true;  // checked below
    }
    if (auto *c = llvm::dyn_cast<llvm::CallBase>(&i)) {
      auto *f = Callee(c);
      return f && (f->isIntrinsic() || f->getName().starts_with("__remill_undefined_")) &&
             !i.mayHaveSideEffects();
    }
    return !i.mayHaveSideEffects() && !i.mayReadOrWriteMemory() && !llvm::isa<llvm::PHINode>(i) &&
           !i.isTerminator() && !llvm::isa<llvm::AllocaInst>(i);
  };
  // Kraftwerk: an induction variable's next value used by its phi is the
  // for's step, not a printed use.
  auto ivUse = [&](const llvm::User *u, const llvm::Instruction *v) {
    auto *phi = llvm::dyn_cast<llvm::PHINode>(u);
    const IV *iv = phi ? IVOf(phi) : nullptr;
    return iv && iv->next == v;
  };
  for (auto &bb : F) {
    for (auto &i : bb) {
      const llvm::User *only = nullptr;
      unsigned uses = 0;
      for (const llvm::User *u : i.users())
        if (!ivUse(u, &i)) {
          ++uses;
          only = u;
        }
      if (i.getType()->isVoidTy() || uses != 1 || !pure(i)) {
        continue;
      }
      if (auto *e = llvm::dyn_cast<llvm::ExtractValueInst>(&i); e && KeptCall(e->getAggregateOperand())) {
        continue;  // read from c right after the call, before anything overwrites it
      }
      auto *user = llvm::dyn_cast<llvm::Instruction>(only);
      // Kraftwerk: a pure value whose one use is the copy into a phi on its
      // own block's exit edge folds into that copy (printed at the end of
      // the block), unless memory is written after it in the block.
      if (auto *phi = llvm::dyn_cast_or_null<llvm::PHINode>(user);
          phi && !llvm::isa<llvm::LoadInst>(i) && phi->getBasicBlockIndex(&bb) >= 0 &&
          phi->getIncomingValueForBlock(&bb) == &i) {
        bool writes = false;
        for (const llvm::Instruction *j = i.getNextNode(); j && !j->isTerminator(); j = j->getNextNode())
          writes |= j->mayWriteToMemory();
        if (!writes) {
          folded.insert(&i);
          continue;
        }
      }
      if (!user || user->getParent() != &bb || llvm::isa<llvm::PHINode>(user)) {
        continue;
      }
      // a load from remill's PC is folded wherever it is (it reads the entry
      // rip or a stored value); an aggregate (overflow intrinsics) always folds
      folded.insert(&i);
    }
  }
  // keep folded expressions readable: a tree of more than 8 operations
  // (casts are free) is cut -- its root gets a local instead
  {
    std::map<const llvm::Instruction *, int> size;
    for (auto &bb : F) {
      for (auto &i : bb) {
        int s = llvm::isa<llvm::CastInst>(i) || llvm::isa<llvm::FreezeInst>(i) ? 0 : 1;
        for (auto &op : i.operands()) {
          if (auto *oi = llvm::dyn_cast<llvm::Instruction>(op.get()); oi && folded.count(oi)) {
            s += size[oi];
          }
        }
        if (s > 8 && folded.count(&i)) {
          folded.erase(&i);
        }
        size[&i] = folded.count(&i) ? s : 0;
      }
    }
  }
  // a no-op cast prints as its operand: fold it at every use, unless its
  // operand is itself folded (that would duplicate a computation or a read)
  for (auto &bb : F) {
    for (auto &i : bb) {
      const bool noop = llvm::isa<llvm::FreezeInst>(i) ||
                        ((llvm::isa<llvm::PtrToIntInst>(i) || llvm::isa<llvm::IntToPtrInst>(i)) &&
                         Width(i.getType()) == 64) ||
                        (llvm::isa<llvm::BitCastInst>(i) && Width(i.getType()) &&
                         Width(i.getType()) == Width(i.getOperand(0)->getType()));
      if (!noop) {
        continue;  // (and fence / unreachable have no operand 0)
      }
      auto *op = llvm::dyn_cast<llvm::Instruction>(i.getOperand(0));
      if (!i.hasOneUse() && !(op && folded.count(op))) {
        folded.insert(&i);
      }
    }
  }
  // un-fold a load whose value would be printed after a write to memory
  auto writes = [&](size_t from, size_t to) {
    for (auto &bb : F) {
      for (auto &i : bb) {
        const size_t p = pos[&i];
        if (p > from && p < to && i.mayWriteToMemory() && !IsFlatJump(&i)) {
          // the bookkeeping stores to %PC / %NEXT_PC are not printed
          if (auto *s = llvm::dyn_cast<llvm::StoreInst>(&i); s && IsPCPointer(s->getPointerOperand())) {
            continue;
          }
          return true;
        }
      }
    }
    return false;
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (auto &bb : F) {
      for (auto &i : bb) {
        if (!folded.count(&i) || !llvm::isa<llvm::LoadInst>(i)) {
          continue;
        }
        // where it is printed: the first unfolded user up the chain
        const llvm::Instruction *at = &i;
        while (folded.count(at)) {
          at = llvm::cast<llvm::Instruction>(*at->user_begin());
        }
        if (writes(pos[&i], pos[at])) {
          folded.erase(&i);
          changed = true;
        }
      }
    }
  }
}

// What is printed, and everything it needs: stores (but remill's bookkeeping
// to %PC / %NEXT_PC), the changed registers at the exit, the return value,
// and the effects that aren't plain values. A load from %PC needs the value
// last stored to it.
void Printer::DecideLiveness() {
  std::vector<const llvm::Value *> work;
  auto need = [&](const llvm::Value *v) { work.push_back(v); };
  holds.clear();  // (in program order, as Print goes)
  for (auto &bb : F) {
    for (auto &i : bb) {
      if (auto *kc = KeptCall(&i)) {
        need(&i);
        // typed: what goes into c is what it passes by; the arguments are its own
        const auto typed = TypedArgs(kc);
        const std::set<int> changed = typed ? Changed(kc) : std::set<int>{};
        std::set<int> args;
        for (const auto &a : typed ? *typed : std::vector<TypedArg>{}) {
          args.insert(a.reg < 0 ? static_cast<int>(remill::kFlatRSPIndex) : a.reg);
        }
        for (int r = 0; r < static_cast<int>(remill::kFlatNumRegs); ++r) {
          const unsigned an = remill::kFlatFirstRegArgNum + r;
          if (r != static_cast<int>(remill::kFlatRIPIndex) && an < kc->arg_size() &&
              !InCpu(kc->getArgOperand(an), r) && (!changed.count(r) || args.count(r))) {
            need(kc->getArgOperand(an));
          }
        }
        PassedBy(kc);
        continue;
      }
      if (auto *s = llvm::dyn_cast<llvm::StoreInst>(&i)) {
        if (!IsPCPointer(s->getPointerOperand()) && !DeadStore(s)) {
          need(&i);
        }
      } else if (IsFlatJump(&i)) {
        auto *c = llvm::cast<llvm::CallBase>(&i);
        for (int r = 0; r < static_cast<int>(remill::kFlatNumRegs); ++r) {
          const unsigned an = remill::kFlatFirstRegArgNum + r;
          if (r != static_cast<int>(remill::kFlatRIPIndex) && an < c->arg_size() &&
              !InCpu(c->getArgOperand(an), r)) {
            need(c->getArgOperand(an));  // (one already in c isn't printed)
          }
        }
      } else if (auto *rt = llvm::dyn_cast<llvm::ReturnInst>(&i)) {
        if (!flat && rt->getReturnValue()) {
          need(rt->getReturnValue());
        }
      } else if (auto *br = llvm::dyn_cast<llvm::BranchInst>(&i)) {
        if (br->isConditional()) {
          need(br->getCondition());
        }
      } else if (auto *sw = llvm::dyn_cast<llvm::SwitchInst>(&i)) {
        need(sw->getCondition());
      } else if (i.mayHaveSideEffects() && !llvm::isa<llvm::LoadInst>(i)) {
        need(&i);
      }
    }
  }
  while (!work.empty()) {
    auto *i = llvm::dyn_cast<llvm::Instruction>(work.back());
    work.pop_back();
    if (!i || !live.insert(i).second) {
      continue;
    }
    if (KeptCall(i)) {
      continue;  // its arguments: decided above, in order
    }
    if (auto *l = llvm::dyn_cast<llvm::LoadInst>(i); l && IsPCPointer(l->getPointerOperand())) {
      // the value last stored to that pointer before the load, if any
      const llvm::Value *stored = nullptr;
      for (auto &bb : F) {
        for (auto &j : bb) {
          if (&j == i) {
            goto found;
          }
          if (auto *s = llvm::dyn_cast<llvm::StoreInst>(&j); s && s->getPointerOperand() == l->getPointerOperand()) {
            stored = s->getValueOperand();
          }
        }
      }
    found:
      if (stored) {
        need(stored);
      }
      continue;
    }
    // Kraftwerk: an unresolved jump or a whole-state call prints only its
    // target, so only that is needed.
    if (auto *c = llvm::dyn_cast<llvm::CallBase>(i))
      if (const llvm::Function *f = Callee(c);
          f && c->arg_size() > 0 &&
          (f->getName() == "__kraftwerk_jump_indirect" ||
           f->getName().starts_with("__kraftwerk_call"))) {
        need(c->getArgOperand(0));
        continue;
      }
    for (auto &op : i->operands()) {
      need(op.get());
    }
  }
}

std::string Printer::Print() {
  flat = IsFlat();
  const bool multi = F.size() > 1;
  FindLocals();
  // Kraftwerk: loops and their induction variables before folding (the
  // back-edge use of an induction variable's next value is the for's step).
  llvm::DominatorTree DT(F);
  llvm::PostDominatorTree PDT(F);
  llvm::LoopInfo LI(DT);
  DecideLiveness();
  FindIVs(LI);
  DecideFolding();
  for (int r = 0; r < static_cast<int>(remill::kFlatNumRegs); ++r) {
    taken.insert(RegName(r));
  }
  if (!flat) {  // a plain function's parameters, before anything refers to them
    int k = 0;
    for (auto &a : F.args()) {
      names[&a] = a.hasName() ? NewName(&a) : "a" + std::to_string(k);
      ++k;
    }
  }
  // every printed value's name, up front: an edge may assign a phi of a later
  // block. In a function with several blocks they are declared at the top
  // (C99 has no declaration right after a label).
  std::map<std::string, std::vector<std::string>> decls;  // type -> names
  for (auto &bb : F) {
    for (auto &i : bb) {
      if (folded.count(&i) || !live.count(&i) || i.getType()->isVoidTy()) {
        continue;
      }
      if (auto *cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&i)) {
        const std::string base = NewName(&i);
        cmpxchg_names[cx] = {base + "_old", base + "_ok"};
        decls[CType(cx->getCompareOperand()->getType())].push_back(base + "_old");
        decls["bool"].push_back(base + "_ok");
        continue;
      }
      if (i.getType()->isStructTy() && !IsState(i.getType())) {
        continue;  // read through extractvalue (folded)
      }
      if (IsState(i.getType()))
        uses_state = true;
      if (auto *al = llvm::dyn_cast<llvm::AllocaInst>(&i)) {  // Kraftwerk: the own stack
        names[&i] = NewName(&i);
        uint64_t size = DL.getTypeAllocSize(al->getAllocatedType()).getFixedValue();
        alloca_decls.push_back("uint8_t " + names[&i] + "[" + std::to_string(size) + "];");
        continue;
      }
      if (StructName(&i))
        continue;  // printed by name
      if (!names.count(&i))  // (induction variables are named already)
        names[&i] = NewName(&i);
      const std::string t = CType(i.getType());
      decls[t.empty() ? "UNSUPPORTED_TYPE" : t].push_back(names[&i]);
    }
  }
  std::map<const llvm::BasicBlock *, std::string> label;
  {
    int n = 0;
    for (auto &bb : F) {
      if (&bb != &F.front()) {
        label[&bb] = "bb" + std::to_string(++n);
      }
    }
  }
  holds.clear();
  std::ostringstream body;
  std::string indent;  // Kraftwerk: nesting of the structured statements
  bool last_jump = false;  // the last statement does not fall through
  // Removes the last printed line if it is `text` at the current nesting
  // (a continue at the end of a loop body).
  auto dropTrailing = [&](const std::string &text) {
    std::string b = body.str();
    if (b.empty() || b.back() != '\n')
      return;
    size_t start = b.rfind('\n', b.size() - 2);
    start = start == std::string::npos ? 0 : start + 1;
    llvm::StringRef line(b.data() + start, b.size() - 1 - start);
    size_t mark = line.find('\x02');
    llvm::StringRef rest = mark == llvm::StringRef::npos ? line : line.substr(mark + 1);
    if (rest.trim() != text)
      return;
    b.resize(start);
    body.str(b);
    body.seekp(0, std::ios_base::end);
  };
  std::set<std::string> jumped;  // labels a goto / case refers to
  // Kraftwerk: each line starts with the address of its instruction
  // ("\x01ADDR\x02"), taken out again by printPseudoC.
  auto stmt = [&](const std::string &s) {
    uint64_t at = 0;
    if (current)
      if (const llvm::DebugLoc &dl = current->getDebugLoc(); dl && dl.getLine())
        at = base + dl.getLine() - 1;
    body << "\x01" << at << "\x02" << "    " << indent << s << "\n";
    llvm::StringRef t(s);
    last_jump = t.starts_with("goto ") || t.starts_with("return") || t == "continue;" ||
                t == "break;" || t.starts_with("__builtin_unreachable") || t.starts_with("__builtin_trap");
  };
  // define (one block) or assign (several) a printed value
  auto define = [&](const llvm::Instruction *i, const std::string &name, const std::string &expr) {
    const std::string t = CType(i->getType());
    if (multi) {
      stmt(name + " = " + expr + ";");
    } else {
      stmt((t.empty() ? "UNSUPPORTED_TYPE" : t) + " " + name + " = " + expr + ";");
    }
    if (t.empty()) {
      ++unsupported;
    }
  };
  // the phi assignments on the edge from -> to (through temporaries when one
  // incoming value is itself a phi of `to`: the copies are parallel)
  auto edge = [&](const llvm::BasicBlock *from, const llvm::BasicBlock *to) {
    std::vector<std::pair<const llvm::PHINode *, const llvm::Value *>> copies;
    bool clash = false;
    for (auto &phi : to->phis()) {
      if (!live.count(&phi)) {
        continue;
      }
      if (IVOf(&phi)) {
        continue;  // Kraftwerk: the for's init / step
      }
      const llvm::Value *v = phi.getIncomingValueForBlock(from);
      if (v == &phi) {
        continue;  // p = p
      }
      copies.push_back({&phi, v});
    }
    // Kraftwerk: the copies are parallel; print them in an order where no
    // copy overwrites a variable a later one still reads (the phis of `to`
    // a source reads, directly or inside a folded expression). Only a cycle
    // (a swap) needs temporaries.
    auto reads = [&](const llvm::Value *v) {
      std::set<const llvm::PHINode *> r;
      std::vector<const llvm::Value *> work{v};
      std::set<const llvm::Value *> seen;
      while (!work.empty()) {
        const llvm::Value *x = work.back();
        work.pop_back();
        if (!seen.insert(x).second)
          continue;
        if (auto *p = llvm::dyn_cast<llvm::PHINode>(x); p && p->getParent() == to)
          r.insert(p);
        else if (auto *i = llvm::dyn_cast<llvm::Instruction>(x); i && folded.count(i))
          for (const llvm::Value *op : i->operands())
            work.push_back(op);
      }
      return r;
    };
    std::vector<std::string> out;
    {
      std::vector<std::pair<const llvm::PHINode *, std::set<const llvm::PHINode *>>> pending;
      for (auto &[phi, v] : copies)
        pending.push_back({phi, reads(v)});
      std::vector<size_t> order;
      std::vector<bool> done(copies.size(), false);
      for (size_t round = 0; round < copies.size(); ++round) {
        bool found = false;
        for (size_t c = 0; c < copies.size() && !found; ++c) {
          if (done[c])
            continue;
          bool readLater = false;
          for (size_t d = 0; d < copies.size(); ++d)
            if (d != c && !done[d] && pending[d].second.count(copies[c].first))
              readLater = true;
          if (!readLater) {
            done[c] = true;
            order.push_back(c);
            found = true;
          }
        }
        if (!found)
          break;  // a cycle
      }
      clash = order.size() != copies.size();
      if (!clash) {
        for (size_t c : order)
          out.push_back(names[copies[c].first] + " = " + Value(copies[c].second).s + ";");
        return out;
      }
    }
    std::string a = "{ ", b;
    int k = 0;
    for (auto &[phi, v] : copies) {
      const std::string tmp = "phi_" + std::to_string(k++);
      a += CType(phi->getType()) + " " + tmp + " = " + Value(v).s + "; ";
      b += names[phi] + " = " + tmp + "; ";
    }
    out.push_back(a + b + "}");
    return out;
  };
  auto jump = [&](const llvm::BasicBlock *from, const llvm::BasicBlock *to, const llvm::BasicBlock *next,
                  const std::string &indent) {
    for (auto &c : edge(from, to)) {
      stmt(indent + c);
    }
    if (to != next) {
      stmt(indent + "goto " + label[to] + ";");
      jumped.insert(label[to]);
    }
  };

  // Kraftwerk: a block's statements (its branch or switch is printed by
  // the structurer below).
  auto emitBlock = [&](const llvm::BasicBlock &bb) {
    for (auto &i : bb) {
      current = &i;
      if (folded.count(&i) || llvm::isa<llvm::PHINode>(i) || llvm::isa<llvm::AllocaInst>(i) ||
          StructName(&i)) {
        continue;
      }
      if (auto *e = llvm::dyn_cast<llvm::ExtractValueInst>(&i); e && KeptCall(e->getAggregateOperand())) {
        continue;  // printed with its call
      }
      if (auto *kc = KeptCall(&i)) {  // registers into c, the call, the results used out of c
        // typed: only the registers it passes by go into c (the others it
        // changed: its arguments, and what it clobbers)
        const auto typed = TypedArgs(kc);
        const std::set<int> changed = typed ? Changed(kc) : std::set<int>{};
        std::set<int> stored;
        for (int r = 0; r < static_cast<int>(remill::kFlatNumRegs); ++r) {
          const unsigned an = remill::kFlatFirstRegArgNum + r;
          if (r == static_cast<int>(remill::kFlatRIPIndex) || an >= kc->arg_size() ||
              InCpu(kc->getArgOperand(an), r) || changed.count(r)) {
            continue;
          }
          regs_written.insert(r);
          stored.insert(r);
          stmt("c->" + RegName(r) + " = " + Value(kc->getArgOperand(an)).s + ";");
        }
        const llvm::Function *f = Callee(kc);
        std::string at = Attr(kc, "sice.target");
        if (at.empty()) {  // (older SICE: on the declaration)
          at = f->getFnAttribute("sice.call").getValueAsString().str();
        }
        if (at.empty()) {
          at = "0";
        }
        if (typed) {
          const std::string ret = Attr(kc, "sice.ret");
          const Expr call = TypedCall(kc, *typed, stored);
          const std::string note = at == "0" || at == "0x0" ? "" : "  // call " + at;
          if (const std::string h = Attr(kc, "sice.header"); !h.empty()) {
            c_headers.insert(h);
          } else if (const std::string d = Attr(kc, "sice.decl"); !d.empty()) {
            c_decls.insert(d + ";");
          }
          if (ret == "void" || ret.empty()) {
            stmt(call.s + ";" + note);
          } else if (ret == "double" || ret == "float") {
            const int x0 = RegByName("xmm0");
            regs_written.insert(x0);
            stmt("c->xmm0 = " + ToBits(ret == "double" ? llvm::Type::getDoubleTy(F.getContext())
                                                       : llvm::Type::getFloatTy(F.getContext()), call).s + ";" + note);
          } else {
            regs_written.insert(0);
            stmt("c->rax = " + (ret.back() == '*' ? Cast("uint64_t", call).s : call.s) + ";" + note);
          }
        } else {
          const std::string name = f->getName().str();
          kept_calls.insert(name);
          stmt(name + "(c, " + at + ");");
        }
        PassedBy(kc);
        std::map<unsigned, const llvm::ExtractValueInst *> results;
        for (auto *u : kc->users()) {
          if (auto *e = llvm::dyn_cast<llvm::ExtractValueInst>(u); e && live.count(e) && e->getNumIndices() == 1) {
            results[e->getIndices()[0]] = e;
          }
        }
        for (auto &[r, e] : results) {
          regs_written.insert(static_cast<int>(r));  // a field of struct cpu
          define(e, names[e], "c->" + RegName(static_cast<int>(r)));
        }
        continue;
      }
      if (auto *s = llvm::dyn_cast<llvm::StoreInst>(&i); s && DeadStore(s)) {
        continue;  // Kraftwerk: a local nothing reads
      }
      if (auto *s = llvm::dyn_cast<llvm::StoreInst>(&i)) {
        if (IsPCPointer(s->getPointerOperand())) {  // remill's bookkeeping: not printed
          pc_store[s->getPointerOperand()] = s->getValueOperand();
          continue;
        }
        const Expr v = Value(s->getValueOperand());
        stmt(Deref(s->getValueOperand()->getType(), s->getPointerOperand()).s + " = " + v.s + ";");
        continue;
      }
      if (IsFlatJump(&i)) {  // the exit: the registers that changed
        auto *c = llvm::cast<llvm::CallBase>(&i);
        for (int r = 0; r < static_cast<int>(remill::kFlatNumRegs); ++r) {
          if (r == static_cast<int>(remill::kFlatRIPIndex)) {
            continue;  // remill's synthetic next pc, not the real one
          }
          const unsigned an = remill::kFlatFirstRegArgNum + r;
          if (an >= c->arg_size()) {
            break;
          }
          const llvm::Value *v = c->getArgOperand(an);
          if (InCpu(v, r)) {
            continue;  // unchanged, or already there (a kept call's result)
          }
          regs_written.insert(r);
          stmt("c->" + RegName(r) + " = " + Value(v).s + ";");
        }
        if (multi) {
          stmt("return;");
        }
        continue;
      }
      if (auto *rt = llvm::dyn_cast<llvm::ReturnInst>(&i)) {
        if (!flat && rt->getReturnValue()) {
          stmt("return " + Value(rt->getReturnValue()).s + ";");
        } else if (multi && !flat) {
          stmt("return;");
        }
        continue;
      }
      if (llvm::isa<llvm::BranchInst>(i) || llvm::isa<llvm::SwitchInst>(i)) {
        continue;  // the structurer's
      }
      if (llvm::isa<llvm::UnreachableInst>(i)) {
        stmt("__builtin_unreachable();");
        continue;
      }
      if (llvm::isa<llvm::FenceInst>(i)) {
        stmt("__atomic_thread_fence(__ATOMIC_SEQ_CST);");
        continue;
      }
      if (auto *cx = llvm::dyn_cast<llvm::AtomicCmpXchgInst>(&i)) {
        // *expected = old (C's builtin writes the current value back on failure)
        const auto &[old, ok] = cmpxchg_names[cx];
        const std::string t = CType(cx->getCompareOperand()->getType());
        const std::string call = "__atomic_compare_exchange_n((" + t + " *)" +
                                 Paren(Address(cx->getPointerOperand()), kUnary) + ", &" + old + ", " +
                                 Value(cx->getNewValOperand()).s + ", 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);";
        if (multi) {
          stmt(old + " = " + Value(cx->getCompareOperand()).s + ";");
          stmt(ok + " = " + call);
        } else {
          stmt(t + " " + old + " = " + Value(cx->getCompareOperand()).s + ";");
          stmt("bool " + ok + " = " + call);
        }
        continue;
      }
      if (i.getType()->isVoidTy()) {
        auto *c = llvm::dyn_cast<llvm::CallBase>(&i);
        auto *f = c ? Callee(c) : nullptr;
        if (f && (f->getIntrinsicID() == llvm::Intrinsic::trap || f->getIntrinsicID() == llvm::Intrinsic::ubsantrap)) {
          stmt("__builtin_trap();");  // e.g. #DE: remill's __remill_error, defined as a trap
          continue;
        }
        if (auto *ms = llvm::dyn_cast<llvm::MemSetInst>(&i)) {  // opt merges adjacent stores into these
          stmt("__builtin_memset((void *)" + Paren(Address(ms->getDest()), kUnary) + ", " +
               Value(ms->getValue()).s + ", " + Value(ms->getLength()).s + ");");
          continue;
        }
        if (auto *mt = llvm::dyn_cast<llvm::MemTransferInst>(&i)) {
          const char *fn = llvm::isa<llvm::MemMoveInst>(mt) ? "__builtin_memmove" : "__builtin_memcpy";
          stmt(std::string(fn) + "((void *)" + Paren(Address(mt->getDest()), kUnary) + ", (const void *)" +
               Paren(Address(mt->getSource()), kUnary) + ", " + Value(mt->getLength()).s + ");");
          continue;
        }
        if (f && f->isIntrinsic()) {
          switch (f->getIntrinsicID()) {
            case llvm::Intrinsic::assume:
            case llvm::Intrinsic::lifetime_start:
            case llvm::Intrinsic::lifetime_end:
            case llvm::Intrinsic::dbg_declare:
            case llvm::Intrinsic::dbg_value:
            case llvm::Intrinsic::dbg_assign:
            case llvm::Intrinsic::dbg_label:
            case llvm::Intrinsic::experimental_noalias_scope_decl:
            case llvm::Intrinsic::donothing:
            case llvm::Intrinsic::sideeffect:
            case llvm::Intrinsic::pseudoprobe: continue;  // no effect on the state
            default: break;  // anything else must not vanish
          }
        }
        if (c && !(f && f->isIntrinsic())) {  // Kraftwerk: a call of a function
          stmt(GenericCall(c).s + ";");
          continue;
        }
        stmt(Unsupported(&i).s + ";");
        continue;
      }
      if (!live.count(&i) || (i.getType()->isStructTy() && !IsState(i.getType()))) {
        continue;  // dead, or feeding only remill's bookkeeping; aggregates via extractvalue
      }
      if (i.use_empty()) {  // kept for its effect (an atomic)
        stmt(Compute(&i).s + ";");
        continue;
      }
      define(&i, names[&i], Compute(&i).s);
    }
  };

  // Kraftwerk: structured control flow. Natural loops become for (;;)
  // (back edges continue, the exit breaks), conditional branches if/else
  // joining at the immediate post-dominator, switches cases joining there;
  // what does not fit (several loop exits, irreducible flow) keeps a goto
  // to a labeled block printed afterwards.
  std::set<const llvm::BasicBlock *> emitted;
  std::vector<const llvm::BasicBlock *> pending;
  struct LoopCtx {
    const llvm::BasicBlock *header, *exit;
    int switches; // inside a switch, break leaves the switch: goto the exit
    const llvm::BasicBlock *doLatch = nullptr;  // do { } while: its test
    mutable std::string doCond;
  };
  auto join_of = [&](const llvm::BasicBlock *bb) -> const llvm::BasicBlock * {
    auto *n = PDT.getNode(bb);
    return n && n->getIDom() ? n->getIDom()->getBlock() : nullptr;
  };
  std::map<const llvm::BasicBlock *, unsigned> rpo;
  for (const llvm::BasicBlock *b : llvm::ReversePostOrderTraversal<const llvm::Function *>(&F))
    rpo.emplace(b, unsigned(rpo.size()));
  // Where the sides of a branch in `bb` meet again, as C sees it: post-
  // dominance on the blocks `bb` dominates (inside the current loop), where
  // a back edge goes to a "continue" sink, an edge out of the region falls
  // through to the outer join ("out"), and a side that returns or leaves
  // the loop constrains nothing. Result: a block, `out` (nullptr, outer
  // join), or nullptr with *none set (the sides never meet).
  enum JoinKind { kBlock, kOut, kNone };
  auto localJoin = [&](const llvm::BasicBlock *bb, const llvm::Loop *L,
                       const llvm::BasicBlock *&join) -> JoinKind {
    std::vector<const llvm::BasicBlock *> nodes;
    std::map<const llvm::BasicBlock *, unsigned> idx;
    for (auto &[b, k] : rpo)
      if (b != bb && DT.dominates(bb, b) && (!L || (L->contains(b) && b != L->getHeader())))
        nodes.push_back(b);
    if (nodes.size() > 4000) {  // big: the whole function's post-dominators
      join = join_of(bb);
      return join ? kBlock : kNone;
    }
    std::sort(nodes.begin(), nodes.end(),
              [&](auto *a, auto *b) { return rpo[a] < rpo[b]; });
    for (unsigned k = 0; k < nodes.size(); ++k)
      idx[nodes[k]] = k;
    const unsigned C = nodes.size(), OUT = C + 1, U = C + 2, EXIT = C + 3, N = C + 4;
    llvm::BitVector all(N, true);
    std::vector<llvm::BitVector> pd(nodes.size(), all);
    auto valueOf = [&](const llvm::BasicBlock *s) -> llvm::BitVector {
      if (L && s == L->getHeader()) {
        llvm::BitVector v(N);
        v.set(C);
        return v;
      }
      if (L && !L->contains(s))
        return all;  // leaves the loop (break): no constraint
      auto it = idx.find(s);
      if (it == idx.end()) {
        llvm::BitVector v(N);
        v.set(OUT);
        return v;
      }
      return pd[it->second];
    };
    for (bool changed = true; changed;) {
      changed = false;
      for (unsigned k = nodes.size(); k-- > 0;) {
        llvm::BitVector v = all;
        for (const llvm::BasicBlock *s : llvm::successors(nodes[k]))
          v &= valueOf(s);
        if (llvm::succ_empty(nodes[k])) {  // a return: the exit, a real sink
          v.reset();
          v.set(EXIT);
        }
        v.set(k);
        if (v != pd[k]) {
          pd[k] = std::move(v);
          changed = true;
        }
      }
    }
    llvm::BitVector j = all;
    for (const llvm::BasicBlock *s : llvm::successors(bb))
      j &= valueOf(s);
    if (j.test(U))
      return kNone;  // no side falls through
    for (unsigned k = 0; k < C; ++k)
      if (j.test(k)) {
        join = nodes[k];
        return kBlock;
      }
    return j.test(OUT) ? kOut : kNone;
  };
  auto gotoBlock = [&](const llvm::BasicBlock *to) {
    stmt("goto " + label[to] + ";");
    jumped.insert(label[to]);
    if (!emitted.count(to))
      pending.push_back(to);
  };
  // Can `to` be printed right here, reached from `from`? (its only entry, or
  // the entry of a loop it heads)
  auto inlinable = [&](const llvm::BasicBlock *from, const llvm::BasicBlock *to) {
    if (emitted.count(to))
      return false;
    if (to->getUniquePredecessor() == from)
      return true;
    if (const llvm::Loop *L = LI.getLoopFor(to); L && L->getHeader() == to) {
      for (const llvm::BasicBlock *p : llvm::predecessors(to))
        if (!L->contains(p) && p != from)
          return false;
      return !L->contains(from);
    }
    return false;
  };
  std::function<void(const llvm::BasicBlock *, const llvm::BasicBlock *, const LoopCtx *)> region;
  // A small shared tail (at most 3 statements, then straight on): printed
  // again on each path instead of a goto (one path runs per execution).
  auto duplicable = [&](const llvm::BasicBlock *bb) {
    const llvm::Instruction *term = bb->getTerminator();
    auto *br = llvm::dyn_cast<llvm::BranchInst>(term);
    bool exits = llvm::isa<llvm::ReturnInst>(term) || llvm::isa<llvm::UnreachableInst>(term);
    if ((!exits && (!br || !br->isUnconditional())) || LI.isLoopHeader(bb))
      return false;
    unsigned n = 0;
    for (auto &i : *bb)
      if (!i.isTerminator() && !folded.count(&i) && !llvm::isa<llvm::PHINode>(i) &&
          (live.count(&i) || i.mayHaveSideEffects()))
        ++n;
    return n <= 3;
  };
  int dupDepth = 0;
  // The edge from -> to: phi copies, then continue / break / nothing (the
  // join follows) / the block itself / a goto.
  std::function<void(const llvm::BasicBlock *, const llvm::BasicBlock *,
                     const llvm::BasicBlock *, const LoopCtx *)>
      transfer_again;
  auto transfer = [&](const llvm::BasicBlock *from, const llvm::BasicBlock *to,
                      const llvm::BasicBlock *follow, const LoopCtx *loop) {
    for (auto &c : edge(from, to))
      stmt(c);
    if (loop && to == loop->header) {
      stmt("continue;");
    } else if (loop && to == loop->exit) {
      if (loop->switches)
        gotoBlock(to);
      else
        stmt("break;");
    } else if (to == follow) {
      // falls through to the join
    } else if (inlinable(from, to)) {
      region(to, follow, loop);
    } else if (dupDepth < 4 && duplicable(to)) {
      ++dupDepth;
      emitBlock(*to);  // (a return or unreachable is printed with it)
      current = to->getTerminator();
      if (to->getTerminator()->getNumSuccessors() == 1)
        transfer_again(to, to->getTerminator()->getSuccessor(0), follow, loop);
      --dupDepth;
    } else {
      gotoBlock(to);
    }
  };
  transfer_again = transfer;
  // Prints nothing of its own (only folded values and phis)?
  auto silent = [&](const llvm::BasicBlock *bb) {
    for (auto &i : *bb)
      if (!i.isTerminator() && !folded.count(&i) && !llvm::isa<llvm::PHINode>(i) &&
          (live.count(&i) || i.mayHaveSideEffects()))
        return false;
    return true;
  };
  // One block and its terminator; returns the block to continue with.
  auto node = [&](const llvm::BasicBlock *bb, const llvm::BasicBlock *follow,
                  const LoopCtx *loop) -> const llvm::BasicBlock * {
    emitted.insert(bb);
    if (bb != &F.front())
      body << label[bb] << ":\n";
    emitBlock(*bb);
    const llvm::Instruction *term = bb->getTerminator();
    current = term;
    // The join of a branch, inside the current loop and region.
    auto joinFor = [&](const llvm::BasicBlock *b) -> const llvm::BasicBlock * {
      const llvm::Loop *L = loop && loop->header ? LI.getLoopFor(loop->header) : nullptr;
      const llvm::BasicBlock *j = nullptr;
      JoinKind jk = localJoin(b, L, j);
      if (jk != kBlock || emitted.count(j))
        j = nullptr;
      return j ? j : follow;
    };
    if (auto *br = llvm::dyn_cast<llvm::BranchInst>(term); br && loop && bb == loop->doLatch) {
      // do { } while (c): the back-edge copies, then the loop's test.
      for (auto &c : edge(bb, loop->header))
        stmt(c);
      loop->doCond = (br->getSuccessor(0) == loop->header ? Value(br->getCondition())
                                                          : Negate(br->getCondition())).s;
      return nullptr;
    }
    if (auto *br = llvm::dyn_cast<llvm::BranchInst>(term)) {
      if (br->isUnconditional()) {
        const llvm::BasicBlock *to = br->getSuccessor(0);
        if (to != follow && !(loop && (to == loop->header || to == loop->exit)) &&
            inlinable(bb, to) && edge(bb, to).empty())
          return to;  // straight on, no recursion
        transfer(bb, to, follow, loop);
        return nullptr;
      }
      const llvm::BasicBlock *t = br->getSuccessor(0), *f = br->getSuccessor(1);
      Expr cond = Value(br->getCondition());
      // Short-circuit conditions: a side that only tests (nothing printed,
      // no other entry) and shares a target with the other side merges
      // into this test: c1 || c2 (false side tests on), c1 && c2 (true
      // side tests on). Only where the merged edges carry no phi copies.
      // Each side's target and the block it is reached from (a merged test).
      const llvm::BasicBlock *tFrom = bb, *fFrom = bb;
      for (bool merged = true; merged;) {
        merged = false;
        for (int sideIdx = 0; sideIdx < 2 && !merged; ++sideIdx) {
          const llvm::BasicBlock *x = sideIdx ? t : f;  // the block testing on
          const llvm::BasicBlock *xFrom = sideIdx ? tFrom : fFrom;
          const llvm::BasicBlock *other = sideIdx ? f : t;
          const llvm::BasicBlock *otherFrom = sideIdx ? fFrom : tFrom;
          auto *xb = llvm::dyn_cast<llvm::BranchInst>(x->getTerminator());
          if (!xb || !xb->isConditional() || x->getUniquePredecessor() != xFrom ||
              emitted.count(x) || !silent(x) || LI.isLoopHeader(x) || !x->phis().empty() ||
              (loop && x == loop->header))
            continue;
          for (int k = 0; k < 2; ++k) {
            if (xb->getSuccessor(k) != other)
              continue;
            const llvm::BasicBlock *rest = xb->getSuccessor(1 - k);
            if (!edge(otherFrom, other).empty() || !edge(x, other).empty())
              break;
            Expr xc = k == (sideIdx ? 1 : 0) ? Value(xb->getCondition()) : Negate(xb->getCondition());
            emitted.insert(x);
            if (!sideIdx) {  // f tests on: (cond || xc) -> t, else rest
              cond = Bin(cond, "||", xc, kLogOr);
              f = rest;
              fFrom = x;
            } else {         // t tests on: (cond && xc) -> rest, else f
              cond = Bin(cond, "&&", xc, kLogAnd);
              t = rest;
              tFrom = x;
            }
            merged = true;
            break;
          }
        }
      }
      const llvm::BasicBlock *j = joinFor(bb);
      auto fromOf = [&](const llvm::BasicBlock *to) { return to == t ? tFrom : fFrom; };
      auto side = [&](const llvm::BasicBlock *to) {
        indent += "    ";
        transfer(fromOf(to), to, j, loop);
        indent.resize(indent.size() - 4);
      };
      auto emptySide = [&](const llvm::BasicBlock *to) {
        return to == j && edge(fromOf(to), to).empty();
      };
      if (emptySide(t) && !emptySide(f)) {  // if (!c) { f }
        std::swap(t, f);
        std::swap(tFrom, fFrom);
        cond = tFrom == bb && fFrom == bb ? Negate(br->getCondition())
                                          : Expr{"!" + Paren(cond, kUnary), kUnary};
      }
      stmt("if (" + cond.s + ") {");
      side(t);
      if (!emptySide(f)) {
        if (last_jump) {  // no else after return / continue / break / goto
          stmt("}");
          transfer(fromOf(f), f, j, loop);
          return j != follow ? j : nullptr;
        }
        stmt("} else {");
        side(f);
      }
      stmt("}");
      return j != follow ? j : nullptr;
    }
    if (auto *sw = llvm::dyn_cast<llvm::SwitchInst>(term)) {
      const llvm::BasicBlock *j = joinFor(bb);
      LoopCtx inner = loop ? LoopCtx{loop->header, loop->exit, loop->switches + 1}
                           : LoopCtx{nullptr, nullptr, 1};
      stmt("switch (" + Value(sw->getCondition()).s + ") {");
      std::map<const llvm::BasicBlock *, std::vector<std::string>> cases;
      std::vector<const llvm::BasicBlock *> order;
      for (auto &cs : sw->cases()) {
        if (!cases.count(cs.getCaseSuccessor()))
          order.push_back(cs.getCaseSuccessor());
        cases[cs.getCaseSuccessor()].push_back(Constant(cs.getCaseValue()).s);
      }
      auto arm = [&](const llvm::BasicBlock *to) {
        indent += "    ";
        transfer(bb, to, j, &inner);
        if (!last_jump)
          stmt("break;");
        indent.resize(indent.size() - 4);
      };
      for (const llvm::BasicBlock *to : order) {
        if (to == sw->getDefaultDest())
          continue;
        for (const std::string &k : cases[to])
          stmt("case " + k + ":");
        arm(to);
      }
      stmt("default:");
      arm(sw->getDefaultDest());
      stmt("}");
      return j != follow ? j : nullptr;
    }
    return nullptr;  // return, unreachable
  };
  // A do { } while loop's exit copies, printed after it (the back-edge
  // copies ran before the test): a value the back-edge copies overwrite is
  // read from the header variable it was copied to (t1 = t2: old t2 is t1);
  // nullopt if one is lost.
  auto doExitCopies = [&](const llvm::BasicBlock *latch, const llvm::BasicBlock *exit,
                          const llvm::BasicBlock *H) -> std::optional<std::vector<std::string>> {
    std::map<const llvm::Value *, const llvm::PHINode *> assigned, keptIn;
    for (const llvm::PHINode &P : H->phis()) {
      if (!live.count(&P) || IVOf(&P))
        continue;
      const llvm::Value *in = P.getIncomingValueForBlock(latch);
      if (in != &P)
        assigned[&P] = &P;
      keptIn[in] = &P;  // after the copies, `in` is P
    }
    std::vector<std::string> out;
    for (const llvm::PHINode &E : exit->phis()) {
      if (!live.count(&E))
        continue;
      int idx = E.getBasicBlockIndex(latch);
      if (idx < 0)
        continue;
      const llvm::Value *v = E.getIncomingValue(unsigned(idx));
      if (assigned.count(v)) {
        auto it = keptIn.find(v);
        if (it == keptIn.end())
          return std::nullopt;  // the old value is gone
        out.push_back(names[&E] + " = " + names[it->second] + ";");
        continue;
      }
      // a folded expression over overwritten variables would read new values
      std::vector<const llvm::Value *> work{v};
      std::set<const llvm::Value *> seen;
      while (!work.empty()) {
        const llvm::Value *x = work.back();
        work.pop_back();
        if (!seen.insert(x).second)
          continue;
        if (x != v && assigned.count(x))
          return std::nullopt;
        if (auto *i = llvm::dyn_cast<llvm::Instruction>(x); i && folded.count(i))
          for (const llvm::Value *op : i->operands())
            work.push_back(op);
      }
      out.push_back(names[&E] + " = " + Value(v).s + ";");
    }
    return out;
  };
  // The latch of a loop printable as do { } while (c): no induction
  // variables (those make a for), the latch is the only exiting block and
  // tests header / exit, no phi copies on the exit edge, and the test reads
  // no header variable the back-edge copies (printed before it) assign.
  auto doWhileLatch = [&](const llvm::Loop *L, const llvm::BasicBlock *exit)
      -> const llvm::BasicBlock * {
    const llvm::BasicBlock *H = L->getHeader(), *latch = L->getLoopLatch();
    if (!exit || !latch || ivs.count(H) || L->getExitingBlock() != latch)
      return nullptr;
    auto *br = llvm::dyn_cast<llvm::BranchInst>(latch->getTerminator());
    if (!br || !br->isConditional() || !doExitCopies(latch, exit, H))
      return nullptr;
    if (!((br->getSuccessor(0) == H && br->getSuccessor(1) == exit) ||
          (br->getSuccessor(1) == H && br->getSuccessor(0) == exit)))
      return nullptr;
    std::set<const llvm::Value *> assigned;
    for (const llvm::PHINode &P : H->phis())
      if (live.count(&P) && P.getIncomingValueForBlock(latch) != &P)
        assigned.insert(&P);
    std::vector<const llvm::Value *> work{br->getCondition()};
    std::set<const llvm::Value *> seen;
    while (!work.empty()) {
      const llvm::Value *v = work.back();
      work.pop_back();
      if (!seen.insert(v).second)
        continue;
      if (assigned.count(v))
        return nullptr;
      if (auto *i = llvm::dyn_cast<llvm::Instruction>(v); i && folded.count(i))
        for (const llvm::Value *op : i->operands())
          work.push_back(op);
    }
    return latch;
  };
  region = [&](const llvm::BasicBlock *bb, const llvm::BasicBlock *follow, const LoopCtx *loop) {
    while (bb && bb != follow) {
      if (emitted.count(bb)) {
        gotoBlock(bb);
        return;
      }
      const llvm::Loop *L = LI.getLoopFor(bb);
      if (L && L->getHeader() == bb && !(loop && loop->header == bb)) {
        const llvm::BasicBlock *exit = L->getUniqueExitBlock();
        LoopCtx ctx{bb, exit, 0};
        const auto *br = llvm::dyn_cast<llvm::BranchInst>(bb->getTerminator());
        // while (c): a header that only tests and leaves on one side
        if (exit && br && br->isConditional() && silent(bb) &&
            (br->getSuccessor(0) == exit) != (br->getSuccessor(1) == exit) &&
            edge(bb, exit).empty()) {
          emitted.insert(bb);
          body << label[bb] << ":\n";
          const bool stayTrue = br->getSuccessor(1) == exit;
          const llvm::BasicBlock *in = br->getSuccessor(stayTrue ? 0 : 1);
          current = br;
          const std::string c = (stayTrue ? Value(br->getCondition()) : Negate(br->getCondition())).s;
          if (auto iv = ivs.find(bb); iv != ivs.end())
            stmt(ForHeader(iv->second, c));
          else
            stmt("while (" + c + ") {");
          indent += "    ";
          transfer(bb, in, nullptr, &ctx);
          dropTrailing("continue;");
          indent.resize(indent.size() - 4);
          stmt("}");
        } else if (const llvm::BasicBlock *latch = doWhileLatch(L, exit)) {
          // do { body } while (c): a loop that only leaves at its latch.
          current = &*bb->getFirstInsertionPt();
          stmt("do {");
          indent += "    ";
          ctx.doLatch = latch;
          if (const llvm::BasicBlock *next = node(bb, nullptr, &ctx))
            region(next, nullptr, &ctx);
          indent.resize(indent.size() - 4);
          current = latch->getTerminator();
          stmt("} while (" + ctx.doCond + ");");
          if (auto copies = doExitCopies(latch, exit, bb))
            for (const std::string &c : *copies)
              stmt(c);
        } else {
          current = &*bb->getFirstInsertionPt();
          if (auto iv = ivs.find(bb); iv != ivs.end())
            stmt(ForHeader(iv->second, ""));
          else
            stmt("for (;;) {");
          indent += "    ";
          if (const llvm::BasicBlock *next = node(bb, nullptr, &ctx))
            region(next, nullptr, &ctx);
          dropTrailing("continue;");
          indent.resize(indent.size() - 4);
          stmt("}");
        }
        if (!exit)
          return;  // several exits: each one a goto
        bb = exit;
        continue;
      }
      bb = node(bb, follow, loop);
    }
  };
  region(&F.front(), nullptr, nullptr);
  while (!pending.empty()) {
    const llvm::BasicBlock *bb = pending.back();
    pending.pop_back();
    if (emitted.count(bb))
      continue;
    region(bb, nullptr, nullptr);
  }
  for (auto &[h, list] : ivs)
    if (jumped.count(label[h]))
      iv_conflicts.insert(h);  // a goto skips the for's init / step

  std::ostringstream out;
  out << "// " << kraftwerk::kCopyright << "\n";
  out << "// pseudo C (printer: remill-ir2c)\n";
  std::string state_decl;
  if (uses_state) {
    state_decl = "// the machine state a call of an unknown function keeps\nstruct state {";
    for (unsigned k = 0; k < 56; ++k)
      state_decl += std::string(k == 0 || k == 16 || k == 22 || k == 38 || k == 40 ? "\n    " : " ") +
                    (k < 16 || k == 38 || k == 39 ? "uint64_t " : k < 22 ? "bool " : "unsigned __int128 ") +
                    StateField(k) + ";";
    state_decl += "\n};\nstruct state call_state(uint64_t target);\n";
  }
  out << "#include <stdbool.h>\n#include <stdint.h>\n";
  for (const auto &h : c_headers) {  // the typed calls' functions
    out << "#include <" << h << ">\n";
  }
  out << "\n";
  if (!state_decl.empty())
    out << state_decl << "\n";
  for (const auto &h : helper_defs) {
    out << h << "\n";
  }
  if (!helper_defs.empty()) {
    out << "\n";
  }
  if (flat) {
    if (reads_rip) {
      regs_read.insert(remill::kFlatRIPIndex);
    }
    std::set<int> fields = regs_read;
    fields.insert(regs_written.begin(), regs_written.end());
    out << "struct cpu {";
    if (fields.empty()) {
      out << " uint64_t unused;";  // C needs a member
    }
    std::string last;
    for (int r : fields) {
      const std::string t = RegCType(r);
      out << (t == last ? ", " : (last.empty() ? "\n    " : ";\n    ") + t + " ") << RegName(r);
      last = t;
    }
    out << (fields.empty() ? " };\n\n" : ";\n};\n\n");
    for (const auto &k : kept_calls) {  // the calls kept: functions of the whole state, and where they went
      out << "void " << k << "(struct cpu *c, uint64_t target);\n";
    }
    for (const auto &d : c_decls) {  // typed calls of functions no header declares
      out << d << "\n";
    }
    if (!kept_calls.empty() || !c_decls.empty()) {
      out << "\n";
    }
    out << "void " << F.getName().str() << "(struct cpu *c) {\n";
    for (int r : regs_read) {  // inputs, read before any output is written
      out << "    " << RegCType(r) << " " << RegName(r) << " = c->" << RegName(r) << ";\n";
    }
  } else {
    const std::string rt = F.getReturnType()->isVoidTy() ? "void"
                           : !ret_type.empty()          ? ret_type
                                                        : CType(F.getReturnType());
    if (!display_name.empty() && display_name != F.getName())
      out << "// " << F.getName().str() << "\n";
    out << (rt.empty() ? "UNSUPPORTED_TYPE" : rt) << " "
        << (display_name.empty() ? F.getName().str() : display_name) << "(";
    int k = 0;
    for (auto &a : F.args()) {
      // Kraftwerk: the prototype's type, void * for other pointers.
      std::string t = a.getArgNo() < param_types.size() && !param_types[a.getArgNo()].empty()
                          ? param_types[a.getArgNo()]
                      : a.getType()->isPointerTy() ? "void *"
                                                   : CType(a.getType());
      out << (k++ ? ", " : "") << t << (t.back() == '*' ? "" : " ") << names[&a];
    }
    out << ") {\n";
  }
  for (const std::string &d : alloca_decls)  // Kraftwerk: the own stack
    out << "    " << d << "\n";
  {  // Kraftwerk: its slots as locals (the read ones)
    std::map<std::string, std::vector<std::string>> byType;
    for (auto &[off, l] : locals)
      if (!l.mixed && l.loaded)
        byType[CType(l.type)].push_back(l.name);
    for (auto &[t, ns] : byType) {
      std::string line = "    " + t + " ";
      for (size_t k = 0; k < ns.size(); ++k)
        line += (k ? ", " : "") + ns[k];
      out << line << ";\n";
    }
  }
  for (auto &bb : F)  // Kraftwerk: struct objects it named, and where they are
    for (auto &i : bb)
      if (auto n = StructName(&i); n && !IsField(*n))
        out << "    // " << *n << ": at " << Compute(&i).s << "\n";
  if (multi) {
    for (auto &[t, ns] : decls) {
      std::string line = "    " + t + " ";
      for (size_t k = 0; k < ns.size(); ++k) {
        line += (k ? ", " : "") + ns[k];
      }
      out << line << ";\n";
    }
  }
  // a label only reached by falling through is dropped (-Wunused-label)
  std::istringstream lines(body.str());
  for (std::string l; std::getline(lines, l);) {
    if (!l.empty() && l.back() == ':' && l.rfind("bb", 0) == 0 && !jumped.count(l.substr(0, l.size() - 1))) {
      continue;
    }
    out << l << "\n";
  }
  out << "}\n";
  return out.str();
}

std::string Arg(int argc, char **argv, const char *flag) {
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], flag) == 0) {
      return argv[i + 1];
    }
  }
  return "";
}

}  // namespace

kraftwerk::service::PseudoC kraftwerk::service::printPseudoC(
    llvm::Function &f, uint64_t base, const std::vector<std::string> &paramTypes,
    const std::string &retType, const std::vector<std::string> &paramFirstFields) {
  std::set<const llvm::BasicBlock *> disabled;
  std::string text;
  unsigned unsupported = 0;
  for (int round = 0; round < 8; ++round) {
    Printer p(f);
    p.base = base;
    p.param_types = paramTypes;
    p.ret_type = retType;
    p.param_first_fields = paramFirstFields;
    p.disabled_ivs = disabled;
    if (auto proto = prototypeFromMangledName(f.getName()))
      p.display_name = proto->name;
    text = p.Print();
    unsupported = unsigned(p.unsupported);
    if (p.iv_conflicts.empty())
      break;
    disabled.insert(p.iv_conflicts.begin(), p.iv_conflicts.end());
  }
  PseudoC out;
  out.unsupported = unsupported;
  // Split the address markers off the lines.
  llvm::StringRef rest(text);
  while (!rest.empty()) {
    auto [line, tail] = rest.split('\n');
    rest = tail;
    uint64_t at = 0;
    if (line.starts_with("\x01")) {
      size_t end = line.find('\x02');
      llvm::StringRef(line.substr(1, end - 1)).getAsInteger(10, at);
      line = line.substr(end + 1);
    }
    out.text += line.str() + "\n";
    out.lineAddrs.push_back(at);
  }
  return out;
}
