//===- Decoder.h - ARMv7 (A32/T32) decoding through LLVM MC ----*- C++ -*-===//
//
// Built only with an LLVM that has the ARM target (KRAFTWERK_HAVE_ARM).
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_TARGET_ARM_DECODER_H
#define KRAFTWERK_TARGET_ARM_DECODER_H

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/MC/MCInst.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace llvm {
class MCInstrDesc;
}

namespace kraftwerk::arm {

struct RegRef {
  enum Kind {
    GPR,   // r0-r12, sp (13), lr (14)
    PC,    // reads give the instruction address + 8 (A32) / + 4 (T32)
    D,     // d0-d31 (64 bits)
    S,     // s0-s31: low (even) or high (odd) half of d(idx / 2)
    Q,     // q0-q15: d(2 idx) low, d(2 idx + 1) high
    CPSR,  // the flags (predicate and cc_out operands)
    FPSCR,
    None,  // register operand 0 (no register)
    Unsupported
  } kind = Unsupported;
  unsigned idx = 0;
};

class Decoder {
public:
  static Decoder &get();
  ~Decoder();

  /// Decodes one instruction at `addr` in A32 or T32 (`thumb`); `size` is
  /// its length. Thumb IT blocks: the decoder keeps their state between
  /// sequential decodes and starts fresh when `addr` does not follow the
  /// previous instruction.
  bool decode(llvm::ArrayRef<uint8_t> bytes, uint64_t addr, bool thumb,
              llvm::MCInst &inst, unsigned &size);
  std::string print(const llvm::MCInst &inst, uint64_t addr, bool thumb);
  llvm::StringRef opcodeName(unsigned opcode) const;
  std::optional<unsigned> opcodeNamed(llvm::StringRef name) const;
  unsigned numOpcodes() const;
  const llvm::MCInstrDesc &desc(unsigned opcode) const;
  /// Direct target of a branch or call (blx imm switches the instruction
  /// set: the caller decides from the opcode).
  std::optional<uint64_t> branchTarget(const llvm::MCInst &inst, uint64_t addr,
                                       bool thumb, unsigned size) const;
  RegRef reg(unsigned mcReg) const;
  llvm::StringRef regName(unsigned mcReg) const;

private:
  Decoder();
  struct Impl;
  std::unique_ptr<Impl> impl;
};

} // namespace kraftwerk::arm

#endif
