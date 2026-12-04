//===- X86Semantics.td - x86-64 integer instruction semantics -------------===//
//
// References: Intel SDM vol. 2; the Sail x86 model (from ACL2 x86isa) for
// corner cases. Every form here is differentially tested under Unicorn.
//
//===----------------------------------------------------------------------===//

include "kraftwerk/Target/X86/SemanticsBase.td"

//===--- Data movement ---------------------------------------------------===//

def : Sem<["mov"], [(set (op 0), (op 1))]>;
def : Sem<["movzx"], [(set (op 0), (zextto 0, (op 1)))]>;
def : Sem<["movsx", "movsxd"], [(set (op 0), (sextto 0, (op 1)))]>;
def : Sem<["lea"], [(set (op 0), (resize 0, (addr 1)))]>;
def : Sem<["xchg"], [(bind $a, (op 0)), (bind $b, (op 1)),
                     (set (op 0), $b), (set (op 1), $a)]>;
def : Sem<["bswap"], [(set (op 0), (bswap (op 0)))]>;
// Fences only order memory between threads and devices; ldmxcsr is dropped
// because FP semantics assume the default MXCSR (stmxcsr stores it).
def : Sem<["lfence", "sfence", "mfence", "ldmxcsr"], []>;
def : Sem<["stmxcsr"], [(set (op 0), (cst 0x1F80, 32))]>;
// Non-temporal stores are plain stores.
def : Sem<["movntps", "movntpd", "movntdq", "movnti"], [(set (op 0), (op 1))]>;

// Environment queries (mach.opaque).
def : Sem<["cpuid"], [(bind $r, (cpuid (reg RAX, 32), (reg RCX, 32))),
                      (set (reg RAX, 32), (slice $r, 0, 32)),
                      (set (reg RBX, 32), (slice $r, 32, 32)),
                      (set (reg RCX, 32), (slice $r, 64, 32)),
                      (set (reg RDX, 32), (slice $r, 96, 32))]>;
def : Sem<["xgetbv"], [(bind $r, (xgetbv (reg RCX, 32))),
                       (set (reg RAX, 32), (slice $r, 0, 32)),
                       (set (reg RDX, 32), (slice $r, 32, 32))]>;
def : Sem<["rdtsc"], [(bind $r, (rdtsc)),
                      (set (reg RAX, 32), (slice $r, 0, 32)),
                      (set (reg RDX, 32), (slice $r, 32, 32))]>;

// rdrand/rdseed: environment queries (mach.opaque) returning the value
// and, above it, CF (whether the value is valid).
foreach w = [16, 32, 64] in {
  def : Sem<["rdrand"], [(bind $r, (rdrand 0)), (set (op 0), (trunc w, $r)),
                         (set (flag CF), (testbit $r, w)),
                         (set (flag OF), (cst 0, 1)), (set (flag SF), (cst 0, 1)),
                         (set (flag ZF), (cst 0, 1)), (set (flag AF), (cst 0, 1)),
                         (set (flag PF), (cst 0, 1))]> { let Width = w; }
  def : Sem<["rdseed"], [(bind $r, (rdseed 0)), (set (op 0), (trunc w, $r)),
                         (set (flag CF), (testbit $r, w)),
                         (set (flag OF), (cst 0, 1)), (set (flag SF), (cst 0, 1)),
                         (set (flag ZF), (cst 0, 1)), (set (flag AF), (cst 0, 1)),
                         (set (flag PF), (cst 0, 1))]> { let Width = w; }
}
def : Sem<["nop", "endbr64", "endbr32", "pause", "prefetcht0", "prefetcht1",
           "prefetcht2", "prefetchnta", "prefetchw"], []>;

// push imm: the immediate is sign-extended to the stack width.
def : Sem<["push"], [(push (sextto 0, (op 0)))]> { let Operands = "i"; }
def : Sem<["push"], [(push (op 0))]>;
def : Sem<["pop"], [(bind $v, (pop 0)), (set (op 0), $v)]>;
// RFLAGS image: the six status flags, bit 1 (always set) and IF (user mode);
// DF is assumed clear, TF/AC are not modelled.
def : Sem<["pushfq"],
          [(push (or (cst 0x202, 64),
                 (or (zext 64, (flag CF)),
                 (or (shl (zext 64, (flag PF)), 2),
                 (or (shl (zext 64, (flag AF)), 4),
                 (or (shl (zext 64, (flag ZF)), 6),
                 (or (shl (zext 64, (flag SF)), 7),
                     (shl (zext 64, (flag OF)), 11))))))))]>;
def : Sem<["popfq"],
          [(bind $v, (load 64, (gpr RSP))),
           (set (gpr RSP), (add (gpr RSP), 8)),
           (set (flag CF), (testbit $v, 0)), (set (flag PF), (testbit $v, 2)),
           (set (flag AF), (testbit $v, 4)), (set (flag ZF), (testbit $v, 6)),
           (set (flag SF), (testbit $v, 7)), (set (flag OF), (testbit $v, 11))]>;
def : Sem<["lahf"],
          [(bind $ah, (or (cst 0x02, 8),
                      (or (zext 8, (flag CF)),
                      (or (shl (zext 8, (flag PF)), 2),
                      (or (shl (zext 8, (flag AF)), 4),
                      (or (shl (zext 8, (flag ZF)), 6),
                          (shl (zext 8, (flag SF)), 7))))))),
           (set (reg RAX, 16), (concat $ah, (reg RAX, 8)))]>;
def : Sem<["sahf"],
          [(bind $ah, (slice (reg RAX, 16), 8, 8)),
           (set (flag CF), (testbit $ah, 0)), (set (flag PF), (testbit $ah, 2)),
           (set (flag AF), (testbit $ah, 4)), (set (flag ZF), (testbit $ah, 6)),
           (set (flag SF), (testbit $ah, 7))]>;
def : Sem<["leave"], [(set (gpr RSP), (gpr RBP)),
                      (bind $v, (load 64, (gpr RBP))),
                      (set (gpr RBP), $v),
                      (set (gpr RSP), (add (gpr RBP), 8))]>;

// Accumulator sign extensions.
def : Sem<["cbw"],  [(set (reg RAX, 16), (sext 16, (reg RAX, 8)))]>;
def : Sem<["cwde"], [(set (reg RAX, 32), (sext 32, (reg RAX, 16)))]>;
def : Sem<["cdqe"], [(set (reg RAX, 64), (sext 64, (reg RAX, 32)))]>;
def : Sem<["cwd"],  [(set (reg RDX, 16), (ashr (reg RAX, 16), 15))]>;
def : Sem<["cdq"],  [(set (reg RDX, 32), (ashr (reg RAX, 32), 31))]>;
def : Sem<["cqo"],  [(set (reg RDX, 64), (ashr (reg RAX, 64), 63))]>;

//===--- Integer arithmetic ----------------------------------------------===//

def : Sem<["add"], [(bind $a, (op 0)), (bind $b, (op 1)),
                    (flags F_add, $a, $b), (set (op 0), (add $a, $b))]>;
def : Sem<["sub"], [(bind $a, (op 0)), (bind $b, (op 1)),
                    (flags F_sub, $a, $b), (set (op 0), (sub $a, $b))]>;
def : Sem<["cmp"], [(flags F_sub, (op 0), (op 1))]>;
def : Sem<["adc"], [(bind $a, (op 0)), (bind $b, (op 1)), (bind $c, (flag CF)),
                    (flags F_adc, $a, $b, $c),
                    (set (op 0), (add (add $a, $b), (zextto 0, $c)))]>;
def : Sem<["sbb"], [(bind $a, (op 0)), (bind $b, (op 1)), (bind $c, (flag CF)),
                    (flags F_sbb, $a, $b, $c),
                    (set (op 0), (sub (sub $a, $b), (zextto 0, $c)))]>;
def : Sem<["inc"], [(bind $a, (op 0)), (flags F_inc, $a),
                    (set (op 0), (add $a, 1))]>;
def : Sem<["dec"], [(bind $a, (op 0)), (flags F_dec, $a),
                    (set (op 0), (sub $a, 1))]>;
def : Sem<["neg"], [(bind $a, (op 0)), (flags F_neg, $a),
                    (set (op 0), (neg $a))]>;

// Multiplication. One-operand forms use the accumulator pair.
def : Sem<["mul"], [(bind $a, (reg RAX, 8)), (bind $b, (op 0)),
                    (flags F_umul, $a, $b),
                    (set (reg RAX, 16), (mul (zext 16, $a), (zext 16, $b)))]> {
  let Width = 8;
}
def : Sem<["mul"], [(bind $a, (acc RAX)), (bind $b, (op 0)),
                    (flags F_umul, $a, $b),
                    (set (acc RDX), (umulhi $a, $b)),
                    (set (acc RAX), (mul $a, $b))]>;
def : Sem<["imul"], [(bind $a, (reg RAX, 8)), (bind $b, (op 0)),
                     (flags F_smul, $a, $b),
                     (set (reg RAX, 16), (mul (sext 16, $a), (sext 16, $b)))]> {
  let Operands = "?";
  let Width = 8;
}
def : Sem<["imul"], [(bind $a, (acc RAX)), (bind $b, (op 0)),
                     (flags F_smul, $a, $b),
                     (set (acc RDX), (smulhi $a, $b)),
                     (set (acc RAX), (mul $a, $b))]> { let Operands = "?"; }
def : Sem<["imul"], [(bind $a, (op 0)), (bind $b, (op 1)),
                     (flags F_smul, $a, $b), (set (op 0), (mul $a, $b))]> {
  let Operands = "?,?";
}
def : Sem<["imul"], [(bind $a, (op 1)), (bind $b, (sextto 0, (op 2))),
                     (flags F_smul, $a, $b), (set (op 0), (mul $a, $b))]> {
  let Operands = "?,?,?";
}

// Division (flags undefined). A zero divisor is replaced by 1; hardware
// would raise #DE.
def DivFlagsUndef {
  list<dag> Body = [(set (flag CF), (undef 1)), (set (flag PF), (undef 1)),
                    (set (flag AF), (undef 1)), (set (flag ZF), (undef 1)),
                    (set (flag SF), (undef 1)), (set (flag OF), (undef 1))];
}
def : Sem<["div"], !listconcat([(bind $n, (reg RAX, 16)),
                                (bind $d, (zext 16, (op 0))),
                                (set (reg RAX, 16),
                                 (concat (trunc 8, (urem $n, $d)),
                                         (trunc 8, (udiv $n, $d))))],
                               DivFlagsUndef.Body)> { let Width = 8; }
def : Sem<["div"], !listconcat([(bind $n, (concat (acc RDX), (acc RAX))),
                                (bind $d, (widen (op 0))),
                                (set (acc RAX), (resize 0, (udiv $n, $d))),
                                (set (acc RDX), (resize 0, (urem $n, $d)))],
                               DivFlagsUndef.Body)>;
def : Sem<["idiv"], !listconcat([(bind $n, (reg RAX, 16)),
                                 (bind $d, (sext 16, (op 0))),
                                 (set (reg RAX, 16),
                                  (concat (trunc 8, (srem $n, $d)),
                                          (trunc 8, (sdiv $n, $d))))],
                                DivFlagsUndef.Body)> { let Width = 8; }
def : Sem<["idiv"], !listconcat([(bind $n, (concat (acc RDX), (acc RAX))),
                                 (bind $d, (swiden (op 0))),
                                 (set (acc RAX), (resize 0, (sdiv $n, $d))),
                                 (set (acc RDX), (resize 0, (srem $n, $d)))],
                                DivFlagsUndef.Body)>;

//===--- Logic -----------------------------------------------------------===//

def : Sem<["and"], [(bind $r, (and (op 0), (op 1))), (flags F_logic, $r),
                    (set (op 0), $r)]>;
def : Sem<["or"], [(bind $r, (or (op 0), (op 1))), (flags F_logic, $r),
                   (set (op 0), $r)]>;
def : Sem<["xor"], [(bind $r, (xor (op 0), (op 1))), (flags F_logic, $r),
                    (set (op 0), $r)]>;
def : Sem<["test"], [(flags F_logic, (and (op 0), (op 1)))]>;
def : Sem<["not"], [(set (op 0), (not (op 0)))]>;

//===--- Shifts and rotates ----------------------------------------------===//

// One-operand forms (shift by 1) are decoded by Zydis with an implicit
// immediate 1 as a visible operand, so all forms have two operands.
def : Sem<["shl"], [(bind $a, (op 0)), (bind $c, (shcount (op 1))),
                           (shiftflags F_shl, $a, $c),
                           (set (op 0), (shl $a, $c))]>;
def : Sem<["shr"], [(bind $a, (op 0)), (bind $c, (shcount (op 1))),
                    (shiftflags F_shr, $a, $c),
                    (set (op 0), (lshr $a, $c))]>;
def : Sem<["sar"], [(bind $a, (op 0)), (bind $c, (shcount (op 1))),
                    (shiftflags F_sar, $a, $c),
                    (set (op 0), (ashr $a, $c))]>;
def : Sem<["rol"], [(bind $a, (op 0)), (bind $c, (shcount (op 1))),
                    (shiftflags F_rol, $a, $c),
                    (set (op 0), (rol $a, $c))]>;
def : Sem<["ror"], [(bind $a, (op 0)), (bind $c, (shcount (op 1))),
                    (shiftflags F_ror, $a, $c),
                    (set (op 0), (ror $a, $c))]>;

// Rotates through CF over W+1 bits. Flags are kept for a zero masked count;
// OF is defined only for a count of 1 (rcl: MSB(result) ^ CF', rcr:
// MSB(dst) ^ CF).
foreach w = [8, 16, 32, 64] in
  foreach d = ["rcl", "rcr"] in
    def : Sem<[d], [(bind $a, (op 0)), (bind $c, (shcount (op 1))),
                       (bind $z, (eq $c, 0)),
                       (bind $x, (concat (flag CF), $a)),
                       (bind $n, (zext !add(w, 1), (urem $c, !add(w, 1)))),
                       (bind $r, !if(!eq(d, "rcl"), (rol $x, $n), (ror $x, $n))),
                       (bind $res, (trunc w, $r)),
                       (bind $cf, (testbit $r, w)),
                       (set (flag CF), $cf),
                       (set (flag OF), (select $z, (flag OF),
                          (select (eq $c, 1),
                             !if(!eq(d, "rcl"), (xor (testbit $res, !add(w, -1)), $cf),
                                       (xor (testbit $a, !add(w, -1)), (flag CF))),
                             (undef 1)))),
                       (set (op 0), $res)]> {
      let Width = w;
    }

//===--- Bit tests ---------------------------------------------------------===//

def BtFlags {
  list<dag> Body = [(set (flag OF), (undef 1)), (set (flag SF), (undef 1)),
                    (set (flag AF), (undef 1)), (set (flag PF), (undef 1))];
}
def : Sem<["bt"], !listconcat([(set (flag CF), (testbit (op 0), (op 1)))],
                              BtFlags.Body)> { let Operands = "r,?"; }
def : Sem<["bt"], !listconcat([(set (flag CF), (testbit (op 0), (op 1)))],
                              BtFlags.Body)> { let Operands = "m,i"; }
foreach bop = [["bts", "or"], ["btr", "andn"], ["btc", "xor"]] in {
  defvar m = !cond(!eq(bop[1], "or") :
                                (or (op 0), (bitmask (op 0), (op 1))),
                              !eq(bop[1], "xor") :
                                (xor (op 0), (bitmask (op 0), (op 1))),
                              true :
                                (and (op 0), (not (bitmask (op 0), (op 1)))));
  def : Sem<[bop[0]], !listconcat([(set (flag CF), (testbit (op 0), (op 1))),
                                   (set (op 0), m)], BtFlags.Body)> {
    let Operands = "r,?";
  }
  def : Sem<[bop[0]], !listconcat([(set (flag CF), (testbit (op 0), (op 1))),
                                   (set (op 0), m)], BtFlags.Body)> {
    let Operands = "m,i";
  }
}
// A register bit offset into memory is signed and not limited to the
// operand: it selects the operand-sized word at addr + (off >> log2 W) *
// W/8, and bit off mod W of it.
foreach w = [16, 32, 64] in {
  defvar sh = !cond(!eq(w, 16) : 4, !eq(w, 32) : 5, true : 6);
  defvar bsh = !cond(!eq(w, 16) : 1, !eq(w, 32) : 2, true : 3);
  defvar at = (add (addr 0), (shl (ashr (sext 64, (op 1)), sh), bsh));
  def : Sem<["bt"], !listconcat([(bind $a, at),
                                 (set (flag CF), (testbit (load w, $a), (op 1)))],
                                BtFlags.Body)> {
    let Operands = "m,r";
    let Width = w;
  }
  foreach bop = [["bts", "or"], ["btr", "andn"], ["btc", "xor"]] in {
    defvar m = !cond(!eq(bop[1], "or") : (or $v, (bitmask $v, (op 1))),
                     !eq(bop[1], "xor") : (xor $v, (bitmask $v, (op 1))),
                     true : (and $v, (not (bitmask $v, (op 1)))));
    def : Sem<[bop[0]], !listconcat([(bind $a, at), (bind $v, (load w, $a)),
                                     (set (flag CF), (testbit $v, (op 1))),
                                     (store $a, m)], BtFlags.Body)> {
      let Operands = "m,r";
      let Width = w;
    }
  }
}

//===--- Bit scans and counts ---------------------------------------------===//

// bsf/bsr leave the whole destination register unchanged for a zero source
// (no 32-bit zero extension; AMD documents it, Intel leaves it undefined,
// checked on hardware). Only ZF is defined.
def BitScanFlags {
  list<dag> Body = [(set (flag CF), (undef 1)), (set (flag OF), (undef 1)),
                    (set (flag SF), (undef 1)), (set (flag AF), (undef 1)),
                    (set (flag PF), (undef 1))];
}
def : Sem<["bsf"], !listconcat([(bind $s, (op 1)), (bind $z, (eq $s, 0)),
                                (setif (op 0), (not $z), (cttz $s)),
                                (set (flag ZF), $z)], BitScanFlags.Body)>;
def : Sem<["bsr"], !listconcat([(bind $s, (op 1)), (bind $z, (eq $s, 0)),
                                (setif (op 0), (not $z),
                                  (sub (sub (wbits 0), 1), (ctlz $s))),
                                (set (flag ZF), $z)], BitScanFlags.Body)>;
def CountFlags {
  list<dag> Body = [(set (flag OF), (undef 1)), (set (flag SF), (undef 1)),
                    (set (flag AF), (undef 1)), (set (flag PF), (undef 1))];
}
def : Sem<["tzcnt"], !listconcat([(bind $s, (op 1)), (bind $r, (cttz $s)),
                                  (set (op 0), $r),
                                  (set (flag CF), (eq $s, 0)),
                                  (set (flag ZF), (eq $r, 0))],
                                 CountFlags.Body)>;
def : Sem<["lzcnt"], !listconcat([(bind $s, (op 1)), (bind $r, (ctlz $s)),
                                  (set (op 0), $r),
                                  (set (flag CF), (eq $s, 0)),
                                  (set (flag ZF), (eq $r, 0))],
                                 CountFlags.Body)>;
def : Sem<["popcnt"], [(bind $s, (op 1)), (set (op 0), (ctpop $s)),
                       (set (flag ZF), (eq $s, 0)),
                       (set (flag CF), (cst 0, 1)), (set (flag OF), (cst 0, 1)),
                       (set (flag SF), (cst 0, 1)), (set (flag AF), (cst 0, 1)),
                       (set (flag PF), (cst 0, 1))]>;

//===--- Double-precision shifts -------------------------------------------===//

// CF and (for count 1) OF match a plain shift of the destination for shld;
// SF/ZF/PF come from the result. All flags are kept for a zero count. For
// 16-bit operands, counts above 16 leave the result undefined.
foreach d = [["shld", "shl"], ["shrd", "shr"]] in {
  defvar isL = !eq(d[0], "shld");
  defvar res = !if(isL,
      (or (shl $a, $c), (lshr $b, (sub (wbits 0), $c))),
      (or (lshr $a, $c), (shl $b, (sub (wbits 0), $c))));
  defvar body = [(bind $a, (op 0)), (bind $b, (op 1)),
                 (bind $c, (shcount (op 2))), (bind $z, (eq $c, 0)),
                 (bind $r, res),
                 (shiftflags !if(isL, F_shl, F_shr), $a, $c),
                 (set (flag ZF), (select $z, (flag ZF), (flagof ZF, F_logic, $r))),
                 (set (flag SF), (select $z, (flag SF), (flagof SF, F_logic, $r))),
                 (set (flag PF), (select $z, (flag PF), (flagof PF, F_logic, $r)))];
  // shrd: OF (count 1) is a sign change of the destination.
  defvar ofFix = !if(isL, []<dag>,
      [(set (flag OF), (select $z, (flag OF),
          (select (eq $c, 1), (xor (flagof SF, F_logic, $r),
                                   (flagof SF, F_logic, $a)),
                  (undef 1))))]);
  def : Sem<[d[0]], !listconcat(body, ofFix,
      [(set (op 0), (select (ugt $c, 16), (undef 16), $r))])> {
    let Width = 16;
  }
  def : Sem<[d[0]], !listconcat(body, ofFix, [(set (op 0), $r)])>;
}

//===--- Atomics (single-threaded semantics; lock is ignored) --------------===//

def : Sem<["xadd"], [(bind $a, (op 0)), (bind $b, (op 1)),
                     (flags F_add, $a, $b),
                     (set (op 1), $a), (set (op 0), (add $a, $b))]>;
// The memory form always writes the destination; the register form writes
// it only on success, and rAX only on failure (so a 32-bit form leaves the
// upper half of the unwritten register alone; checked on hardware).
def : Sem<["cmpxchg"], [(bind $d, (op 0)), (bind $a, (acc RAX)),
                        (bind $e, (eq $a, $d)), (flags F_sub, $a, $d),
                        (set (op 0), (select $e, (op 1), $d)),
                        (setif (acc RAX), (not $e), $d)]> {
  let Operands = "m,r";
}
def : Sem<["cmpxchg"], [(bind $d, (op 0)), (bind $a, (acc RAX)),
                        (bind $e, (eq $a, $d)), (flags F_sub, $a, $d),
                        (setif (op 0), $e, (op 1)),
                        (setif (acc RAX), (not $e), $d)]> {
  let Operands = "r,r";
}

//===--- Segment bases -----------------------------------------------------===//

def : Sem<["rdfsbase"], [(set (op 0), (resize 0, (seg 0)))]>;
def : Sem<["rdgsbase"], [(set (op 0), (resize 0, (seg 1)))]>;
def : Sem<["wrfsbase"], [(set (seg 0), (zext 64, (op 0)))]>;
def : Sem<["wrgsbase"], [(set (seg 1), (zext 64, (op 0)))]>;

//===--- Conditional moves, sets and branches ----------------------------===//

foreach c = [CC_O, CC_NO, CC_B, CC_NB, CC_Z, CC_NZ, CC_BE, CC_NBE, CC_S,
             CC_NS, CC_P, CC_NP, CC_L, CC_NL, CC_LE, CC_NLE] in {
  // A 32-bit cmov always writes (zero-extends) its destination.
  def : Sem<["cmov" # c.Name],
            [(set (op 0), (select (cond c), (op 1), (op 0)))]>;
  def : Sem<["set" # c.Name], [(set (op 0), (zext 8, (cond c)))]>;
  def : Sem<["j" # c.Name], [(branch (cond c), (op 0))]>;
}

def : Sem<["jmp"], [(jump (op 0))]>;
def : Sem<["call"], [(call (op 0))]>;
def : Sem<["ret"], [(ret (op 0))]> { let Operands = "i"; }
def : Sem<["ret"], [(ret)]>;
def : Sem<["ud2", "int3", "hlt"], [(trap)]>;
// Only `int 0x29` (__fastfail) gets here; the lifter rejects other vectors.
def : Sem<["int"], [(trap)]>;

//===--- Flag manipulation -----------------------------------------------===//

def : Sem<["clc"], [(set (flag CF), (cst 0, 1))]>;
def : Sem<["stc"], [(set (flag CF), (cst 1, 1))]>;
def : Sem<["cmc"], [(set (flag CF), (xor (flag CF), 1))]>;

//===--- SSE integer moves and logic (128-bit) ---------------------------===//

def : Sem<["movaps", "movups", "movdqa", "movdqu", "movapd", "movupd",
           "lddqu"], [(set (op 0), (op 1))]>;
def : Sem<["movd"], [(set (op 0), (zext 128, (trunc 32, (op 1))))]> {
  let Operands = "x,?";
}
def : Sem<["movq"], [(set (op 0), (zext 128, (trunc 64, (op 1))))]> {
  let Operands = "x,?";
}
def : Sem<["movd", "movq"], [(set (op 0), (resize 0, (op 1)))]> {
  let Operands = "?,x";
}
def : Sem<["pxor", "xorps", "xorpd"], [(set (op 0), (xor (op 0), (op 1)))]>;
def : Sem<["por", "orps", "orpd"], [(set (op 0), (or (op 0), (op 1)))]>;
def : Sem<["pand", "andps", "andpd"], [(set (op 0), (and (op 0), (op 1)))]>;
def : Sem<["pandn", "andnps", "andnpd"],
          [(set (op 0), (and (not (op 0)), (op 1)))]>;

//===--- SSE integer arithmetic (lane-wise) -------------------------------===//
//
// Lanes are expanded with slice/insert here; the mba.lanes representation
// (milestone 3) will take over.

class Lane<string s, int w> { string Suffix = s; int Width = w; }
defvar B = Lane<"b", 8>;
defvar W = Lane<"w", 16>;
defvar D = Lane<"d", 32>;
defvar Q = Lane<"q", 64>;

foreach l = [B, W, D, Q] in {
  def : Sem<["padd" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
                                 (add $x, $y)))]>;
  def : Sem<["psub" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
                                 (sub $x, $y)))]>;
  def : Sem<["pcmpeq" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
                                 (sext l.Width, (eq $x, $y))))]>;
  def : Sem<["pcmpgt" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
                                 (sext l.Width, (sgt $x, $y))))]>;
}
// Saturating add/sub: compute at twice the lane width, then saturate.
foreach l = [B, W] in {
  defvar w2 = !mul(l.Width, 2);
  def : Sem<["paddus" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
               (usat l.Width, (add (zext w2, $x), (zext w2, $y)))))]>;
  def : Sem<["psubus" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
               (usat l.Width, (sub (zext w2, $x), (zext w2, $y)))))]>;
  def : Sem<["padds" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
               (ssat l.Width, (add (sext w2, $x), (sext w2, $y)))))]>;
  def : Sem<["psubs" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
               (ssat l.Width, (sub (sext w2, $x), (sext w2, $y)))))]>;
  def : Sem<["pavg" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
               (trunc l.Width,
                 (lshr (add (add (zext w2, $x), (zext w2, $y)), 1), 1))))]>;
}
foreach l = [B, W, D] in {
  def : Sem<["pmaxu" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
                                 (umax $x, $y)))]>;
  def : Sem<["pminu" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
                                 (umin $x, $y)))]>;
  def : Sem<["pmaxs" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
                                 (smax $x, $y)))]>;
  def : Sem<["pmins" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $y, (op 0), (op 1),
                                 (smin $x, $y)))]>;
}
def : Sem<["pmullw"], [(set (op 0), (lanes 16, $x, $y, (op 0), (op 1),
                                           (mul $x, $y)))]>;
def : Sem<["pmulld"], [(set (op 0), (lanes 32, $x, $y, (op 0), (op 1),
                                           (mul $x, $y)))]>;
def : Sem<["pmulhw"], [(set (op 0), (lanes 16, $x, $y, (op 0), (op 1),
                                           (smulhi $x, $y)))]>;
def : Sem<["pmulhuw"], [(set (op 0), (lanes 16, $x, $y, (op 0), (op 1),
                                            (umulhi $x, $y)))]>;
def : Sem<["pmuludq"],
          [(set (op 0), (lanes 64, $x, $y, (op 0), (op 1),
                               (mul (zext 64, (trunc 32, $x)),
                                    (zext 64, (trunc 32, $y)))))]>;
def : Sem<["pmaddwd"],
          [(set (op 0), (lanes 32, $x, $y, (op 0), (op 1),
                               (add (mul (sext 32, (slice $x, 0, 16)),
                                         (sext 32, (slice $y, 0, 16))),
                                    (mul (sext 32, (slice $x, 16, 16)),
                                         (sext 32, (slice $y, 16, 16))))))]>;
// Sum of absolute byte differences per quadword.
def : Sem<["psadbw"],
          [(set (op 0), (lanes 64, $q, $r, (op 0), (op 1),
             (zext 64, (hadd 16, (lanes 8, $x, $y, $q, $r,
                                   (zext 16, (sub (umax $x, $y),
                                                  (umin $x, $y))))))))]>;

// Shifts. The count is an imm8 or the low quadword of an xmm/m128 operand;
// counts >= the lane width give 0 (sign fill for psra).
foreach l = [W, D, Q] in {
  def : Sem<["psll" # l.Suffix],
            [(bind $c, (trunc 64, (op 1))),
             (set (op 0), (lanes l.Width, $x, (op 0), (shl $x, $c)))]>;
  def : Sem<["psrl" # l.Suffix],
            [(bind $c, (trunc 64, (op 1))),
             (set (op 0), (lanes l.Width, $x, (op 0), (lshr $x, $c)))]>;
}
foreach l = [W, D] in
  def : Sem<["psra" # l.Suffix],
            [(bind $c, (trunc 64, (op 1))),
             (set (op 0), (lanes l.Width, $x, (op 0), (ashr $x, $c)))]>;
def : Sem<["pslldq"], [(set (op 0), (shl (op 0), (mul (zext 128, (op 1)), 8)))]>;
def : Sem<["psrldq"], [(set (op 0), (lshr (op 0), (mul (zext 128, (op 1)), 8)))]>;

//===--- SSE shuffles, packs and masks -------------------------------------===//

// Interleave the low (punpckl) or high (punpckh) halves.
foreach l = [B, W, D, Q] in {
  defvar sfx = !if(!eq(l.Width, 64), "qdq", l.Suffix # !cond(
                   !eq(l.Width, 8) : "w", !eq(l.Width, 16) : "d", true : "q"));
  defvar lo = !cond(!eq(l.Width, 32) : ["punpckl" # sfx, "unpcklps"],
                    !eq(l.Width, 64) : ["punpckl" # sfx, "unpcklpd"],
                    true : ["punpckl" # sfx]);
  defvar hi = !cond(!eq(l.Width, 32) : ["punpckh" # sfx, "unpckhps"],
                    !eq(l.Width, 64) : ["punpckh" # sfx, "unpckhpd"],
                    true : ["punpckh" # sfx]);
  def : Sem<lo, [(set (op 0), (lanes l.Width, $x, $y,
                                     (slice (op 0), 0, 64),
                                     (slice (op 1), 0, 64),
                                     (concat $y, $x)))]>;
  def : Sem<hi, [(set (op 0), (lanes l.Width, $x, $y,
                                     (slice (op 0), 64, 64),
                                     (slice (op 1), 64, 64),
                                     (concat $y, $x)))]>;
}
def : Sem<["packsswb"], [(set (op 0), (concat
                            (lanes 16, $x, (op 1), (ssat 8, $x)),
                            (lanes 16, $x, (op 0), (ssat 8, $x))))]>;
def : Sem<["packssdw"], [(set (op 0), (concat
                            (lanes 32, $x, (op 1), (ssat 16, $x)),
                            (lanes 32, $x, (op 0), (ssat 16, $x))))]>;
def : Sem<["packuswb"], [(set (op 0), (concat
                            (lanes 16, $x, (op 1), (usat 8, $x)),
                            (lanes 16, $x, (op 0), (usat 8, $x))))]>;
def : Sem<["packusdw"], [(set (op 0), (concat
                            (lanes 32, $x, (op 1), (usat 16, $x)),
                            (lanes 32, $x, (op 0), (usat 16, $x))))]>;

def : Sem<["pshufd"], [(set (op 0), (shuffle 32, (op 1), (op 2)))]>;
def : Sem<["pshuflw"], [(set (op 0), (concat (slice (op 1), 64, 64),
                          (shuffle 16, (slice (op 1), 0, 64), (op 2))))]>;
def : Sem<["pshufhw"], [(set (op 0), (concat
                          (shuffle 16, (slice (op 1), 64, 64), (op 2)),
                          (slice (op 1), 0, 64)))]>;
// Low half from the destination, high half from the source.
def : Sem<["shufps"], [(set (op 0), (concat
                         (slice (shuffle 32, (op 1), (op 2)), 64, 64),
                         (slice (shuffle 32, (op 0), (op 2)), 0, 64)))]>;
def : Sem<["shufpd"], [(set (op 0), (concat
                         (slice (shuffle 64, (op 1), (op 2)), 64, 64),
                         (slice (shuffle 64, (op 0), (op 2)), 0, 64)))]>;
def : Sem<["pextrw"], [(set (op 0), (zextto 0,
                         (trunc 16, (shuffle 16, (op 1), (op 2)))))]> {
  let Operands = "r,x,i";
}
def : Sem<["pinsrw"], [(set (op 0), (insertlane 16, (op 0), (op 1), (op 2)))]>;
def : Sem<["pmovmskb"], [(set (op 0), (zextto 0,
                           (lanes 8, $x, (op 1), (testbit $x, 7))))]>;
def : Sem<["movmskps"], [(set (op 0), (zextto 0,
                           (lanes 32, $x, (op 1), (testbit $x, 31))))]>;
def : Sem<["movmskpd"], [(set (op 0), (zextto 0,
                           (lanes 64, $x, (op 1), (testbit $x, 63))))]>;

//===--- AES-NI, SSE4.2 string compares (LLVM intrinsics) -------------------===//

foreach k = ["aesenc", "aesenclast", "aesdec", "aesdeclast"] in
  def : Sem<[k], [(set (op 0), (intrin k, 128, (op 0), (op 1)))]>;
def : Sem<["aesimc"], [(set (op 0), (intrin "aesimc", 128, (op 1)))]>;
def : Sem<["aeskeygenassist"],
          [(set (op 0), (intrin "aeskeygenassist", 128, (op 1), (op 2)))]>;

// pcmp[ie]str[im]: the index (ecx) or mask (xmm0) and the flags, each from
// its intrinsic; AF and PF are cleared.
def : Sem<["pcmpistri"], [
  (set (reg RCX, 32), (intrin "pcmpistri", 32, (op 0), (op 1), (op 2))),
  (set (flag CF), (trunc 1, (intrin "pcmpistric", 32, (op 0), (op 1), (op 2)))),
  (set (flag ZF), (trunc 1, (intrin "pcmpistriz", 32, (op 0), (op 1), (op 2)))),
  (set (flag SF), (trunc 1, (intrin "pcmpistris", 32, (op 0), (op 1), (op 2)))),
  (set (flag OF), (trunc 1, (intrin "pcmpistrio", 32, (op 0), (op 1), (op 2)))),
  (set (flag AF), (cst 0, 1)), (set (flag PF), (cst 0, 1))]>;
def : Sem<["pcmpistrm"], [
  (set (xmm 0), (intrin "pcmpistrm", 128, (op 0), (op 1), (op 2))),
  (set (flag CF), (trunc 1, (intrin "pcmpistric", 32, (op 0), (op 1), (op 2)))),
  (set (flag ZF), (trunc 1, (intrin "pcmpistriz", 32, (op 0), (op 1), (op 2)))),
  (set (flag SF), (trunc 1, (intrin "pcmpistris", 32, (op 0), (op 1), (op 2)))),
  (set (flag OF), (trunc 1, (intrin "pcmpistrio", 32, (op 0), (op 1), (op 2)))),
  (set (flag AF), (cst 0, 1)), (set (flag PF), (cst 0, 1))]>;
def : Sem<["pcmpestri"], [
  (bind $la, (reg RAX, 32)), (bind $ld, (reg RDX, 32)),
  (set (reg RCX, 32), (intrin "pcmpestri", 32, (op 0), $la, (op 1), $ld, (op 2))),
  (set (flag CF), (trunc 1, (intrin "pcmpestric", 32, (op 0), $la, (op 1), $ld, (op 2)))),
  (set (flag ZF), (trunc 1, (intrin "pcmpestriz", 32, (op 0), $la, (op 1), $ld, (op 2)))),
  (set (flag SF), (trunc 1, (intrin "pcmpestris", 32, (op 0), $la, (op 1), $ld, (op 2)))),
  (set (flag OF), (trunc 1, (intrin "pcmpestrio", 32, (op 0), $la, (op 1), $ld, (op 2)))),
  (set (flag AF), (cst 0, 1)), (set (flag PF), (cst 0, 1))]>;
def : Sem<["pcmpestrm"], [
  (bind $la, (reg RAX, 32)), (bind $ld, (reg RDX, 32)),
  (set (xmm 0), (intrin "pcmpestrm", 128, (op 0), $la, (op 1), $ld, (op 2))),
  (set (flag CF), (trunc 1, (intrin "pcmpestric", 32, (op 0), $la, (op 1), $ld, (op 2)))),
  (set (flag ZF), (trunc 1, (intrin "pcmpestriz", 32, (op 0), $la, (op 1), $ld, (op 2)))),
  (set (flag SF), (trunc 1, (intrin "pcmpestris", 32, (op 0), $la, (op 1), $ld, (op 2)))),
  (set (flag OF), (trunc 1, (intrin "pcmpestrio", 32, (op 0), $la, (op 1), $ld, (op 2)))),
  (set (flag AF), (cst 0, 1)), (set (flag PF), (cst 0, 1))]>;

//===--- SSSE3 / SSE4.1 -----------------------------------------------------===//

// pshufb: byte i = 0 if bit 7 of the selector is set, else src[sel & 15].
def : Sem<["pshufb"], [(set (op 0), (lanes 8, $y, (op 1),
                         (select (testbit $y, 7), (cst 0, 8),
                           (trunc 8, (lshr (op 0),
                             (shl (zext 128, (and $y, 15)), 3))))))]>;
def : Sem<["palignr"], [(set (op 0), (trunc 128,
                          (lshr (concat (op 0), (op 1)),
                                (mul (zext 256, (op 2)), 8))))]>;
foreach l = [B, W, D] in
  def : Sem<["pabs" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, (op 1),
                                 (select (slt $x, 0), (neg $x), $x)))]>;
def : Sem<["pblendw"], [(set (op 0), (blend 16, (op 0), (op 1), (op 2)))]>;
def : Sem<["blendps"], [(set (op 0), (blend 32, (op 0), (op 1), (op 2)))]>;
def : Sem<["blendpd"], [(set (op 0), (blend 64, (op 0), (op 1), (op 2)))]>;
foreach l = [B, D, Q] in {
  def : Sem<["pinsr" # l.Suffix],
            [(set (op 0), (insertlane l.Width, (op 0), (op 1), (op 2)))]>;
  def : Sem<["pextr" # l.Suffix],
            [(set (op 0), (zextto 0, (trunc l.Width,
                             (shuffle l.Width, (op 1), (op 2)))))]>;
}
// pextrw with a memory destination (SSE4.1 encoding).
def : Sem<["pextrw"], [(set (op 0), (trunc 16, (shuffle 16, (op 1), (op 2))))]> {
  let Operands = "m,x,i";
}
// pmovzx/pmovsx: widen the low lanes of the source.
class Widen<string s, int from, int to> {
  string Suffix = s; int From = from; int To = to;
}
foreach v = [Widen<"bw", 8, 16>, Widen<"bd", 8, 32>, Widen<"bq", 8, 64>,
             Widen<"wd", 16, 32>, Widen<"wq", 16, 64>, Widen<"dq", 32, 64>] in {
  defvar srcBits = !div(!mul(128, v.From), v.To);
  def : Sem<["pmovzx" # v.Suffix],
            [(set (op 0), (lanes v.From, $x, (slice (op 1), 0, srcBits),
                                 (zext v.To, $x)))]>;
  def : Sem<["pmovsx" # v.Suffix],
            [(set (op 0), (lanes v.From, $x, (slice (op 1), 0, srcBits),
                                 (sext v.To, $x)))]>;
}
def : Sem<["ptest"], [(set (flag ZF), (eq (and (op 0), (op 1)), 0)),
                      (set (flag CF), (eq (and (not (op 0)), (op 1)), 0)),
                      (set (flag OF), (cst 0, 1)), (set (flag SF), (cst 0, 1)),
                      (set (flag AF), (cst 0, 1)), (set (flag PF), (cst 0, 1))]>;

//===--- SSE partial-register moves ----------------------------------------===//

// Register-to-register scalar moves merge; loads zero the rest.
def : Sem<["movss"], [(set (op 0), (trunc 32, (op 1)))]> { let Operands = "x,x"; }
def : Sem<["movss"], [(set (op 0), (zext 128, (op 1)))]> { let Operands = "x,m"; }
def : Sem<["movss"], [(set (op 0), (trunc 32, (op 1)))]> { let Operands = "m,x"; }
def : Sem<["movsd"], [(set (op 0), (trunc 64, (op 1)))]> { let Operands = "x,x"; }
def : Sem<["movsd"], [(set (op 0), (zext 128, (op 1)))]> { let Operands = "x,m"; }
def : Sem<["movsd"], [(set (op 0), (trunc 64, (op 1)))]> { let Operands = "m,x"; }
def : Sem<["movlps", "movlpd"], [(set (op 0), (trunc 64, (op 1)))]>;
def : Sem<["movhps", "movhpd"],
          [(set (op 0), (concat (op 1), (slice (op 0), 0, 64)))]> {
  let Operands = "x,m";
}
def : Sem<["movhps", "movhpd"], [(set (op 0), (slice (op 1), 64, 64))]> {
  let Operands = "m,x";
}
def : Sem<["movlhps"], [(set (op 0), (concat (slice (op 1), 0, 64),
                                             (slice (op 0), 0, 64)))]>;
def : Sem<["movhlps"], [(set (op 0), (slice (op 1), 64, 64))]>;

//===--- SSE floating point -------------------------------------------------===//
//
// Default MXCSR (round to nearest, exceptions masked, no DAZ/FTZ); MXCSR
// status bits are not modelled. NaN payloads follow LLVM, not x86, for
// arithmetic results.

class FP<string s, int w> { string Suffix = s; int Width = w; }
foreach f = [FP<"s", 32>, FP<"d", 64>] in {
  foreach o = [["add", "fadd"], ["sub", "fsub"], ["mul", "fmul"],
               ["div", "fdiv"], ["min", "fmin"], ["max", "fmax"]] in {
    defvar fop = !cast<SemOp>(o[1]);
    def : Sem<[o[0] # "s" # f.Suffix],
              [(set (op 0), (fop (trunc f.Width, (op 0)),
                                 (trunc f.Width, (op 1))))]>;
    def : Sem<[o[0] # "p" # f.Suffix],
              [(set (op 0), (lanes f.Width, $x, $y, (op 0), (op 1),
                                   (fop $x, $y)))]>;
  }
  def : Sem<["sqrts" # f.Suffix],
            [(set (op 0), (fsqrt (trunc f.Width, (op 1))))]>;
  def : Sem<["sqrtp" # f.Suffix],
            [(set (op 0), (lanes f.Width, $x, (op 1), (fsqrt $x)))]>;
  def : Sem<["ucomis" # f.Suffix, "comis" # f.Suffix],
            [(fcmpflags (trunc f.Width, (op 0)), (trunc f.Width, (op 1)))]>;
  def : Sem<["cvtsi2s" # f.Suffix], [(set (op 0), (sitofp f.Width, (op 1)))]>;
  foreach w = [32, 64] in {
    def : Sem<["cvtts" # f.Suffix # "2si"],
              [(set (op 0), (fptosi w, (trunc f.Width, (op 1))))]> {
      let Width = w;
    }
    // MXCSR default rounding: to nearest, ties to even.
    def : Sem<["cvts" # f.Suffix # "2si"],
              [(set (op 0), (fptosi w, (fround (trunc f.Width, (op 1)))))]> {
      let Width = w;
    }
  }
}
// cmpss etc.: predicate in imm[2:0]. cmpsd shares its mnemonic with the
// string instruction, hence the operand pattern.
foreach f = [FP<"s", 32>, FP<"d", 64>] in {
  def : Sem<["cmps" # f.Suffix],
            [(set (op 0), (fcmpmask (op 2), (trunc f.Width, (op 0)),
                                    (trunc f.Width, (op 1))))]> {
    let Operands = "x,?,i";
  }
  def : Sem<["cmpp" # f.Suffix],
            [(set (op 0), (lanes f.Width, $x, $y, (op 0), (op 1),
                                 (fcmpmask (op 2), $x, $y)))]>;
}
def : Sem<["cvtps2dq"], [(set (op 0), (lanes 32, $x, (op 1),
                                             (fptosi 32, (fround $x))))]>;
def : Sem<["cvtpd2dq"], [(set (op 0), (zext 128, (lanes 64, $x, (op 1),
                                             (fptosi 32, (fround $x)))))]>;
// SSE3 duplicating moves.
def : Sem<["movddup"], [(bind $l, (slice (op 1), 0, 64)),
                        (set (op 0), (concat $l, $l))]>;
def : Sem<["movsldup"], [(set (op 0), (shuffle 32, (op 1), (cst 0xA0, 8)))]>;
def : Sem<["movshdup"], [(set (op 0), (shuffle 32, (op 1), (cst 0xF5, 8)))]>;
def : Sem<["cvtss2sd"], [(set (op 0), (fpconv 64, (trunc 32, (op 1))))]>;
def : Sem<["cvtsd2ss"], [(set (op 0), (fpconv 32, (trunc 64, (op 1))))]>;
def : Sem<["cvtdq2pd"], [(set (op 0), (lanes 32, $x, (slice (op 1), 0, 64),
                                             (sitofp 64, $x)))]>;
def : Sem<["cvtdq2ps"], [(set (op 0), (lanes 32, $x, (op 1),
                                             (sitofp 32, $x)))]>;
def : Sem<["cvttps2dq"], [(set (op 0), (lanes 32, $x, (op 1),
                                              (fptosi 32, $x)))]>;
def : Sem<["cvtps2pd"], [(set (op 0), (lanes 32, $x, (slice (op 1), 0, 64),
                                             (fpconv 64, $x)))]>;
def : Sem<["cvtpd2ps"], [(set (op 0), (zext 128, (lanes 64, $x, (op 1),
                                                         (fpconv 32, $x))))]>;
def : Sem<["cvttpd2dq"], [(set (op 0), (zext 128, (lanes 64, $x, (op 1),
                                                          (fptosi 32, $x))))]>;

//===--- SSE4.1 rounding -----------------------------------------------------===//

foreach f = [FP<"s", 32>, FP<"d", 64>] in {
  def : Sem<["rounds" # f.Suffix],
            [(set (op 0), (froundimm (op 2), (trunc f.Width, (op 1))))]>;
  def : Sem<["roundp" # f.Suffix],
            [(bind $i, (op 2)),
             (set (op 0), (lanes f.Width, $x, (op 1), (froundimm $i, $x)))]>;
}

//===--- SSE3 / SSSE3 horizontal add and subtract ---------------------------===//

// Adjacent pairs: the destination's pairs fill the low half, the source's
// the high half.
foreach f = [FP<"s", 32>, FP<"d", 64>] in {
  defvar w = f.Width;
  defvar w2 = !mul(w, 2);
  def : Sem<["haddp" # f.Suffix],
            [(set (op 0), (concat
               (lanes w2, $p, (op 1), (fadd (slice $p, 0, w), (slice $p, w, w))),
               (lanes w2, $p, (op 0), (fadd (slice $p, 0, w), (slice $p, w, w)))))]>;
  def : Sem<["hsubp" # f.Suffix],
            [(set (op 0), (concat
               (lanes w2, $p, (op 1), (fsub (slice $p, 0, w), (slice $p, w, w))),
               (lanes w2, $p, (op 0), (fsub (slice $p, 0, w), (slice $p, w, w)))))]>;
}
foreach l = [W, D] in {
  defvar w = l.Width;
  defvar w2 = !mul(w, 2);
  def : Sem<["phadd" # l.Suffix],
            [(set (op 0), (concat
               (lanes w2, $p, (op 1), (add (slice $p, 0, w), (slice $p, w, w))),
               (lanes w2, $p, (op 0), (add (slice $p, 0, w), (slice $p, w, w)))))]>;
  def : Sem<["phsub" # l.Suffix],
            [(set (op 0), (concat
               (lanes w2, $p, (op 1), (sub (slice $p, 0, w), (slice $p, w, w))),
               (lanes w2, $p, (op 0), (sub (slice $p, 0, w), (slice $p, w, w)))))]>;
}
def : Sem<["phaddsw"],
          [(set (op 0), (concat
             (lanes 32, $p, (op 1), (ssat 16, (add (sext 32, (slice $p, 0, 16)),
                                                   (sext 32, (slice $p, 16, 16))))),
             (lanes 32, $p, (op 0), (ssat 16, (add (sext 32, (slice $p, 0, 16)),
                                                   (sext 32, (slice $p, 16, 16)))))))]>;
def : Sem<["phsubsw"],
          [(set (op 0), (concat
             (lanes 32, $p, (op 1), (ssat 16, (sub (sext 32, (slice $p, 0, 16)),
                                                   (sext 32, (slice $p, 16, 16))))),
             (lanes 32, $p, (op 0), (ssat 16, (sub (sext 32, (slice $p, 0, 16)),
                                                   (sext 32, (slice $p, 16, 16)))))))]>;

//===--- SSE4.1 variable blends ---------------------------------------------===//

// Lane i from the source if the top bit of lane i of the mask (implicitly
// xmm0) is set.
def : Sem<["pblendvb"], [(set (op 0), (blendv 8, (op 0), (op 1), (xmm 0)))]>;
def : Sem<["blendvps"], [(set (op 0), (blendv 32, (op 0), (op 1), (xmm 0)))]>;
def : Sem<["blendvpd"], [(set (op 0), (blendv 64, (op 0), (op 1), (xmm 0)))]>;

//===--- AVX / AVX2 ---------------------------------------------------------===//
//
// VEX instructions without a semantic here use the one of their legacy SSE
// form (liftInstruction): operands remapped, bits above the result zeroed,
// 256-bit forms lifted per 128-bit half. The semantics here are for the
// instructions without a legacy form and for 256-bit forms that are not the
// legacy operation on each half. YMM operands are 256 bits wide; writes to
// an XMM destination zero bits 128..255.

def : Sem<["vzeroupper"], [(zeroupper)]>;
// AVX-512DQ forms the lifter accepts (unmasked, xmm/ymm 0-15; see
// unsupportedEvex): the low 64 bits of each 64-bit lane product.
def : Sem<["vpmullq"], [(set (op 0), (lanes 64, $x, $y, (op 1), (op 2),
                                           (mul $x, $y)))]>;
def : Sem<["vzeroall"], [(zeroall)]>;

// 256-bit forms that widen or narrow across the halves.
foreach v = [Widen<"bw", 8, 16>, Widen<"bd", 8, 32>, Widen<"bq", 8, 64>,
             Widen<"wd", 16, 32>, Widen<"wq", 16, 64>, Widen<"dq", 32, 64>] in {
  defvar srcBits = !div(!mul(256, v.From), v.To);
  def : Sem<["vpmovzx" # v.Suffix],
            [(set (op 0), (lanes v.From, $x, (slice (op 1), 0, srcBits),
                                 (zext v.To, $x)))]> { let Operands = "y,?"; }
  def : Sem<["vpmovsx" # v.Suffix],
            [(set (op 0), (lanes v.From, $x, (slice (op 1), 0, srcBits),
                                 (sext v.To, $x)))]> { let Operands = "y,?"; }
}
def : Sem<["vcvtdq2pd"], [(set (op 0), (lanes 32, $x, (op 1),
                                              (sitofp 64, $x)))]> {
  let Operands = "y,?";
}
def : Sem<["vcvtps2pd"], [(set (op 0), (lanes 32, $x, (op 1),
                                              (fpconv 64, $x)))]> {
  let Operands = "y,?";
}
def : Sem<["vcvtpd2ps"], [(set (op 0), (lanes 64, $x, (op 1),
                                              (fpconv 32, $x)))]> {
  let Operands = "x,w";
}
def : Sem<["vcvttpd2dq"], [(set (op 0), (lanes 64, $x, (op 1),
                                               (fptosi 32, $x)))]> {
  let Operands = "x,w";
}
def : Sem<["vcvtpd2dq"], [(set (op 0), (lanes 64, $x, (op 1),
                                              (fptosi 32, (fround $x))))]> {
  let Operands = "x,w";
}
// vshufpd ymm: the upper half uses selector bits 2 and 3.
def : Sem<["vshufpd"],
          [(bind $a, (op 1)), (bind $b, (op 2)), (bind $i, (op 3)),
           (bind $j, (lshr $i, 2)),
           (set (op 0), (concat
             (concat (slice (shuffle 64, (slice $b, 128, 128), $j), 64, 64),
                     (slice (shuffle 64, (slice $a, 128, 128), $j), 0, 64)),
             (concat (slice (shuffle 64, (slice $b, 0, 128), $i), 64, 64),
                     (slice (shuffle 64, (slice $a, 0, 128), $i), 0, 64))))]> {
  let Operands = "y,y,?,i";
}

// Broadcasts.
def : Sem<["vbroadcastss"], [(set (op 0), (splat 4, (trunc 32, (op 1))))]> {
  let Operands = "x,?";
}
def : Sem<["vbroadcastss"], [(set (op 0), (splat 8, (trunc 32, (op 1))))]> {
  let Operands = "y,?";
}
def : Sem<["vbroadcastsd"], [(set (op 0), (splat 4, (trunc 64, (op 1))))]>;
def : Sem<["vbroadcastf128", "vbroadcasti128"],
          [(set (op 0), (splat 2, (op 1)))]>;
foreach l = [B, W, D, Q] in {
  def : Sem<["vpbroadcast" # l.Suffix],
            [(set (op 0), (splat !div(128, l.Width),
                                 (trunc l.Width, (op 1))))]> {
    let Operands = "x,?";
  }
  def : Sem<["vpbroadcast" # l.Suffix],
            [(set (op 0), (splat !div(256, l.Width),
                                 (trunc l.Width, (op 1))))]> {
    let Operands = "y,?";
  }
}

// 128-bit lanes.
def : Sem<["vinsertf128", "vinserti128"],
          [(set (op 0), (insertlane 128, (op 1), (op 2), (op 3)))]>;
def : Sem<["vextractf128", "vextracti128"],
          [(set (op 0), (trunc 128, (shuffle 128, (op 1), (op 2))))]>;
// Lane i from {a.lo, a.hi, b.lo, b.hi}[imm[4i+1:4i]], zero if imm[4i+3].
def : Sem<["vperm2f128", "vperm2i128"],
          [(bind $i, (op 3)),
           (bind $s, (shuffle 128, (concat (op 2), (op 1)),
                       (or (and $i, 3), (shl (and (lshr $i, 4), 3), 2)))),
           (set (op 0), (concat
              (select (testbit $i, 7), (cst 0, 128), (slice $s, 128, 128)),
              (select (testbit $i, 3), (cst 0, 128), (slice $s, 0, 128))))]>;

// Permutes.
def : Sem<["vpermq", "vpermpd"], [(set (op 0), (shuffle 64, (op 1), (op 2)))]>;
// vpermd ymm1, ymm2 (indices), ymm3/m256 (table).
def : Sem<["vpermd", "vpermps"],
          [(bind $t, (op 2)),
           (set (op 0), (lanes 32, $i, (op 1),
              (trunc 32, (lshr $t, (shl (zext 256, (and $i, 7)), 5)))))]>;
// vpermilps/pd: within each 128-bit half; immediate or per-lane control.
def : Sem<["vpermilps"], [(set (op 0), (shuffle 32, (op 1), (op 2)))]> {
  let Operands = "x,?,i";
}
def : Sem<["vpermilps"],
          [(bind $t, (op 1)), (bind $i, (op 2)),
           (set (op 0), (concat (shuffle 32, (slice $t, 128, 128), $i),
                                (shuffle 32, (slice $t, 0, 128), $i)))]> {
  let Operands = "y,?,i";
}
def : Sem<["vpermilpd"], [(set (op 0), (shuffle 64, (op 1), (op 2)))]> {
  let Operands = "x,?,i";
}
def : Sem<["vpermilpd"],
          [(bind $t, (op 1)), (bind $i, (op 2)),
           (set (op 0), (concat (shuffle 64, (slice $t, 128, 128),
                                         (lshr $i, 2)),
                                (shuffle 64, (slice $t, 0, 128), $i)))]> {
  let Operands = "y,?,i";
}
def : Sem<["vpermilps"],
          [(bind $t, (op 1)),
           (set (op 0), (lanes 32, $i, (op 2),
              (trunc 32, (lshr $t, (shl (zext 128, (and $i, 3)), 5)))))]> {
  let Operands = "x,x,?";
}
def : Sem<["vpermilps"],
          [(bind $t, (op 1)), (bind $c, (op 2)),
           (bind $lo, (slice $t, 0, 128)), (bind $hi, (slice $t, 128, 128)),
           (set (op 0), (concat
              (lanes 32, $i, (slice $c, 128, 128),
                (trunc 32, (lshr $hi, (shl (zext 128, (and $i, 3)), 5)))),
              (lanes 32, $i, (slice $c, 0, 128),
                (trunc 32, (lshr $lo, (shl (zext 128, (and $i, 3)), 5))))))]> {
  let Operands = "y,y,?";
}
def : Sem<["vpermilpd"],
          [(bind $t, (op 1)),
           (set (op 0), (lanes 64, $i, (op 2),
              (trunc 64, (lshr $t, (shl (zext 128,
                                          (and (lshr $i, 1), 1)), 6)))))]> {
  let Operands = "x,x,?";
}
def : Sem<["vpermilpd"],
          [(bind $t, (op 1)), (bind $c, (op 2)),
           (bind $lo, (slice $t, 0, 128)), (bind $hi, (slice $t, 128, 128)),
           (set (op 0), (concat
              (lanes 64, $i, (slice $c, 128, 128),
                (trunc 64, (lshr $hi, (shl (zext 128,
                                             (and (lshr $i, 1), 1)), 6)))),
              (lanes 64, $i, (slice $c, 0, 128),
                (trunc 64, (lshr $lo, (shl (zext 128,
                                             (and (lshr $i, 1), 1)), 6))))))]> {
  let Operands = "y,y,?";
}

// Blends (the 256-bit vblendps/pd run the legacy semantic on the full
// width: blend uses one selector bit per lane).
def : Sem<["vpblendd"], [(set (op 0), (blend 32, (op 1), (op 2), (op 3)))]>;
def : Sem<["vpblendvb"], [(set (op 0), (blendv 8, (op 1), (op 2), (op 3)))]>;
def : Sem<["vblendvps"], [(set (op 0), (blendv 32, (op 1), (op 2), (op 3)))]>;
def : Sem<["vblendvpd"], [(set (op 0), (blendv 64, (op 1), (op 2), (op 3)))]>;

// Masked moves: vmaskmovps x1, x2 (mask), m / vmaskmovps m, x1 (mask), x2.
class MaskMov<string n, int w> { string Name = n; int Width = w; }
foreach mm = [MaskMov<"vmaskmovps", 32>, MaskMov<"vmaskmovpd", 64>,
              MaskMov<"vpmaskmovd", 32>, MaskMov<"vpmaskmovq", 64>] in {
  def : Sem<[mm.Name], [(set (op 0), (maskload mm.Width, (addr 2), (op 1)))]> {
    let Operands = "?,?,m";
  }
  def : Sem<[mm.Name], [(maskstore mm.Width, (addr 0), (op 1), (op 2))]> {
    let Operands = "m,?,?";
  }
}

// Per-lane shifts; counts >= the lane width give 0 (sign fill for vpsrav).
foreach l = [D, Q] in {
  def : Sem<["vpsllv" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $c, (op 1), (op 2),
                                 (shl $x, $c)))]>;
  def : Sem<["vpsrlv" # l.Suffix],
            [(set (op 0), (lanes l.Width, $x, $c, (op 1), (op 2),
                                 (lshr $x, $c)))]>;
}
def : Sem<["vpsravd"], [(set (op 0), (lanes 32, $x, $c, (op 1), (op 2),
                                            (ashr $x, $c)))]>;

// vtestps/pd: ptest on the sign bits of the lanes.
foreach f = [FP<"s", 32>, FP<"d", 64>] in
  def : Sem<["vtestp" # f.Suffix],
            [(bind $a, (op 0)), (bind $b, (op 1)),
             (set (flag ZF), (eq (lanes f.Width, $x, (and $a, $b),
                                        (testbit $x, !sub(f.Width, 1))), 0)),
             (set (flag CF), (eq (lanes f.Width, $x, (and (not $a), $b),
                                        (testbit $x, !sub(f.Width, 1))), 0)),
             (set (flag OF), (cst 0, 1)), (set (flag SF), (cst 0, 1)),
             (set (flag AF), (cst 0, 1)), (set (flag PF), (cst 0, 1))]>;

//===--- FMA ----------------------------------------------------------------===//
//
// vfmaddNNN: the digits name the operands multiplied and added: 132 is
// op0 * op2 + op1, 213 is op1 * op0 + op2, 231 is op1 * op2 + op0. fmsub
// subtracts the addend, fnmadd negates the product, fnmsub both; negation
// is exact, so each is one fused operation. Scalar forms keep the rest of
// the destination.

class FmaOrder<string n, int a, int b, int c> {
  string Name = n; int A = a; int B = b; int C = c;
}
foreach o = [FmaOrder<"132", 0, 2, 1>, FmaOrder<"213", 1, 0, 2>,
             FmaOrder<"231", 1, 2, 0>] in
foreach f = [FP<"s", 32>, FP<"d", 64>] in {
  defvar w = f.Width;
  def : Sem<["vfmadd" # o.Name # "p" # f.Suffix],
            [(set (op 0), (lanes w, $a, $b, $c, (op o.A), (op o.B), (op o.C),
                                 (fma $a, $b, $c)))]>;
  def : Sem<["vfmsub" # o.Name # "p" # f.Suffix],
            [(set (op 0), (lanes w, $a, $b, $c, (op o.A), (op o.B), (op o.C),
                                 (fma $a, $b, (fneg $c))))]>;
  def : Sem<["vfnmadd" # o.Name # "p" # f.Suffix],
            [(set (op 0), (lanes w, $a, $b, $c, (op o.A), (op o.B), (op o.C),
                                 (fma (fneg $a), $b, $c)))]>;
  def : Sem<["vfnmsub" # o.Name # "p" # f.Suffix],
            [(set (op 0), (lanes w, $a, $b, $c, (op o.A), (op o.B), (op o.C),
                                 (fma (fneg $a), $b, (fneg $c))))]>;
  def : Sem<["vfmadd" # o.Name # "s" # f.Suffix],
            [(set (op 0), (fma (trunc w, (op o.A)), (trunc w, (op o.B)),
                               (trunc w, (op o.C))))]>;
  def : Sem<["vfmsub" # o.Name # "s" # f.Suffix],
            [(set (op 0), (fma (trunc w, (op o.A)), (trunc w, (op o.B)),
                               (fneg (trunc w, (op o.C)))))]>;
  def : Sem<["vfnmadd" # o.Name # "s" # f.Suffix],
            [(set (op 0), (fma (fneg (trunc w, (op o.A))), (trunc w, (op o.B)),
                               (trunc w, (op o.C))))]>;
  def : Sem<["vfnmsub" # o.Name # "s" # f.Suffix],
            [(set (op 0), (fma (fneg (trunc w, (op o.A))), (trunc w, (op o.B)),
                               (fneg (trunc w, (op o.C)))))]>;
}

//===--- SSE4.2 crc32, F16C -------------------------------------------------===//

def : Sem<["crc32"], [(set (op 0), (zextto 0, (crc32c (trunc 32, (op 0)),
                                                      (op 1))))]>;
// Half-precision lanes in the low half of the source / destination.
def : Sem<["vcvtph2ps"], [(set (op 0), (lanes 16, $x, (slice (op 1), 0, 64),
                                              (fpconv 32, $x)))]> {
  let Operands = "x,?";
}
def : Sem<["vcvtph2ps"], [(set (op 0), (lanes 16, $x, (op 1),
                                              (fpconv 32, $x)))]> {
  let Operands = "y,?";
}
def : Sem<["vcvtps2ph"], [(bind $i, (op 2)),
                          (set (op 0), (lanes 32, $x, (op 1),
                                              (fptohalf $i, $x)))]> {
  let Operands = "m,?,i";
}
def : Sem<["vcvtps2ph"], [(bind $i, (op 2)),
                          (set (op 0), (zext 128, (lanes 32, $x, (op 1),
                                                         (fptohalf $i, $x))))]>;

//===--- BMI1 / BMI2 ---------------------------------------------------------===//
//
// VEX-encoded GPR instructions. Flags the manual leaves undefined (AF, PF,
// and SF for bextr) get the values of the logic flag computation.

def : Sem<["andn"], [(bind $r, (and (not (op 1)), (op 2))),
                     (flags F_logic, $r), (set (op 0), $r)]>;
def : Sem<["blsi"], [(bind $s, (op 1)), (bind $r, (and $s, (neg $s))),
                     (flags F_logic, $r), (set (flag CF), (ne $s, 0)),
                     (set (op 0), $r)]>;
def : Sem<["blsr"], [(bind $s, (op 1)), (bind $r, (and $s, (sub $s, 1))),
                     (flags F_logic, $r), (set (flag CF), (eq $s, 0)),
                     (set (op 0), $r)]>;
def : Sem<["blsmsk"], [(bind $s, (op 1)), (bind $r, (xor $s, (sub $s, 1))),
                       (flags F_logic, $r), (set (flag CF), (eq $s, 0)),
                       (set (flag ZF), (cst 0, 1)), (set (op 0), $r)]>;
// bextr: start in control[7:0], length in control[15:8]; a shift by the
// width or more gives 0, so a length >= the width keeps every bit.
def : Sem<["bextr"], [(bind $c, (op 2)),
                      (bind $st, (zextto 0, (trunc 8, $c))),
                      (bind $len, (zextto 0, (trunc 8, (lshr $c, 8)))),
                      (bind $r, (and (lshr (op 1), $st),
                                     (sub (shl (cst 1, (op 1)), $len), 1))),
                      (flags F_logic, $r), (set (op 0), $r)]>;
// bzhi: clear the bits from index control[7:0] up; CF if the index is
// beyond the operand.
def : Sem<["bzhi"], [(bind $s, (op 1)), (bind $n, (zextto 0, (trunc 8, (op 2)))),
                     (bind $r, (select (ult $n, (wbits 0)),
                                       (and $s, (sub (shl (cst 1, $s), $n), 1)),
                                       $s)),
                     (flags F_logic, $r), (set (flag CF), (ult (sub (wbits 0), 1), $n)),
                     (set (op 0), $r)]>;
def : Sem<["pdep"], [(set (op 0), (pdep (op 1), (op 2)))]>;
def : Sem<["pext"], [(set (op 0), (pext (op 1), (op 2)))]>;
// Shifts and rotate without flags; counts masked like the legacy ones.
def : Sem<["shlx"], [(set (op 0), (shl (op 1), (shcount (op 2))))]>;
def : Sem<["shrx"], [(set (op 0), (lshr (op 1), (shcount (op 2))))]>;
def : Sem<["sarx"], [(set (op 0), (ashr (op 1), (shcount (op 2))))]>;
def : Sem<["rorx"], [(set (op 0), (ror (op 1), (shcount (op 2))))]>;
// mulx hi, lo, src: rdx * src without flags; hi wins if both are the same.
def : Sem<["mulx"], [(bind $a, (acc RDX)), (bind $b, (op 2)),
                     (set (op 1), (mul $a, $b)),
                     (set (op 0), (umulhi $a, $b))]>;

//===--- String instructions (one iteration) --------------------------------===//
//
// The lifter wraps rep/repe/repne forms in a loop over rcx. DF is assumed
// clear (the ABI state at calls): cld is a no-op and std has no semantics.
// These come last: movsd/cmpsd share mnemonics with SSE forms, which have
// operand patterns; the string forms have no visible operands.

def : Sem<["cld"], []>;
foreach s = [B, W, D, Q] in {
  defvar n = !div(s.Width, 8);
  def : Sem<["movs" # s.Suffix],
            [(bind $v, (load s.Width, (gpr RSI))), (store (gpr RDI), $v),
             (set (gpr RSI), (add (gpr RSI), n)),
             (set (gpr RDI), (add (gpr RDI), n))]>;
  def : Sem<["stos" # s.Suffix],
            [(store (gpr RDI), (reg RAX, s.Width)),
             (set (gpr RDI), (add (gpr RDI), n))]>;
  def : Sem<["lods" # s.Suffix],
            [(set (reg RAX, s.Width), (load s.Width, (gpr RSI))),
             (set (gpr RSI), (add (gpr RSI), n))]>;
  def : Sem<["cmps" # s.Suffix],
            [(flags F_sub, (load s.Width, (gpr RSI)),
                           (load s.Width, (gpr RDI))),
             (set (gpr RSI), (add (gpr RSI), n)),
             (set (gpr RDI), (add (gpr RDI), n))]>;
  def : Sem<["scas" # s.Suffix],
            [(flags F_sub, (reg RAX, s.Width), (load s.Width, (gpr RDI))),
             (set (gpr RDI), (add (gpr RDI), n))]>;
}
