//===- AArch64Semantics.td - AArch64 integer instruction semantics --------===//
//
// Reference: Arm ARM (A64 pseudocode). Keyed on LLVM MC opcode names; operand
// numbers are MC operand indices (see `llvm-mc -show-inst`). Every form here
// is differentially tested under Unicorn (kraftwerk-difftest --arch=aarch64).
//
//===----------------------------------------------------------------------===//

include "kraftwerk/Target/AArch64/SemanticsBase.td"
include "AArch64NEON.td"

//===--- Add / subtract --------------------------------------------------===//

// Operand 2 forms: ri (imm12, lsl #0/#12 in imm 3), rs (shifted register),
// rx (extended register); rx64 is the 64-bit form with uxtx/sxtx.
multiclass AddSubForm<string w, string sfx, dag operand> {
  def : Sem<["ADD"#w#sfx], [(bind $b, operand), (set (op 0), (add (op 1), $b))]>;
  def : Sem<["SUB"#w#sfx], [(bind $b, operand), (set (op 0), (sub (op 1), $b))]>;
  def : Sem<["ADDS"#w#sfx], [(bind $a, (op 1)), (bind $b, operand),
                             (nzcv F_add, $a, $b), (set (op 0), (add $a, $b))]>;
  def : Sem<["SUBS"#w#sfx], [(bind $a, (op 1)), (bind $b, operand),
                             (nzcv F_sub, $a, $b), (set (op 0), (sub $a, $b))]>;
}
foreach w = ["W", "X"] in {
  defm : AddSubForm<w, "ri", (shl (imm 2), (imm 3))>;
  defm : AddSubForm<w, "rs", (shifted 2)>;
  defm : AddSubForm<w, "rx", (extended 2)>;
}
defm : AddSubForm<"X", "rx64", (extended 2)>;

// With carry: ADC a + b + C; SBC a - b - !C (a + ~b + C).
foreach w = ["W", "X"] in {
  def : Sem<["ADC"#w#"r"], [(set (op 0), (add (add (op 1), (op 2)),
                                               (zextw (flag C))))]>;
  def : Sem<["SBC"#w#"r"], [(set (op 0), (sub (sub (op 1), (op 2)),
                                               (zextw (not (flag C)))))]>;
  def : Sem<["ADCS"#w#"r"], [(bind $a, (op 1)), (bind $b, (op 2)),
                             (bind $c, (flag C)), (nzcv F_adc, $a, $b, $c),
                             (set (op 0), (add (add $a, $b), (zextw $c)))]>;
  def : Sem<["SBCS"#w#"r"], [(bind $a, (op 1)), (bind $b, (op 2)),
                             (bind $c, (not (flag C))), (nzcv F_sbb, $a, $b, $c),
                             (set (op 0), (sub (sub $a, $b), (zextw $c)))]>;
}

//===--- Logical ---------------------------------------------------------===//

foreach w = ["W", "X"] in {
  def : Sem<["AND"#w#"ri"], [(set (op 0), (and (op 1), (logimm 2)))]>;
  def : Sem<["ORR"#w#"ri"], [(set (op 0), (or (op 1), (logimm 2)))]>;
  def : Sem<["EOR"#w#"ri"], [(set (op 0), (xor (op 1), (logimm 2)))]>;
  def : Sem<["ANDS"#w#"ri"], [(bind $r, (and (op 1), (logimm 2))),
                              (nzcv F_logic, $r), (set (op 0), $r)]>;
  def : Sem<["AND"#w#"rs"], [(set (op 0), (and (op 1), (shifted 2)))]>;
  def : Sem<["ORR"#w#"rs"], [(set (op 0), (or (op 1), (shifted 2)))]>;
  def : Sem<["EOR"#w#"rs"], [(set (op 0), (xor (op 1), (shifted 2)))]>;
  def : Sem<["BIC"#w#"rs"], [(set (op 0), (and (op 1), (not (shifted 2))))]>;
  def : Sem<["ORN"#w#"rs"], [(set (op 0), (or (op 1), (not (shifted 2))))]>;
  def : Sem<["EON"#w#"rs"], [(set (op 0), (xor (op 1), (not (shifted 2))))]>;
  def : Sem<["ANDS"#w#"rs"], [(bind $r, (and (op 1), (shifted 2))),
                              (nzcv F_logic, $r), (set (op 0), $r)]>;
  def : Sem<["BICS"#w#"rs"], [(bind $r, (and (op 1), (not (shifted 2)))),
                              (nzcv F_logic, $r), (set (op 0), $r)]>;
}

//===--- Moves, bitfields, shifts ----------------------------------------===//

foreach w = ["W", "X"] in {
  def : Sem<["MOVZ"#w#"i"], [(set (op 0), (movz 1))]>;
  def : Sem<["MOVN"#w#"i"], [(set (op 0), (movn 1))]>;
  def : Sem<["MOVK"#w#"i"], [(set (op 0), (movk 1))]>;
  def : Sem<["UBFM"#w#"ri"], [(set (op 0), (ubfm 1))]>;
  def : Sem<["SBFM"#w#"ri"], [(set (op 0), (sbfm 1))]>;
  def : Sem<["BFM"#w#"ri"], [(set (op 0), (bfm 2))]>;
  def : Sem<["EXTR"#w#"rri"], [(set (op 0), (extr 1))]>;
  def : Sem<["LSLV"#w#"r"], [(set (op 0), (shl (op 1), (shcount (op 2))))]>;
  def : Sem<["LSRV"#w#"r"], [(set (op 0), (lshr (op 1), (shcount (op 2))))]>;
  def : Sem<["ASRV"#w#"r"], [(set (op 0), (ashr (op 1), (shcount (op 2))))]>;
  def : Sem<["RORV"#w#"r"], [(set (op 0), (ror (op 1), (shcount (op 2))))]>;
  def : Sem<["CLZ"#w#"r"], [(set (op 0), (ctlz (op 1)))]>;
  def : Sem<["CLS"#w#"r"], [(set (op 0), (cls (op 1)))]>;
  def : Sem<["RBIT"#w#"r"], [(set (op 0), (rbit (op 1)))]>;
  def : Sem<["REV"#w#"r"], [(set (op 0), (bswap (op 1)))]>;
  def : Sem<["REV16"#w#"r"], [(set (op 0), (revlanes 16, (op 1)))]>;
}
def : Sem<["REV32Xr"], [(set (op 0), (revlanes 32, (op 1)))]>;

//===--- Multiply / divide -----------------------------------------------===//

foreach w = ["W", "X"] in {
  def : Sem<["MADD"#w#"rrr"], [(set (op 0), (add (op 3), (mul (op 1), (op 2))))]>;
  def : Sem<["MSUB"#w#"rrr"], [(set (op 0), (sub (op 3), (mul (op 1), (op 2))))]>;
  def : Sem<["SDIV"#w#"r"], [(set (op 0), (sdiva (op 1), (op 2)))]>;
  def : Sem<["UDIV"#w#"r"], [(set (op 0), (udiva (op 1), (op 2)))]>;
}
def : Sem<["SMADDLrrr"], [(set (op 0), (add (op 3), (mul (sext 64, (op 1)),
                                                         (sext 64, (op 2)))))]>;
def : Sem<["SMSUBLrrr"], [(set (op 0), (sub (op 3), (mul (sext 64, (op 1)),
                                                         (sext 64, (op 2)))))]>;
def : Sem<["UMADDLrrr"], [(set (op 0), (add (op 3), (mul (zext 64, (op 1)),
                                                         (zext 64, (op 2)))))]>;
def : Sem<["UMSUBLrrr"], [(set (op 0), (sub (op 3), (mul (zext 64, (op 1)),
                                                         (zext 64, (op 2)))))]>;
def : Sem<["SMULHrr"], [(set (op 0), (smulhi (op 1), (op 2)))]>;
def : Sem<["UMULHrr"], [(set (op 0), (umulhi (op 1), (op 2)))]>;

//===--- Conditional select and compare ----------------------------------===//

foreach w = ["W", "X"] in {
  def : Sem<["CSEL"#w#"r"], [(set (op 0), (select (cond 3), (op 1), (op 2)))]>;
  def : Sem<["CSINC"#w#"r"], [(set (op 0), (select (cond 3), (op 1),
                                                   (add (op 2), 1)))]>;
  def : Sem<["CSINV"#w#"r"], [(set (op 0), (select (cond 3), (op 1),
                                                   (not (op 2))))]>;
  def : Sem<["CSNEG"#w#"r"], [(set (op 0), (select (cond 3), (op 1),
                                                   (neg (op 2))))]>;
  def : Sem<["CCMP"#w#"i"], [(ccmp (cond 3), F_sub, (op 0), (imm 1), 2)]>;
  def : Sem<["CCMP"#w#"r"], [(ccmp (cond 3), F_sub, (op 0), (op 1), 2)]>;
  def : Sem<["CCMN"#w#"i"], [(ccmp (cond 3), F_add, (op 0), (imm 1), 2)]>;
  def : Sem<["CCMN"#w#"r"], [(ccmp (cond 3), F_add, (op 0), (op 1), 2)]>;
}

//===--- PC-relative addresses and branches ------------------------------===//

def : Sem<["ADR"], [(set (op 0), (adr 1))]>;
def : Sem<["ADRP"], [(set (op 0), (adrp 1))]>;
def : Sem<["B"], [(jump (pcrel 0))]>;
def : Sem<["Bcc"], [(branch (cond 0), (pcrel 1))]>;
def : Sem<["BL"], [(call (pcrel 0))]>;
// Pointer-authenticated indirect branches/calls (arm64e): operand 0 is the
// target register; with PAC keys absent, authentication succeeds.
def : Sem<["BR", "BRAA", "BRAAZ", "BRAB", "BRABZ"], [(jump (op 0))]>;
def : Sem<["BLR", "BLRAA", "BLRAAZ", "BLRAB", "BLRABZ"], [(call (op 0))]>;
// Returns end the lifted function whatever the target register holds (as
// x86 `ret` does with the stack slot). With PAC keys absent, retaa/retab
// authenticate successfully.
def : Sem<["RET", "RETAA", "RETAB"], [(ret)]>;
foreach w = ["W", "X"] in {
  def : Sem<["CBZ"#w], [(branch (eq (op 0), 0), (pcrel 1))]>;
  def : Sem<["CBNZ"#w], [(branch (ne (op 0), 0), (pcrel 1))]>;
  def : Sem<["TBZ"#w], [(branch (not (testbit (op 0), (imm 1))), (pcrel 2))]>;
  def : Sem<["TBNZ"#w], [(branch (testbit (op 0), (imm 1)), (pcrel 2))]>;
}

//===--- Loads and stores ------------------------------------------------===//

// Name stem, access size in bytes; the register width comes from operand
// Rt. Forms: ui (unsigned offset scaled by size), i (unscaled, ldur/stur),
// pre/post (writeback; operand 0 is the written-back base), roX/roW
// (register offset), l (literal, loads only).
multiclass LoadZ<string ld, string ldur, int size> {
  defvar nb = !mul(size, 8);
  def : Sem<[ld#"ui"], [(set (op 0), (zextto 0, (load nb,
                            (add (op 1), (immx 2, size)))))]>;
  def : Sem<[ldur#"i"], [(set (op 0), (zextto 0, (load nb,
                            (add (op 1), (immx 2, 1)))))]>;
  def : Sem<[ld#"pre"], [(bind $a, (add (op 2), (immx 3, 1))),
                         (set (op 1), (zextto 1, (load nb, $a))),
                         (set (op 0), $a)]>;
  def : Sem<[ld#"post"], [(bind $a, (op 2)),
                          (set (op 1), (zextto 1, (load nb, $a))),
                          (set (op 0), (add $a, (immx 3, 1)))]>;
  def : Sem<[ld#"roX", ld#"roW"], [(set (op 0), (zextto 0, (load nb,
                            (add (op 1), (roff 2, size)))))]>;
}
multiclass LoadS<string ld, string ldur, int size> {
  defvar nb = !mul(size, 8);
  def : Sem<[ld#"ui"], [(set (op 0), (sextto 0, (load nb,
                            (add (op 1), (immx 2, size)))))]>;
  def : Sem<[ldur#"i"], [(set (op 0), (sextto 0, (load nb,
                            (add (op 1), (immx 2, 1)))))]>;
  def : Sem<[ld#"pre"], [(bind $a, (add (op 2), (immx 3, 1))),
                         (set (op 1), (sextto 1, (load nb, $a))),
                         (set (op 0), $a)]>;
  def : Sem<[ld#"post"], [(bind $a, (op 2)),
                          (set (op 1), (sextto 1, (load nb, $a))),
                          (set (op 0), (add $a, (immx 3, 1)))]>;
  def : Sem<[ld#"roX", ld#"roW"], [(set (op 0), (sextto 0, (load nb,
                            (add (op 1), (roff 2, size)))))]>;
}
multiclass Store<string st, string stur, int size> {
  defvar nb = !mul(size, 8);
  def : Sem<[st#"ui"], [(store (add (op 1), (immx 2, size)),
                               (trunc nb, (op 0)))]>;
  def : Sem<[stur#"i"], [(store (add (op 1), (immx 2, 1)),
                                (trunc nb, (op 0)))]>;
  def : Sem<[st#"pre"], [(bind $a, (add (op 2), (immx 3, 1))),
                         (store $a, (trunc nb, (op 1))), (set (op 0), $a)]>;
  def : Sem<[st#"post"], [(bind $a, (op 2)),
                          (store $a, (trunc nb, (op 1))),
                          (set (op 0), (add $a, (immx 3, 1)))]>;
  def : Sem<[st#"roX", st#"roW"], [(store (add (op 1), (roff 2, size)),
                                          (trunc nb, (op 0)))]>;
}
defm : LoadZ<"LDRX", "LDURX", 8>;
defm : LoadZ<"LDRW", "LDURW", 4>;
defm : LoadZ<"LDRHH", "LDURHH", 2>;
defm : LoadZ<"LDRBB", "LDURBB", 1>;
defm : LoadZ<"LDRB", "LDURB", 1>;
defm : LoadZ<"LDRH", "LDURH", 2>;
defm : LoadZ<"LDRS", "LDURS", 4>;
defm : LoadZ<"LDRD", "LDURD", 8>;
defm : LoadZ<"LDRQ", "LDURQ", 16>;
defm : LoadS<"LDRSW", "LDURSW", 4>;
defm : LoadS<"LDRSHX", "LDURSHX", 2>;
defm : LoadS<"LDRSHW", "LDURSHW", 2>;
defm : LoadS<"LDRSBX", "LDURSBX", 1>;
defm : LoadS<"LDRSBW", "LDURSBW", 1>;
defm : Store<"STRX", "STURX", 8>;
defm : Store<"STRW", "STURW", 4>;
defm : Store<"STRHH", "STURHH", 2>;
defm : Store<"STRBB", "STURBB", 1>;
defm : Store<"STRB", "STURB", 1>;
defm : Store<"STRH", "STURH", 2>;
defm : Store<"STRS", "STURS", 4>;
defm : Store<"STRD", "STURD", 8>;
defm : Store<"STRQ", "STURQ", 16>;
multiclass Literal<string name, int nb> {
  def : Sem<[name], [(set (op 0), (load nb, (pcrel 1)))]>;
}
defm : Literal<"LDRXl", 64>;
defm : Literal<"LDRWl", 32>;
defm : Literal<"LDRSl", 32>;
defm : Literal<"LDRDl", 64>;
defm : Literal<"LDRQl", 128>;
def : Sem<["LDRSWl"], [(set (op 0), (sext 64, (load 32, (pcrel 1))))]>;

// Pairs: Rt, Rt2, Rn, imm7 (scaled); pre/post: wb, Rt, Rt2, Rn, imm7.
multiclass Pair<string stem, int size, bit signed> {
  defvar nb = !mul(size, 8);
  defvar ld = !if(signed, [(set (op 0), (sext 64, (load nb, $a))),
                           (set (op 1), (sext 64, (load nb, (add $a, size))))],
                          [(set (op 0), (load nb, $a)),
                           (set (op 1), (load nb, (add $a, size)))]);
  defvar ldwb = !if(signed, [(set (op 1), (sext 64, (load nb, $a))),
                             (set (op 2), (sext 64, (load nb, (add $a, size))))],
                            [(set (op 1), (load nb, $a)),
                             (set (op 2), (load nb, (add $a, size)))]);
  def : Sem<!if(signed, ["LDP"#stem#"i"], ["LDP"#stem#"i", "LDNP"#stem#"i"]),
            !listconcat([(bind $a, (add (op 2), (immx 3, size)))], ld)>;
  def : Sem<["LDP"#stem#"pre"],
            !listconcat([(bind $a, (add (op 3), (immx 4, size)))], ldwb,
                        [(set (op 0), $a)])>;
  def : Sem<["LDP"#stem#"post"],
            !listconcat([(bind $a, (op 3))], ldwb,
                        [(set (op 0), (add $a, (immx 4, size)))])>;
  if !not(signed) then {
    def : Sem<["STP"#stem#"i", "STNP"#stem#"i"],
              [(bind $a, (add (op 2), (immx 3, size))),
               (store $a, (op 0)), (store (add $a, size), (op 1))]>;
    def : Sem<["STP"#stem#"pre"],
              [(bind $a, (add (op 3), (immx 4, size))),
               (store $a, (op 1)), (store (add $a, size), (op 2)),
               (set (op 0), $a)]>;
    def : Sem<["STP"#stem#"post"],
              [(bind $a, (op 3)),
               (store $a, (op 1)), (store (add $a, size), (op 2)),
               (set (op 0), (add $a, (immx 4, size)))]>;
  }
}
defm : Pair<"X", 8, 0>;
defm : Pair<"W", 4, 0>;
defm : Pair<"S", 4, 0>;
defm : Pair<"D", 8, 0>;
defm : Pair<"Q", 16, 0>;
defm : Pair<"SW", 4, 1>;

// Acquire/release and exclusive accesses: single-threaded semantics (a
// store-exclusive always succeeds and writes status 0).
multiclass Exclusive<string n, int nb> {
  def : Sem<["LDAR"#n, "LDXR"#n, "LDAXR"#n, "LDAPR"#n],
            [(set (op 0), (zextto 0, (load nb, (op 1))))]>;
  def : Sem<["STLR"#n], [(store (op 1), (trunc nb, (op 0)))]>;
  def : Sem<["STXR"#n, "STLXR"#n], [(store (op 2), (trunc nb, (op 1))),
                                    (set (op 0), (cst 0, 32))]>;
}
defm : Exclusive<"X", 64>;
defm : Exclusive<"W", 32>;
defm : Exclusive<"H", 16>;
defm : Exclusive<"B", 8>;

// Prefetches have no architectural effect.
def : Sem<["PRFMui", "PRFMroX", "PRFMroW", "PRFUMi", "PRFMl"], []>;

//===--- System ----------------------------------------------------------===//

// Hints (incl. BTI) and barriers have no effect on single-threaded user
// code; pointer authentication with absent keys is the identity.
def : Sem<["NOP", "HINT", "DMB", "DSB", "ISB", "CLREX", "PACIASP", "PACIBSP",
           "AUTIASP", "AUTIBSP", "PACIAZ", "PACIBZ", "AUTIAZ", "AUTIBZ",
           "XPACLRI",
           "PACIA", "PACIB", "PACDA", "PACDB",
           "PACIZA", "PACIZB", "PACDZA", "PACDZB",
           "AUTIA", "AUTIB", "AUTDA", "AUTDB",
           "AUTIZA", "AUTIZB", "AUTDZA", "AUTDZB",
           "XPACI", "XPACD"], []>;
// Pointer-authenticated loads (arm64e): 64-bit load with 8-byte scaled simm9.
def : Sem<["LDRAAindexed", "LDRABindexed"],
          [(set (op 0), (load 64, (add (op 1), (immx 2, 8))))]>;
def : Sem<["LDRAAwriteback", "LDRABwriteback"],
          [(bind $a, (add (op 2), (immx 3, 8))),
           (set (op 1), (load 64, $a)),
           (set (op 0), $a)]>;
def : Sem<["BRK", "UDF", "HLT"], [(trap)]>;
def : Sem<["MRS"], [(set (op 0), (mrs 1))]>;
def : Sem<["MSR"], [(msr 0, (op 1))]>;

//===--- FP/SIMD moves and the popcount idiom ------------------------------===//

// fmov between general and FP registers: bit copies (writes to s/d zero the
// rest of v).
def : Sem<["FMOVWSr", "FMOVSWr", "FMOVXDr", "FMOVDXr"], [(set (op 0), (op 1))]>;
// Population count per byte and the sum over the bytes (cnt + addv is how
// compilers count bits without FEAT_CSSC).
def : Sem<["CNTv8i8", "CNTv16i8"],
          [(set (op 0), (lanes 8, $x, (op 1), (ctpop $x)))]>;
def : Sem<["ADDVv8i8v", "ADDVv16i8v"], [(set (op 0), (hadd 8, (op 1)))]>;
// ARMv8.2 SHA-3 vector instructions (EOR3, BCAX, RAX1, XAR).
def : Sem<["EOR3"], [(set (op 0), (xor (xor (op 1), (op 2)), (op 3)))]>;
def : Sem<["BCAX"], [(set (op 0), (xor (op 1), (and (op 2), (not (op 3)))))]>;
def : Sem<["RAX1"],
          [(bind $r, (lanes 64, $x, (op 2), (ror $x, (cst 63, 64)))),
           (set (op 0), (xor (op 1), $r))]>;
def : Sem<["XAR"],
          [(bind $x, (xor (op 1), (op 2))),
           (set (op 0), (lanes 64, $l, $x, (ror $l, (immx 3, 1))))]>;
// ARMv8 Crypto Extension (AES and 64-bit polynomial multiply).
def : Sem<["AESErr"],
          [(set (op 0), (opaque "a64_aese", 128, (op 1), (op 2)))]>;
def : Sem<["AESDrr"],
          [(set (op 0), (opaque "a64_aesd", 128, (op 1), (op 2)))]>;
def : Sem<["AESMCrr"],
          [(set (op 0), (opaque "a64_aesmc", 128, (op 1)))]>;
def : Sem<["AESIMCrr"],
          [(set (op 0), (opaque "a64_aesimc", 128, (op 1)))]>;
def : Sem<["PMULLv1i64"],
          [(set (op 0), (opaque "a64_pmull", 128, (op 1), (op 2)))]>;
def : Sem<["PMULLv2i64"],
          [(set (op 0), (opaque "a64_pmull", 128,
                                (slice (op 1), 64, 64),
                                (slice (op 2), 64, 64)))]>;

//===--- System calls ------------------------------------------------------===//

// Linux/Android: mach.syscall(x8; x0-x5) -> x0, memory; other registers
// are preserved by the kernel.
def : Sem<["SVC"], [(svc 0)]>;

//===--- LSE atomics (single-threaded semantics) ---------------------------===//

// Operands: Rt (old value out; xzr for the st* forms), Rs, Rn. The value is
// read, combined with Rs at the access width and written back; Rt gets the
// old value zero-extended. Acquire/release variants (A, L, AL) behave the
// same in a single thread.
multiclass RMWWidth<string name, string w, int nb, dag expr> {
  foreach o = ["", "A", "L", "AL"] in
    def : Sem<[name#o#w], [(bind $old, (load nb, (op 2))),
                           (bind $s, (trunc nb, (op 1))),
                           (store (op 2), expr),
                           (set (op 0), (zextto 0, $old))]>;
}
multiclass RMW<string name, dag expr> {
  defm : RMWWidth<name, "X", 64, expr>;
  defm : RMWWidth<name, "W", 32, expr>;
  defm : RMWWidth<name, "H", 16, expr>;
  defm : RMWWidth<name, "B", 8, expr>;
}
defm : RMW<"SWP", (id $s)>;
defm : RMW<"LDADD", (add $old, $s)>;
defm : RMW<"LDCLR", (and $old, (not $s))>;
defm : RMW<"LDEOR", (xor $old, $s)>;
defm : RMW<"LDSET", (or $old, $s)>;
defm : RMW<"LDSMAX", (smax $old, $s)>;
defm : RMW<"LDSMIN", (smin $old, $s)>;
defm : RMW<"LDUMAX", (umax $old, $s)>;
defm : RMW<"LDUMIN", (umin $old, $s)>;

// Compare and swap: Rs (old value out), Rs (expected), Rt (new), Rn. The
// store writes the old value back when the comparison fails (the same
// memory contents in a single thread).
multiclass CASWidth<string w, int nb> {
  foreach o = ["", "A", "L", "AL"] in
    def : Sem<["CAS"#o#w], [(bind $old, (load nb, (op 3))),
                            (bind $hit, (eq $old, (trunc nb, (op 1)))),
                            (store (op 3), (select $hit, (trunc nb, (op 2)),
                                                   $old)),
                            (set (op 0), (zextto 0, $old))]>;
}
defm : CASWidth<"X", 64>;
defm : CASWidth<"W", 32>;
defm : CASWidth<"H", 16>;
defm : CASWidth<"B", 8>;

//===--- Scalar floating point (FPCR = 0) ----------------------------------===//

// Arithmetic rounds to nearest even; NaN payloads follow the host where
// they differ (the difftest compares NaN results as NaN).
multiclass FPType<string t, int w> {
  def : Sem<["FADD"#t#"rr"], [(set (op 0), (fadd (op 1), (op 2)))]>;
  def : Sem<["FSUB"#t#"rr"], [(set (op 0), (fsub (op 1), (op 2)))]>;
  def : Sem<["FMUL"#t#"rr"], [(set (op 0), (fmul (op 1), (op 2)))]>;
  def : Sem<["FDIV"#t#"rr"], [(set (op 0), (fdiv (op 1), (op 2)))]>;
  def : Sem<["FNMUL"#t#"rr"], [(set (op 0), (fneg (fmul (op 1), (op 2))))]>;
  def : Sem<["FMIN"#t#"rr"], [(set (op 0), (fmina (op 1), (op 2)))]>;
  def : Sem<["FMAX"#t#"rr"], [(set (op 0), (fmaxa (op 1), (op 2)))]>;
  def : Sem<["FMINNM"#t#"rr"], [(set (op 0), (fminnm (op 1), (op 2)))]>;
  def : Sem<["FMAXNM"#t#"rr"], [(set (op 0), (fmaxnm (op 1), (op 2)))]>;
  def : Sem<["FSQRT"#t#"r"], [(set (op 0), (fsqrt (op 1)))]>;
  def : Sem<["FABS"#t#"r"], [(set (op 0), (fabs (op 1)))]>;
  def : Sem<["FNEG"#t#"r"], [(set (op 0), (fneg (op 1)))]>;
  // Fused: one rounding; negating an operand is exact.
  def : Sem<["FMADD"#t#"rrr"], [(set (op 0), (fma (op 1), (op 2), (op 3)))]>;
  def : Sem<["FMSUB"#t#"rrr"],
            [(set (op 0), (fma (fneg (op 1)), (op 2), (op 3)))]>;
  def : Sem<["FNMADD"#t#"rrr"],
            [(set (op 0), (fma (fneg (op 1)), (op 2), (fneg (op 3))))]>;
  def : Sem<["FNMSUB"#t#"rrr"],
            [(set (op 0), (fma (op 1), (op 2), (fneg (op 3))))]>;
  // Compares set NZCV (fcmpe only differs in signalling on quiet NaNs).
  def : Sem<["FCMP"#t#"rr", "FCMPE"#t#"rr"], [(fcmpnzcv (op 0), (op 1))]>;
  def : Sem<["FCMP"#t#"ri", "FCMPE"#t#"ri"], [(fcmpnzcv (op 0), (cst 0, w))]>;
  def : Sem<["FCCMP"#t#"rr", "FCCMPE"#t#"rr"],
            [(fccmp (cond 3), (op 0), (op 1), 2)]>;
  def : Sem<["FCSEL"#t#"rrr"], [(set (op 0), (select (cond 3), (op 1), (op 2)))]>;
  def : Sem<["FMOV"#t#"r"], [(set (op 0), (op 1))]>;
  def : Sem<["FMOV"#t#"i"], [(set (op 0), (fpimm 1, w))]>;
  def : Sem<["FRINTN"#t#"r"], [(set (op 0), (frint 0, (op 1)))]>;
  def : Sem<["FRINTM"#t#"r"], [(set (op 0), (frint 1, (op 1)))]>;
  def : Sem<["FRINTP"#t#"r"], [(set (op 0), (frint 2, (op 1)))]>;
  def : Sem<["FRINTZ"#t#"r"], [(set (op 0), (frint 3, (op 1)))]>;
  def : Sem<["FRINTA"#t#"r"], [(set (op 0), (frint 4, (op 1)))]>;
  // frintx/frinti use the FPCR mode: nearest even.
  def : Sem<["FRINTX"#t#"r", "FRINTI"#t#"r"], [(set (op 0), (frint 0, (op 1)))]>;
  def : Sem<["FABD"#w], [(set (op 0), (fabs (fsub (op 1), (op 2))))]>;
}
defm : FPType<"S", 32>;
defm : FPType<"D", 64>;

// Precision conversions (FCVT<dst><src>r).
def : Sem<["FCVTDSr", "FCVTDHr"], [(set (op 0), (fpconv 64, (op 1)))]>;
def : Sem<["FCVTSDr", "FCVTSHr"], [(set (op 0), (fpconv 32, (op 1)))]>;
def : Sem<["FCVTHSr", "FCVTHDr"], [(set (op 0), (fpconv 16, (op 1)))]>;

// Float -> integer: FCVT<mode><S|U>U<W|X><S|D>r, saturating, NaN -> 0;
// fixed point FCVTZ<S|U>S<W|X><S|D>ri. Integer -> float: <S|U>CVTFU<W|X>
// <S|D>ri, fixed point <S|U>CVTFS<W|X><S|D>ri.
multiclass FPToInt<string m, int mode> {
  foreach src = ["S", "D"] in {
    def : Sem<["FCVT"#m#"SUW"#src#"r"], [(set (op 0), (fcvtint 32, 1, mode, (op 1)))]>;
    def : Sem<["FCVT"#m#"SUX"#src#"r"], [(set (op 0), (fcvtint 64, 1, mode, (op 1)))]>;
    def : Sem<["FCVT"#m#"UUW"#src#"r"], [(set (op 0), (fcvtint 32, 0, mode, (op 1)))]>;
    def : Sem<["FCVT"#m#"UUX"#src#"r"], [(set (op 0), (fcvtint 64, 0, mode, (op 1)))]>;
  }
}
defm : FPToInt<"N", 0>;
defm : FPToInt<"M", 1>;
defm : FPToInt<"P", 2>;
defm : FPToInt<"Z", 3>;
defm : FPToInt<"A", 4>;
foreach src = ["S", "D"] in {
  def : Sem<["FCVTZSSW"#src#"ri"], [(set (op 0), (fcvtintfixed 32, 1, (op 1), 2))]>;
  def : Sem<["FCVTZSSX"#src#"ri"], [(set (op 0), (fcvtintfixed 64, 1, (op 1), 2))]>;
  def : Sem<["FCVTZUSW"#src#"ri"], [(set (op 0), (fcvtintfixed 32, 0, (op 1), 2))]>;
  def : Sem<["FCVTZUSX"#src#"ri"], [(set (op 0), (fcvtintfixed 64, 0, (op 1), 2))]>;
}
multiclass IntToFP<string d, int fw> {
  foreach s = ["W", "X"] in {
    def : Sem<["SCVTFU"#s#d#"ri"], [(set (op 0), (itofp fw, 1, (op 1)))]>;
    def : Sem<["UCVTFU"#s#d#"ri"], [(set (op 0), (itofp fw, 0, (op 1)))]>;
    def : Sem<["SCVTFS"#s#d#"ri"], [(set (op 0), (itofpfixed fw, 1, (op 1), 2))]>;
    def : Sem<["UCVTFS"#s#d#"ri"], [(set (op 0), (itofpfixed fw, 0, (op 1), 2))]>;
  }
}
defm : IntToFP<"S", 32>;
defm : IntToFP<"D", 64>;

// Moves between general and the upper half of vector registers, and h.
def : Sem<["FMOVDXHighr"], [(set (op 0), (slice (op 1), 64, 64))]>;
def : Sem<["FMOVXDHighr"], [(set (op 0), (concat (op 1), (slice (op 0), 0, 64)))]>;
def : Sem<["FMOVWHr", "FMOVXHr"], [(set (op 0), (trunc 16, (op 1)))]>;
def : Sem<["FMOVHWr", "FMOVHXr"], [(set (op 0), (zextto 0, (op 1)))]>;

// dc zva and user-level cache maintenance.
def : Sem<["SYSxt"], [(sys 0)]>;

// Compare and swap of a register pair: Rs pair (old value out), Rs pair
// (expected), Rt pair (new), Rn; the first register is the low half, at the
// lower address.
multiclass CASPWidth<string w, int nb> {
  foreach o = ["", "A", "L", "AL"] in
    def : Sem<["CASP"#o#w], [(bind $old, (load nb, (op 3))),
                             (bind $hit, (eq $old, (op 1))),
                             (store (op 3), (select $hit, (op 2), $old)),
                             (set (op 0), $old)]>;
}
defm : CASPWidth<"X", 128>;
defm : CASPWidth<"W", 64>;

// Exclusive pairs (ldxp/stxp loops): single-threaded like ldxr/stxr.
multiclass ExclusivePair<string w, int nb> {
  def : Sem<["LDXP"#w, "LDAXP"#w], [(bind $v, (load !mul(nb, 2), (op 2))),
                                    (set (op 0), (zextto 0, (slice $v, 0, nb))),
                                    (set (op 1), (zextto 1, (slice $v, nb, nb)))]>;
  def : Sem<["STXP"#w, "STLXP"#w], [(store (op 3), (concat (op 2), (op 1))),
                                    (set (op 0), (cst 0, 32))]>;
}
defm : ExclusivePair<"X", 64>;
defm : ExclusivePair<"W", 32>;

// More hints with absent PAC keys / features: identity. chkfeat x16 leaves
// x16 unchanged when no checked feature (GCS) is enabled.
def : Sem<["PACM", "AUTIA1716", "AUTIB1716", "PACIA1716", "PACIB1716",
           "CHKFEAT"], []>;
def : Sem<["XPACI", "XPACD"], [(set (op 0), (op 1))]>;
