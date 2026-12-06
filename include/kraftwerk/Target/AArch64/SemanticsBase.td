//===- SemanticsBase.td - AArch64 instruction semantics spec language ----===//
//
// AArch64 operands, machine state and statements on top of the shared core
// (kraftwerk-tblgen -gen-a64-semantics drives kraftwerk::a64::SemBuilder).
// Operand numbers are MC operand indices; see SemBuilder.h for how
// immediates are decoded.
//
//===----------------------------------------------------------------------===//

include "kraftwerk/Target/Common/SemanticsCore.td"

// Operands. Reads see the state at instruction start.
def op      : SemOp<"op", 0, 0, "setOp">;  // (op N): register or imm (i64)
def imm     : SemOp<"imm">;       // (imm N): immediate at the data width
def immx    : SemOp<"immx">;      // (immx N, SCALE): i64 imm * SCALE
def shifted : SemOp<"shifted">;   // (shifted N): reg N, shift in imm N+1
def extended : SemOp<"extended">; // (extended N): reg N, extend in imm N+1
def logimm  : SemOp<"logimm">;    // (logimm N): bitmask immediate
def roff    : SemOp<"roff">;      // (roff N, SIZE): register offset
def pcrel   : SemOp<"pcrel">;     // (pcrel N): pc + imm * 4
def adr     : SemOp<"adr">;       // (adr N): pc + imm
def adrp    : SemOp<"adrp">;      // (adrp N): page(pc) + imm * 4096
def ubfm    : SemOp<"ubfm">;      // (ubfm N): src N, immr N+1, imms N+2
def sbfm    : SemOp<"sbfm">;
def bfm     : SemOp<"bfm">;       // (bfm N): also reads the old dst, op N-1
def extr    : SemOp<"extr">;      // (extr N): (op N : op N+1) >> imm N+2
def movk    : SemOp<"movk">;      // (movk N): op N with imm16 N+1 << imm N+2
def movz    : SemOp<"movz">;      // (movz N): imm16 N << imm N+1
def movn    : SemOp<"movn">;      // (movn N): ~(imm16 N << imm N+1)
def cond    : SemOp<"cond">;      // (cond N): condition in imm N, as i1
def gpr     : SemOp<"gpr", 0, 0, "setGpr">;   // (gpr R): x0-x30, sp
def flag    : SemOp<"flag", 0, 0, "setFlag">; // (flag F): N, Z, C, V
def tpidr   : SemOp<"tpidr", 0, 0, "setTpidr">;
def mrs     : SemOp<"mrs">;       // (mrs N): system register in imm N
def getnzcv : SemOp<"getNZCV">;   // NZCV as bits 31..28

// AArch64 arithmetic.
def sdiva : ArithOp<"sdivA">;     // x / 0 = 0, INT_MIN / -1 = INT_MIN
def udiva : ArithOp<"udivA">;
def rbit  : SemOp<"rbit">;
def cls   : SemOp<"cls">;
def revlanes : SemOp<"revLanes">; // (revlanes LW, V): bytes reversed per lane

// Statements.
def nzcv    : StmtOp<"nzcv">;     // (nzcv FOP, args...): N Z C V
def ccmp    : StmtOp<"ccmp">;     // (ccmp COND, FOP, A, B, N): else imm N
def setnzcv : StmtOp<"setNZCV">;  // (setnzcv V): low 4 bits, N = bit 3
def msr     : StmtOp<"msr">;      // (msr N, V)

def X0 : Reg<"X0">; def X1 : Reg<"X1">; def X2 : Reg<"X2">;
def X8 : Reg<"X8">; def X16 : Reg<"X16">; def X17 : Reg<"X17">;
def X29 : Reg<"X29">; def X30 : Reg<"X30">; def SP : Reg<"SP">;

def N : FlagK<"N">; def Z : FlagK<"Z">; def C : FlagK<"C">; def V : FlagK<"V">;

// One semantic for the MC opcodes in `Mnemonics`. Candidates for an opcode
// are tried in definition order; `Pred` is a C++ condition over `sb`.
class Sem<list<string> opcodes, list<dag> body> {
  list<string> Mnemonics = opcodes;
  list<dag> Body = body;
  string Pred = "";
}

// Width helpers.
def zextto  : SemOp<"zextto">;    // (zextto N, V): zext/trunc to op N width
def sextto  : SemOp<"sextto">;    // (sextto N, V)
def zextw   : SemOp<"zextw">;     // (zextw V): zext to the data width
def shcount : SemOp<"shcount">;   // (shcount V): V mod data width
def svc     : StmtOp<"svc">;      // (svc N): system call, imm N must be 0
def id      : SemOp<"id">;        // (id V): V (an expression parameter)

// Floating point (FPCR = 0). Scalar ops on bit patterns of s/d registers.
def fmina    : SemOp<"fminA">;     // NaN-propagating, -0 < +0
def fmaxa    : SemOp<"fmaxA">;
def fminnm   : SemOp<"fminnm">;    // quiet NaN loses against a number
def fmaxnm   : SemOp<"fmaxnm">;
def fabs     : SemOp<"fabs">;
def frint    : SemOp<"frint">;     // (frint MODE, F): 0 N, 1 M, 2 P, 3 Z, 4 A
def fcvtint  : SemOp<"fcvtInt">;   // (fcvtint W, SIGNED, MODE, F): saturating
def fcvtintfixed : SemOp<"fcvtIntFixed">; // (fcvtintfixed W, SIGNED, F, N)
def itofp    : SemOp<"itofp">;     // (itofp FW, SIGNED, V)
def itofpfixed : SemOp<"itofpFixed">;  // (itofpfixed FW, SIGNED, V, N)
def fpimm    : SemOp<"fpimm">;     // (fpimm N, W): fmov #imm
def fcmpnzcv : StmtOp<"fcmpNZCV">; // (fcmpnzcv A, B)
def fccmp    : StmtOp<"fccmp">;    // (fccmp COND, A, B, N)
def sys     : StmtOp<"sys">;      // (sys N): dc/ic, operands N..N+4

// Advanced SIMD helpers (see SemBuilder.h).
def lane     : SemOp<"lane">;      // (lane N, LW, M): lane imm M of op N
def bytemask : SemOp<"bytemask">;  // (bytemask N): movi byte mask, i64
def shimm    : SemOp<"shimm">;     // (shimm N, W): imm N << imm N+1
def mslimm   : SemOp<"mslimm">;    // (mslimm N, W): msl form
def deint    : SemOp<"deint">;     // (deint N, EW, V): ldN
def inter    : SemOp<"inter">;     // (inter N, EW, V): stN
def postoff  : SemOp<"postoff">;   // (postoff N, BYTES)
def vshl     : SemOp<"vshl">;      // (vshl LW, A, CNT, SIGNED)
def tbl0     : SemOp<"tbl0">;      // (tbl0 TABLE, IDX)
def tbx      : SemOp<"tbx">;       // (tbx TABLE, IDX, OLD)
def pairwise : SemOp<"pairwise">;  // (pairwise "KIND", LW, A, B)
def reduce   : SemOp<"reduce">;    // (reduce "KIND", LW, A)
def perm     : SemOp<"perm">;      // (perm "KIND", LW, A, B)
def ext      : SemOp<"ext">;       // (ext N): Vd, Vn, Vm, imm
def revin    : SemOp<"revin">;     // (revin CONT, LW, V)
def mask     : SemOp<"mask">;      // (mask LIKE, C): i1 C sign-extended to LIKE's width
def halve    : SemOp<"halve">;     // (halve V): low half of V
def ssatl    : SemOp<"ssatl">;     // (ssatl LIKE, V): signed saturate to LIKE's width
def usatl    : SemOp<"usatl">;     // (usatl LIKE, V): unsigned saturate
def uqhalve  : SemOp<"uqhalve">;   // (uqhalve V): unsigned saturating narrow
def fcmp     : SemOp<"fcmp">;      // (fcmp "PRED", A, B): i1 (oeq, oge, ...)
def opaque   : SemOp<"opaque">;    // (opaque "KIND", W, ARGS...): mach.opaque
