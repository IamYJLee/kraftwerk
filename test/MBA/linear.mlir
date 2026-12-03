// REQUIRES: simba
// RUN: kraftwerk-opt %s -test-linear-mba -split-input-file -verify-diagnostics

// The exact decision procedure for linear MBAs with constants inside the
// bitwise parts (simba::decideLinearEquivalence, used by the MBA pass), on
// each function's two results.

// x ^ K == x + K - 2 * (x & K), for a constant K inside the bitwise parts.
func.func @xor_const(%x: i32) -> (i32, i32) {
  %k = arith.constant 23130 : i32
  %c2 = arith.constant 2 : i32
  %a = arith.xori %x, %k : i32
  %s = arith.addi %x, %k : i32
  %m = arith.andi %x, %k : i32
  %d = arith.muli %m, %c2 : i32
  %b = arith.subi %s, %d : i32
  // expected-remark @below {{linear: equal}}
  return %a, %b : i32, i32
}

// -----

// One bit of the mask changed: different.
func.func @xor_const_wrong(%x: i32) -> (i32, i32) {
  %k = arith.constant 23130 : i32
  %k2 = arith.constant 23131 : i32
  %c2 = arith.constant 2 : i32
  %a = arith.xori %x, %k : i32
  %s = arith.addi %x, %k : i32
  %m = arith.andi %x, %k2 : i32
  %d = arith.muli %m, %c2 : i32
  %b = arith.subi %s, %d : i32
  // expected-remark @below {{linear: different}}
  return %a, %b : i32, i32
}

// -----

// The high bits wrap: 2^31 * (x & 3) == 2^31 * (x & 1) at 32 bits (bit 1
// lands on 2^32), but 2^30 * (x & 3) != 2^30 * (x & 1).
func.func @wrap_equal(%x: i32) -> (i32, i32) {
  %h = arith.constant -2147483648 : i32
  %c3 = arith.constant 3 : i32
  %c1 = arith.constant 1 : i32
  %m3 = arith.andi %x, %c3 : i32
  %m1 = arith.andi %x, %c1 : i32
  %a = arith.muli %m3, %h : i32
  %b = arith.muli %m1, %h : i32
  // expected-remark @below {{linear: equal}}
  return %a, %b : i32, i32
}

// -----

func.func @wrap_different(%x: i32) -> (i32, i32) {
  %h = arith.constant 1073741824 : i32
  %c3 = arith.constant 3 : i32
  %c1 = arith.constant 1 : i32
  %m3 = arith.andi %x, %c3 : i32
  %m1 = arith.andi %x, %c1 : i32
  %a = arith.muli %m3, %h : i32
  %b = arith.muli %m1, %h : i32
  // expected-remark @below {{linear: different}}
  return %a, %b : i32, i32
}

// -----

// A constant and its complement as masks, at 64 bits:
// (x & K) + (x & ~K) + y == x + y.
func.func @split_mask(%x: i64, %y: i64) -> (i64, i64) {
  %k = arith.constant 1000129695 : i64
  %nk = arith.constant -1000129696 : i64
  %a1 = arith.andi %x, %k : i64
  %a2 = arith.andi %x, %nk : i64
  %a3 = arith.addi %a1, %a2 : i64
  %a = arith.addi %a3, %y : i64
  %b = arith.addi %x, %y : i64
  // expected-remark @below {{linear: equal}}
  return %a, %b : i64, i64
}

// -----

// A shift is an opaque variable: the same shift on both sides is equal.
func.func @opaque_equal(%x: i32, %y: i32) -> (i32, i32) {
  %c3 = arith.constant 3 : i32
  %k = arith.constant 255 : i32
  %s = arith.shrui %x, %c3 : i32
  %m = arith.andi %s, %k : i32
  %a = arith.addi %m, %y : i32
  %s2 = arith.shrui %x, %c3 : i32
  %n = arith.andi %s2, %k : i32
  %b = arith.addi %y, %n : i32
  // expected-remark @below {{linear: equal}}
  return %a, %b : i32, i32
}

// -----

// Different shifts of one value are not independent, so "not equal as
// independent variables" is not an answer: undecided, never "different".
func.func @opaque_undecided(%x: i32) -> (i32, i32) {
  %c3 = arith.constant 3 : i32
  %c4 = arith.constant 4 : i32
  %a = arith.shrui %x, %c3 : i32
  %b = arith.shrui %x, %c4 : i32
  // expected-remark @below {{linear: undecided}}
  return %a, %b : i32, i32
}

// -----

// A product of two variables is not linear: undecided.
func.func @nonlinear(%x: i32, %y: i32) -> (i32, i32) {
  %a = arith.muli %x, %y : i32
  %b = arith.muli %y, %x : i32
  // expected-remark @below {{linear: undecided}}
  return %a, %b : i32, i32
}
