function mbaAdd(a, b) {
  return ((a ^ b) + 2 * (a & b)) | 0;
}
function mbaXor(a, b) {
  return ((a | b) - (a & b)) | 0;
}
function mbaZero(x, y) {
  return ((x & y) + (x | y) - ((x ^ y) + 2 * (x & y))) | 0;
}
function opaqueEven(x) {
  if ((Math.imul(x, (x | 0) + 1) & 1) === 0)
    return 1;
  return 2;
}
function opaqueZero(x) {
  if (x & ~x)
    return 'dead';
  return 'live';
}
function notOpaque(x) {
  if ((x & 1) === 0)
    return 'even';
  return 'odd';
}
// Exceeds IEEE-754 2^53 exact integer range for large x: must NOT be proved true.
function overflowNotProved(x) {
  if (((x | 0) * ((x | 0) + 1) & 1) === 0)
    return 'a';
  return 'b';
}
for (const [a, b] of [[0, 0], [1, 2], [-5, 17], [0x7fffffff, 1], [-2147483648, -1], ['5', '3'], [3.7, -2.9], [NaN, undefined]]) {
  console.log(mbaAdd(a, b), mbaXor(a, b), mbaZero(a, b), opaqueEven(a), opaqueZero(a), notOpaque(a), overflowNotProved(a));
}
