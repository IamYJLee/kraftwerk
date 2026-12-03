function compute(x, obj) {
  const _0x1a = 10;
  const _0x2b = _0x1a + 5;
  let acc = 0;
  if (_0x2b === 15) {
    acc = x + obj.k;
  } else {
    acc = 999;
  }
  return acc;
}
var G = 7;
function usesGlobal(a) {
  return a + G;
}
function shadowedCopy(x) {
  const _0x99 = x;
  {
    const x = 99;
    return _0x99 + x;
  }
}
console.log(compute(5, { k: 12 }), usesGlobal(3), shadowedCopy(1));
