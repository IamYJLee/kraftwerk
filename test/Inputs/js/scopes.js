var counter = 0;
function outer(a, b) {
  use(early);
  var early = a + b;
  function inner(a) {
    return a + b + counter;
  }
  if (a) {
    function blockFn() { return 1; }
    let shadow = 2;
    blockFn(shadow);
  }
  blockFn();
  try { risky(); } catch (err) { log(err); }
  const obj = { early, inner };
  const { early: e2, b: bb = early } = obj;
  return inner(early) + e2 + bb;
}
var fnExpr = function self(n) { return n ? self(n - 1) : 0; };
class Shape { area() { return Shape.name; } }
let arrow = (p, q = p) => p + q;
for (let i = 0; i < 2; i++) { counter += i; }
