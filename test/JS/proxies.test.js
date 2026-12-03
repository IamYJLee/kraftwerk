function f(a, b, o) {
  const P = {
    add: function (x, y) { return x + y; },
    lt: function (x, y) { return x < y; },
    and: function (x, y) { return x && y; },
    call: function (fn, x) { return fn(x); },
    name: 'length'
  };
  return [P.add(a, 1), P.lt(a, b), P.and(a, b), P.and(a, g()), P.call(h, a), P.call(o.m, a), a[P.name]];
}
function kept(a) {
  const Q = { add: function (x, y) { return x + y; } };
  Q.add = function (x, y) { return x - y; };
  return Q.add(a, 1);
}
function escaped(a) {
  const R = { add: function (x, y) { return x + y; } };
  use(R);
  return R.add(a, 1);
}
