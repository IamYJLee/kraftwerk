// Domain-lock wrapper
const _0xctrl1 = function() {
  let first = true;
  return function(ctx, fn) {
    const rfn = first ? function() {
      if (fn) {
        const res = fn.apply(ctx, arguments);
        return fn = null, res;
      }
    } : function() {};
    return first = false, rfn;
  };
}();
const _0xdom = _0xctrl1(this, function() {
  const that = typeof window !== 'undefined' ? window : this;
  const re = new RegExp('[abc]', 'g');
  const domains = 'example.com'.replace(re, '').split(';');
  const isName = function(n, l, cs) { return n.length == l && cs.length > 0; };
  for (let d in that) {
    if (isName(d, 8, [7, 116, 5, 101, 3, 117, 0, 100]))
      break;
  }
  return domains;
});
_0xdom();

// Console-output disable wrapper (removed with --remove-console-disable)
const _0xctrl2 = function() {
  let first = true;
  return function(ctx, fn) {
    const rfn = first ? function() {
      if (fn) {
        const res = fn.apply(ctx, arguments);
        return fn = null, res;
      }
    } : function() {};
    return first = false, rfn;
  };
}();
const _0xcon = _0xctrl2(this, function() {
  let that;
  try {
    that = Function('return (function() {}.constructor("return this")( ));')();
  } catch (e) {
    that = window;
  }
  const c = that.console = that.console || {};
  const methods = ['log', 'warn', 'info', 'error', 'exception', 'table', 'trace'];
  for (let i = 0; i < methods.length; i++)
    c[methods[i]] = _0xctrl2.constructor.prototype.bind(_0xctrl2);
});
_0xcon();

// Genuine JSFuck payload calling console.log(42)
[][(![]+[])[+[]]+(![]+[])[!+[]+!+[]]+(![]+[])[+!+[]]+(!![]+[])[+[]]][([][(![]+[])[+[]]+(![]+[])[!+[]+!+[]]+(![]+[])[+!+[]]+(!![]+[])[+[]]]+[])[+!+[]+!+[]+!+[]]+(!![]+[]+[][(![]+[])[+[]]+(![]+[])[!+[]+!+[]]+(![]+[])[+!+[]]+(!![]+[])[+[]]])[+!+[]+[+[]]]+([][[]]+[])[+!+[]]+(![]+[])[!+[]+!+[]+!+[]]+(!![]+[])[+[]]+(!![]+[])[+!+[]]+([][[]]+[])[+[]]+([][(![]+[])[+[]]+(![]+[])[!+[]+!+[]]+(![]+[])[+!+[]]+(!![]+[])[+[]]]+[])[+!+[]+!+[]+!+[]]+(!![]+[])[+[]]+(!![]+[]+[][(![]+[])[+[]]+(![]+[])[!+[]+!+[]]+(![]+[])[+!+[]]+(!![]+[])[+[]]])[+!+[]+[+[]]]+(!![]+[])[+!+[]]]("console.log(" + (+!+[]+!+[]+!+[]+!+[]+""+(+!+[]+!+[])) + ")")();
