function arr() { return ["aaaaa","bbbbb","ccccc","ddddd","eeeee"]; }
function dec(i) { arr(); return dec(i + 1); }
function loop(i) { arr(); while (true) {} }
function big(i) { arr(); var s = "x"; while (true) s += s; }
function ok(i) { return arr()[i]; }
console.log(dec(1), loop(1), big(1), ok(2));
