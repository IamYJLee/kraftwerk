var g = 1;
function dyn(x) { var local = 2; return eval("x + local"); }
function withUser(o, y, z) { with (o) { return y; } }
function clean(k) { return k; }
