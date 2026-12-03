function flat(x) {
  const order = '2|0|3|1'.split('|');
  let i = 0;
  while (!![]) {
    switch (order[i++]) {
      case '0': x += 1; continue;
      case '1': return x;
      case '2': x *= 2; continue;
      case '3': log(x); continue;
    }
    break;
  }
}
function realLoop(x) {
  const order = '0|1|0'.split('|');
  let i = 0;
  while (true) {
    switch (order[i++]) {
      case '0': x++; continue;
      case '1': x--; continue;
    }
    break;
  }
  return x;
}
function breaks(x) {
  const order = '0|1'.split('|');
  let i = 0;
  while (true) {
    switch (order[i++]) {
      case '0': if (x) break; continue;
      case '1': x--; continue;
    }
    break;
  }
  return x;
}
if (false) { var gone = 1; function g() {} } else { kept(); }
if ('a' === 'a') { let scoped = 1; use(scoped); }
