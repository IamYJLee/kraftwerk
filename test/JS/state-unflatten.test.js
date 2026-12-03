function classify(x) {
  let out = '';
  let s = 10;
  while (s !== 99) {
    switch (s) {
      case 10:
        out = 'start:';
        s = x > 0 ? 20 : 30;
        break;
      case 20:
        out += 'pos';
        s = 40;
        break;
      case 30:
        out += 'nonpos';
        s = 40;
        break;
      case 40:
        out += '!';
        s = 99;
        break;
    }
  }
  return out;
}
function sumTo(n) {
  let acc = 0, i = 0;
  let st = 'init';
  while (st !== 'done') {
    switch (st) {
      case 'init':
        i = 1;
        st = 'cond';
        break;
      case 'cond':
        st = i <= n ? 'body' : 'done';
        break;
      case 'body':
        acc += i;
        i++;
        st = 'cond';
        break;
    }
  }
  return acc;
}
console.log(classify(5), classify(-2), classify(0), sumTo(10), sumTo(0));
