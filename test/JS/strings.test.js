var offset = Date.now() % 2;
function arr() { return ['zero', 'one', 'two', 'three', 'four']; }
function get(i) { return arr()[i + offset]; }
console.log(get(0), arr()[1]);
