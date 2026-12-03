// Dean Edwards p,a,c,k,e,d packer
eval(function(p,a,c,k,e,d){e=function(c){return c.toString(36)};if(!''.replace(/^/,String)){while(c--){d[c.toString(36)]=k[c]||c.toString(36)}k=[function(e){return d[e]}];e=function(){return'\\w+'};c=1};while(c--){if(k[c]){p=p.replace(new RegExp('\\b'+e(c)+'\\b','g'),k[c])}}return p}('0.1("2", 3 + 4);',5,5,'console|log|packed|20|22'.split('|'),0,{}));
// eval(atob(...))
eval(atob('Y29uc29sZS5sb2coJ2Jhc2U2NCcsIDEwICsgNSk7'));
// Nested eval
eval("eval(\"console.log('nested', 40 + 59);\")");
// new Function
const add = new Function('a', 'b', 'return a + b;');
console.log(add(3, 4));
// Refused: outer local shadows `console`
function shadowed() {
  let console = { log: () => 'local' };
  return new Function('return console.log("global")');
}
// Refused: dynamic argument
function dynamicEval(s) {
  return eval(s);
}
console.log(typeof shadowed(), dynamicEval('1 + 2'));
