// 1. Stack VM (counterpart of test/Inputs/vm/vm.c vm_mix)
function vmStack(code, args) {
  let st = [], pc = 0;
  while (pc < code.length) {
    let op = code[pc++];
    switch (op) {
      case 1: st.push(args[code[pc++]]); break;
      case 2: st.push(code[pc++]); break;
      case 3: { let b = st.pop(), a = st.pop(); st.push(a + b); break; }
      case 4: { let b = st.pop(), a = st.pop(); st.push(a * b); break; }
      case 5: { let b = st.pop(), a = st.pop(); st.push(a ^ b); break; }
      case 6: return st.pop();
    }
  }
}
const mixCode = [1, 0, 2, 3, 4, 1, 1, 3, 2, 0x55, 5, 6];
function vmMix(x, y) {
  return vmStack(mixCode, [x, y]);
}

// 2. Rolling-key encrypted bytecode VM
function vmKeyed(code, key, args) {
  let st = [], pc = 0;
  while (pc < code.length) {
    let op = code[pc++] ^ key;
    key = (key + 7) & 0xff;
    switch (op) {
      case 1: { let idx = code[pc++] ^ key; key = (key + 7) & 0xff; st.push(args[idx]); break; }
      case 2: { let imm = code[pc++] ^ key; key = (key + 7) & 0xff; st.push(imm); break; }
      case 3: { let b = st.pop(), a = st.pop(); st.push(a - b); break; }
      case 4: { let b = st.pop(), a = st.pop(); st.push(a << b); break; }
      case 5: { let b = st.pop(), a = st.pop(); st.push(a * b); break; }
      case 6: { let b = st.pop(), a = st.pop(); st.push(a ^ b); break; }
      case 7: { let b = st.pop(), a = st.pop(); st.push(a + b); break; }
      case 8: return st.pop();
    }
  }
}
const keyedCode = [33, 39, 47, 52, 63, 65, 78, 85, 89, 95, 103, 108, 113, 125, 128, 136, 151, 159];
function vmEncrypted(x, y) {
  return vmKeyed(keyedCode, 0x20, [x, y]);
}

// 3. Register VM with symbolic conditional branch
function vmReg(code, x, y) {
  let r = [x, y, 0, 0], pc = 0;
  while (pc < code.length) {
    let op = code[pc++];
    switch (op) {
      case 1: { let d = code[pc++], a = code[pc++], b = code[pc++]; r[d] = r[a] > r[b]; break; }
      case 2: { let c = code[pc++], t = code[pc++]; if (!r[c]) pc = t; break; }
      case 3: { let d = code[pc++], a = code[pc++], b = code[pc++]; r[d] = r[a] - r[b]; break; }
      case 4: { let a = code[pc++]; return r[a]; }
    }
  }
}
const diffCode = [1, 2, 0, 1, 2, 2, 13, 3, 3, 0, 1, 4, 3, 3, 3, 1, 0, 4, 3];
function vmAbsDiff(x, y) {
  return vmReg(diffCode, x, y);
}

// 4. Handler-table dispatched VM
const vmHandlers = [
  function(ctx) { ctx.st.push(ctx.args[ctx.code[ctx.pc++]]); },
  function(ctx) { ctx.st.push(ctx.code[ctx.pc++]); },
  function(ctx) { let b = ctx.st.pop(), a = ctx.st.pop(); ctx.st.push(a + b); },
  function(ctx) { let b = ctx.st.pop(), a = ctx.st.pop(); ctx.st.push(a * b); },
];
function vmTable(code, args) {
  let ctx = { code: code, args: args, st: [], pc: 0 };
  while (ctx.pc < ctx.code.length) {
    let op = ctx.code[ctx.pc++];
    vmHandlers[op](ctx);
  }
  return ctx.st.pop();
}
const tblCode = [0, 0, 0, 1, 2, 1, 2, 3];
function vmViaTable(x, y) {
  return vmTable(tblCode, [x, y]);
}

for (const [x, y] of [[10, 3], [3, 10], [-5, 7], [0, 0], [100, 42]]) {
  console.log(vmMix(x, y), vmEncrypted(x, y), vmAbsDiff(x, y), vmViaTable(x, y));
}
