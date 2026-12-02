// i386 position-independent code (get_pc_thunk / call $+5, GOT-relative
// data) and stack realignment (-mstackrealign: and esp, -16).
int table[8] = {3, 1, 4, 1, 5, 9, 2, 6};
int counter;

int lookup(int i) { return table[i & 7] + counter; }

int local_sum(int n) {
  volatile int buf[16];
  for (int i = 0; i < 16; ++i)
    buf[i] = i * n;
  int s = 0;
  for (int i = 0; i < 16; ++i)
    s += buf[i];
  return s;
}

void bump(int by) { counter += by; }
