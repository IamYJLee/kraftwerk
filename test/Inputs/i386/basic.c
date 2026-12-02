// i386 integer code: cdecl stack arguments, a loop, a call, a table.
int add3(int a, int b, int c) { return a + b * c; }
int sum(const int *p, int n) { int s = 0; for (int i = 0; i < n; ++i) s += p[i]; return s; }
static int sq(int x) { return x * x; }
int callee(int x) { return sq(x) + 1; }
int sw(int x) { switch (x) { case 0: return 10; case 1: return 20; case 2: return 31; case 3: return 47; case 4: return 5; case 5: return 66; default: return -1; } }
long long mul64(long long a, long long b) { return a * b; }
