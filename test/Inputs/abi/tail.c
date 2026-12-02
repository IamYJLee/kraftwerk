// Calls through function tables in tail position, ARM EABI helpers and a
// noreturn call followed by a literal pool (test/Lift/tail-calls.test,
// test/Lift/arm-abi.test).
void abort(void) __attribute__((noreturn));
struct ops { void *pad[3]; long (*get)(void *self, int k); };
typedef const struct ops *obj;
// return self->vtbl->get(self, 7): an indirect tail call.
long tablecall(obj *self) { return (*self)->get(self, 7); }
int g;
int checked(int x) { if (x > 5) abort(); return g + x; }
#ifdef __arm__
typedef struct { long quot, rem; } ldiv_t;
ldiv_t ldiv(long, long);
long useldiv(long a, long b) { ldiv_t r = ldiv(a, b); return r.quot + r.rem; }
int divs(int a, int b) { return a / b + a % b; }
long long l64(long long a, long long b) { return a / b; }
#endif
