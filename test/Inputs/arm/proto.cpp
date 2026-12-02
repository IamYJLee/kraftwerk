// Parameters from a C++ mangled name on ARM: a 64-bit value in the register
// pair r2:r3, then words on the stack (test/Lift/arm.test).
int mix(int a, long long b, int c, int d) { return a + (int)(b >> 3) + c * d; }
