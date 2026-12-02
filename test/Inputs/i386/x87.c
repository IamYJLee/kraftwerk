// x87 code (built with -mno-sse): float results in st0, conversions with
// the control word idiom, comparisons, long double.
double dadd(double a, double b) { return a + b * 2.0; }
float fmix(float a, int i) { return a * i - 1.5f; }
int toint(double d) { return (int)d; }
long long tol(double d) { return (long long)d; }
int less(double a, double b) { return a < b; }
long double ld(long double a, long double b) { return a / b + a; }
double dsel(double a, double b) { return a > b ? a - b : b * a; }
double dabs(double a) { return __builtin_fabs(a) + __builtin_sqrt(a * a); }
double conv(float f, short s) { return f + s; }
