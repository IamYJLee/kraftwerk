// Hard-float AAPCS-VFP (gnueabihf): FP arguments and results in VFP
// registers, back-filling of single-precision slots.
float sinf(float);
double scale(double x, float f, int k, double y) { return x * f + k * y; }
float mix(float a, double b, float c) { return a * c - (float)b; }
double sumd(const double *p, int n) { double s = 0; for (int i = 0; i < n; ++i) s += p[i]; return s; }
double callee2(double a, double b) { return a / b + 1.0; }
double caller(double x, float y) { return callee2(x, y) * 2.0; }
