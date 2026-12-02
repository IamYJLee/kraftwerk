// Win32 (PE32): cdecl, stdcall (callee pops: ret N) and fastcall.
__declspec(dllexport) int __cdecl add3(int a, int b, int c) { return a + b * c; }
__declspec(dllexport) int __stdcall sadd(int a, int b) { return a - b; }
__declspec(dllexport) int __fastcall fadd(int a, int b, int c) { return a * b + c; }
__declspec(dllexport) int __stdcall caller(int x) { return sadd(x, 3) + add3(x, 1, 2); }
__declspec(noinline) int __stdcall pick(int a, int b, int c) { return c ? a : b; }
__declspec(dllexport) int __cdecl usepick(int x, int y) { int r = pick(x, y, x & 1); return r + pick(y, x, y & 2) * 3; }
