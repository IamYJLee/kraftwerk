// Win32 imports: stdcall APIs pop their arguments (pop counts from the
// Windows prototypes), calls through a register keep their import name.
__declspec(dllimport) void __stdcall Sleep(unsigned ms);
__declspec(dllimport) unsigned __stdcall GetTickCount(void);
__declspec(dllexport) unsigned waitsum(unsigned a, unsigned b) {
  volatile unsigned keep = a * 3;
  Sleep(a);
  unsigned t = GetTickCount();
  Sleep(b);
  return t + keep + b;
}
