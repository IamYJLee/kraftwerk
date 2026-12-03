// minilib_push with the fix of CVE-2099-0003 written so that `cap` and
// `len` are read with one 8-byte load (as compilers may do for adjacent
// fields): the CVE matcher must still prove the guard `b->len >= b->cap`
// (a cone leaf made of two fields; test/Service/cve.test).
struct minilib_buf {
  unsigned char *data;
  unsigned cap;
  unsigned len;
};
int minilib_push(struct minilib_buf *b, unsigned char c) {
  unsigned long long both;
  __builtin_memcpy(&both, &b->cap, 8);
  if ((unsigned)(both >> 32) >= (unsigned)both)
    return -1;
  b->data[b->len++] = c;
  return 0;
}
int minilib_selftest(struct minilib_buf *b) { return minilib_push(b, 1); }
