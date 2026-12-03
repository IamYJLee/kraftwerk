// A tiny "library" with a CVE-style bug and its fix, for the CVE matcher
// (test/Service/cve.test): built with and without -DMINILIB_FIXED. The fix
// (fix.patch, the advisory in advisory.json) adds a length check.
#include <stddef.h>

#ifdef MINILIB_FIXED
#define MINILIB_VERSION "minilib version 1.4.2"
#else
#define MINILIB_VERSION "minilib version 1.4.1"
#endif

int (*minilib_log)(const char *msg);

const char *minilib_version(void) { return MINILIB_VERSION; }

__attribute__((noinline)) static int report(const char *msg) {
  if (minilib_log)
    minilib_log(msg);
  return -1;
}

int minilib_parse_record(const unsigned char *buf, size_t len, unsigned char *out) {
  if (len < 4 || buf[0] != 'M')
    return report("minilib: bad record magic");
#ifdef MINILIB_FIXED
  if (len > 260)
    return report("minilib: record too long");
#endif
  size_t n = len - 4;
  for (size_t i = 0; i < n; ++i)
    out[i] = buf[4 + i] ^ 0x5a;
  return (int)n;
}

// CVE-2099-0002 (advisory2.json, fix2.patch): an off-by-one; the header
// buffer holds 16 bytes, the vulnerable check lets 17 through. The fix's
// constant (16) and the vulnerable one (17) are one apart, so only the
// check's meaning tells the versions apart.
#ifdef MINILIB_FIXED
#define MINILIB_HEADER_MAX 16
#else
#define MINILIB_HEADER_MAX 17
#endif
unsigned char minilib_header[16];
__attribute__((noinline)) int minilib_parse_header(const unsigned char *h, size_t n) {
  if (n > MINILIB_HEADER_MAX)
    return -1;
  for (size_t i = 0; i < n; ++i)
    minilib_header[i] = h[i];
  return 0;
}

// CVE-2099-0003 (advisory3.json, fix3.patch): a guard on struct fields;
// the fix stops appending to a full buffer.
struct minilib_buf {
  unsigned char *data;
#ifdef MINILIB_STATS
  unsigned long stats[2]; // as src/include/minilib/buf.h
#endif
  unsigned cap;
  unsigned len;
};
__attribute__((noinline)) int minilib_push(struct minilib_buf *b, unsigned char c) {
#ifdef MINILIB_FIXED
  if (b->len >= b->cap)
    return -1;
#endif
  b->data[b->len++] = c;
  return 0;
}

// CVE-2099-0004 (advisory4.json, fix4.patch): the same check through a
// pointer in a context (a nested field path: two loads).
struct minilib_ctx {
  int flags;
  struct minilib_buf *out;
};
__attribute__((noinline)) int minilib_ctx_put(struct minilib_ctx *ctx, unsigned char c) {
#ifdef MINILIB_FIXED
  if (ctx->out->len >= ctx->out->cap)
    return -1;
#endif
  ctx->out->data[ctx->out->len++] = c;
  return 0;
}

// CVE-2099-0005 (advisory5.json, fix5.patch): arithmetic in the guard; the
// vulnerable version checks only n against the capacity, not what is
// already used.
__attribute__((noinline)) int minilib_write(struct minilib_buf *b, const unsigned char *src,
                                            unsigned n) {
#ifdef MINILIB_FIXED
  if (b->len + n > b->cap)
    return -1;
#else
  if (n > b->cap)
    return -1;
#endif
  for (unsigned i = 0; i < n; ++i)
    b->data[b->len + i] = src[i];
  b->len += n;
  return 0;
}

// CVE-2099-0006 (advisory6.json, fix6.patch): a bitfield flag.
struct minilib_conn {
  unsigned state : 2;
  unsigned closed : 1;
  unsigned refs : 5;
  int fd;
};
int minilib_sent;
__attribute__((noinline)) int minilib_send(struct minilib_conn *c, int x) {
#ifdef MINILIB_FIXED
  if (c->closed)
    return -1;
#endif
  minilib_sent += x + c->fd;
  return 0;
}

// CVE-2099-0007 (advisory7.json, fix7.patch): sizeof of a member array.
struct minilib_name {
  unsigned len;
  char name[16];
};
__attribute__((noinline)) int minilib_set_name(struct minilib_name *nm, const char *s, size_t n) {
#ifdef MINILIB_FIXED
  if (n >= sizeof(nm->name))
    return -1;
#endif
  for (size_t i = 0; i < n; ++i)
    nm->name[i] = s[i];
  nm->name[n] = 0;
  nm->len = (unsigned)n;
  return 0;
}

// The entry point of the test builds (-e minilib_selftest): a program that
// uses the library, so a stripped build still has a call graph.
unsigned char minilib_out[300];
int minilib_selftest(const unsigned char *rec, size_t n) {
  static struct minilib_buf buf = {minilib_out, sizeof minilib_out, 0};
  static struct minilib_ctx ctx = {0, &buf};
  static struct minilib_conn conn;
  static struct minilib_name nm;
  return minilib_parse_record(rec, n, minilib_out) + minilib_parse_header(rec, n) +
         minilib_push(&buf, rec[0]) + (int)minilib_version()[0] + minilib_ctx_put(&ctx, rec[1]) +
         minilib_write(&buf, rec, (unsigned)n) + minilib_send(&conn, rec[2]) +
         minilib_set_name(&nm, (const char *)rec, n);
}
