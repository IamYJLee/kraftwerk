#include <minilib/buf.h>

int minilib_push(struct minilib_buf *b, unsigned char c)
{
  if (b->len >= b->cap)
    return -1;
  b->data[b->len++] = c;
  return 0;
}
