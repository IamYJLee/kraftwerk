#include <minilib/conn.h>

int minilib_send(struct minilib_conn *c, int x)
{
  if (c->closed)
    return -1;
  minilib_sent += x + c->fd;
  return 0;
}
