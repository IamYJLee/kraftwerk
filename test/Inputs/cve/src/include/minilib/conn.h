#ifndef MINILIB_CONN_H
#define MINILIB_CONN_H

struct minilib_conn {
  unsigned state : 2;
  unsigned closed : 1;
  unsigned refs : 5;
  int fd;
};
extern int minilib_sent;

#endif
