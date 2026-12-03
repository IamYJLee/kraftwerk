#ifndef MINILIB_BUF_H
#define MINILIB_BUF_H
#include <stddef.h>
#include "types.h"

/* A growable byte buffer. Builds with MINILIB_STATS keep counters before
   the size fields, which moves them: two candidate layouts. */
struct minilib_buf {
  unsigned char *data;
#ifdef MINILIB_STATS
  unsigned long stats[MINILIB_NSTATS];
#endif
  ml_size cap; /* bytes allocated */
  ml_size len; /* bytes used */
};

int minilib_push(struct minilib_buf *b, unsigned char c);
#endif
