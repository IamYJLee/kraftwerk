/* Struct layout corner cases for the source layout computer
   (test/Service/source-layout.test). */
#include "sizes.h"

typedef struct {
  unsigned short kind;
  unsigned char flags;
} hdr_t;

struct packed_pair {
  char tag;
  int value;
} __attribute__((packed));

typedef void (*callback_fn)(int);

struct hard {
  char c;                       /* 0 */
  long l;                       /* 8 (LP64), 4 (LLP64 / ILP32) */
  unsigned a : 3, b : 7;        /* bitfields in one unsigned unit */
  unsigned big : 30;            /* does not fit the rest of that unit */
  hdr_t hdr;                    /* a typedef'd anonymous struct by value */
  union {                       /* an anonymous union: members are ours */
    int as_int;
    double as_double;
  };
  struct packed_pair pp;        /* packed: 5 bytes, alignment 1 */
  callback_fn cb;
  int (*direct_cb)(void *, int);
  char name[NAME_MAX + 1];      /* a macro-sized array */
  short after;
  struct hard *next;
};
