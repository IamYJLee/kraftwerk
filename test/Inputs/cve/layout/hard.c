// The same struct, compiled: its DWARF is the reference for
// test/Service/source-layout.test (the computed offsets must match).
#include "hard.h"
int hard_touch(struct hard *h) { return h->c + (int)h->l + h->a + h->b + h->big + h->hdr.flags + h->as_int + h->pp.value + h->name[0] + h->after + (h->next != 0); }
