/* Compares the lookup with plain dense arrays.
   for d in 1 2 3; do gcc -std=c99 -g -O1 -Wall -Wextra -Ddimension=$d \
     -fsanitize=address,undefined -I.. test-nano-vdb.c ../nano-vdb.c -o /tmp/t && /tmp/t; done */
#include <stdio.h>
#include <stdlib.h>
#include "nano-vdb.h"

#if dimension == 1
#  define LMAX 12
#  define AT(p)       (p)
#  define BAD(n)      (n)
#elif dimension == 2
#  define LMAX 9
#  define AT(p)       (p)/w, (p)%w
#  define BAD(n)      0, (n)
#else
#  define LMAX 7      /* 132 cells per side: crosses a middle node */
#  define AT(p)       (p)/w/w, (p)/w%w, (p)%w
#  define BAD(n)      0, 0, (n)
#endif

static long checks = 0, failures = 0;
#define CHECK(a, b) do { checks++; if ((a) != (b) && failures++ < 5)       \
  printf ("line %d: got %d, expected %d\n", __LINE__, (a), (b)); } while (0)

static int * ref [LMAX + 1];

static int cells (int l) {
  int n = 1;
  for (int d = 0; d < dimension; d++) n *= nvdb_width (l);
  return n;
}

static void compare (const NanoVDB * m) {
  for (int l = 0; l <= LMAX; l++) {
    int w = nvdb_width (l); (void) w;
    for (int p = 0; p < cells (l); p++)
      CHECK (nvdb_get (m, l, AT (p)), ref [l][p]);
  }
}

/* one cell in `every`, clustered or not; ids differ between calls */
static void fill (NanoVDB * m, int every, int id) {
  for (int l = 0; l <= LMAX; l++) {
    int w = nvdb_width (l); (void) w;
    for (int p = 0; p < cells (l); p++) {
      ref [l][p] = NVDB_NONE;
      if (rand() % every == 0) {
        nvdb_insert (m, l, AT (p), id);
        ref [l][p] = id++;
      }
    }
  }
}

int main() {
  NanoVDB m;
  nvdb_init (&m);
  for (int l = 0; l <= LMAX; l++)
    ref [l] = malloc (cells (l)*sizeof (int));

  CHECK (nvdb_get (&m, 0, BAD (0)), NVDB_NONE);        /* empty */
  fill (&m, 1, 0);            compare (&m);            /* every cell */
  nvdb_clear (&m);
  for (int l = 0; l <= LMAX; l++)
    for (int p = 0; p < cells (l); p++) ref [l][p] = NVDB_NONE;
  compare (&m);                                        /* cleared */
  fill (&m, 700, 1000000);    compare (&m);            /* sparse, reused nodes */

  for (int l = 0; l <= LMAX; l++) {                    /* remove half */
    int w = nvdb_width (l); (void) w;
    for (int p = 0; p < cells (l); p += 2) {
      nvdb_remove (&m, l, AT (p));
      ref [l][p] = NVDB_NONE;
    }
  }
  compare (&m);

  for (int l = 0; l <= LMAX; l++) {                    /* out of range */
    CHECK (nvdb_get (&m, l, BAD (-1)), NVDB_NONE);
    CHECK (nvdb_get (&m, l, BAD (nvdb_width (l))), NVDB_NONE);
  }
  CHECK (nvdb_get (&m, -1, BAD (0)), NVDB_NONE);
  CHECK (nvdb_get (&m, TREE_MAX_DEPTH + 1, BAD (0)), NVDB_NONE);

  nvdb_clear (&m);                                     /* same index, all levels */
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    nvdb_insert (&m, l, BAD (0), l);
    nvdb_insert (&m, l, BAD (nvdb_width (l) - 1), 100 + l);
  }
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    CHECK (nvdb_get (&m, l, BAD (0)), l);
    CHECK (nvdb_get (&m, l, BAD (nvdb_width (l) - 1)), 100 + l);
    CHECK (nvdb_get (&m, l, BAD (1)), NVDB_NONE);
  }

  nvdb_free (&m);                                      /* fields and scalars */
  CHECK (nvdb_get_scalar (&m, 3) == NULL, 1);
  CHECK (nvdb_get_field (&m, 0) == NULL, 1);
  nvdb_new_scalar (&m, 20)[0] = 7.;
  int f = nvdb_new_field (&m, sizeof (char)), g = nvdb_new_field (&m, 3*sizeof (int));
  ((char *) nvdb_get_field (&m, f))[0] = 'a';
  ((int *) nvdb_get_field (&m, g))[2] = 9;
  for (int id = 0; id < 100000; id += 777)             /* they must grow */
    nvdb_insert (&m, 5, BAD (id % 36), id);
  CHECK (m.maxcell > 99456, 1);
  CHECK (nvdb_get_scalar (&m, 20)[0] == 7., 1);        /* and keep values */
  CHECK (((char *) nvdb_get_field (&m, f))[0], 'a');
  CHECK (((int *) nvdb_get_field (&m, g))[2], 9);
  nvdb_get_scalar (&m, 20)[m.maxcell - 1] = 1.;        /* for the sanitizer */
  ((int *) nvdb_get_field (&m, g))[3*m.maxcell - 1] = 1;
  CHECK (nvdb_new_scalar (&m, 20) == nvdb_get_scalar (&m, 20), 1);
  nvdb_remove_scalar (&m, 20);
  CHECK (nvdb_get_scalar (&m, 20) == NULL, 1);
  nvdb_remove_field (&m, f);
  CHECK (nvdb_get_field (&m, f) == NULL, 1);
  CHECK (nvdb_new_field (&m, 8), f);                   /* reused */

  for (int l = 0; l <= LMAX; l++) free (ref [l]);
  nvdb_free (&m);
  printf ("%dD: %ld checks, %ld failures\n", dimension, checks, failures);
  return failures > 0;
}
