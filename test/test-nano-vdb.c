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

/* The nodes of one kind: their counters, and the list of the free ones, which
   must be empty. Returns the number of nodes in use */
static int check_nodes (const int * pool, int n, const NodeList * list, int slots) {
  char * isfree = calloc (n + 1, 1);
  int nfree = 0;
  for (int i = list->free; i && nfree <= n; i = list->count [i - 1]) {
    CHECK (i <= n && !isfree [i - 1], 1);
    isfree [i - 1] = 1, nfree++;
  }
  CHECK (nfree, list->nfree);
  for (int i = 0; i < n; i++) {
    int used = 0;
    for (int s = 0; s < slots; s++)
      used += pool [(size_t) i*slots + s] != NVDB_NONE;
    CHECK (used, isfree [i] ? 0 : list->count [i]);
    CHECK (used == 0, isfree [i]);                    /* no empty node is kept */
  }
  free (isfree);
  return n - nfree;
}

static int nodes (const NanoVDB * m) {
  return check_nodes (m->middle, m->nmiddle, &m->middles, NVDB_MIDDLE_SLOTS) +
    check_nodes (m->leaf, m->nleaf, &m->leaves, NVDB_LEAF_SLOTS);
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
  compare (&m); nodes (&m);

  int next = 2000000;                      /* add, replace and remove, mixed */
  for (int r = 0; r < 4; r++) {
    for (int n = 0; n < 200000; n++) {
      int l = rand() % (LMAX + 1), w = nvdb_width (l); (void) w;
      int p = rand() % cells (l);
      if (r % 2 ? rand() % 8 == 0 : rand() % 2)   /* odd rounds mostly remove */
        nvdb_insert (&m, l, AT (p), next), ref [l][p] = next++;
      else
        nvdb_remove (&m, l, AT (p)), ref [l][p] = NVDB_NONE;
    }
    nodes (&m);
  }
  compare (&m);

  int nid = next/2 + 1;                    /* new numbers, with free nodes */
  int * to = malloc (nid*sizeof (int));
  for (int f = 0; f < nid; f++) to [f] = nid - 1 - f;
  nvdb_renumber (&m, 0, 2, to);
  for (int l = 0; l <= LMAX; l++)
    for (int p = 0; p < cells (l); p++)
      if (ref [l][p] >= 0) ref [l][p] = 2*to [ref [l][p]/2] + ref [l][p] % 2;
  compare (&m); nodes (&m);
  free (to);

  for (int l = 0; l <= LMAX; l++) {        /* remove all: no node is left */
    int w = nvdb_width (l); (void) w;
    for (int p = 0; p < cells (l); p++) {
      nvdb_remove (&m, l, AT (p));
      ref [l][p] = NVDB_NONE;
    }
  }
  CHECK (nodes (&m), 0);
  compare (&m);

  int most = 0;                            /* a cell which moves needs no more */
  for (int i = 0; i < nvdb_width (LMAX); i++) {
    nvdb_insert (&m, LMAX, BAD (i), i);
    if (i > 0)
      nvdb_remove (&m, LMAX, BAD (i - 1));
    int n = nodes (&m);
    most = n > most ? n : most;
  }
  CHECK (most <= 4, 1);
  nvdb_remove (&m, LMAX, BAD (nvdb_width (LMAX) - 1));

  fill (&m, 50, 0);                        /* and clear() with free nodes */
  for (int l = 0; l <= LMAX; l++) {
    int w = nvdb_width (l); (void) w;
    for (int p = 0; p < cells (l); p += 3)
      nvdb_remove (&m, l, AT (p));
  }
  nvdb_clear (&m);
  CHECK (nodes (&m), 0);
  fill (&m, 60, 5);           compare (&m); nodes (&m);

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
