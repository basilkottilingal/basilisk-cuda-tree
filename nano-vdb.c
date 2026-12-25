#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nano-vdb.h"

/* memset() with 0xFF bytes gives -1 */
#if NVDB_NONE != -1
#  error "NVDB_NONE must be -1"
#endif

static void nvdb_error (const char * message)
{
  fprintf (stderr, "nano-vdb: %s\n", message);
  exit (1);
}

/* takes a new, empty node from a pool, which doubles when full */
static int new_node (int ** pool, int * n, int * max, size_t slots)
{
  if (*n == *max) {
    int newmax = *max ? 2*(*max) : 16;
    int * p = (int *) realloc (*pool, newmax*slots*sizeof (int));
    if (!p)
      nvdb_error ("out of memory");
    *pool = p, *max = newmax;
  }
  memset (*pool + *n*slots, 0xFF, slots*sizeof (int));
  return (*n)++;
}

void nvdb_init (NanoVDB * m)
{
  memset (m, 0, sizeof (NanoVDB));
}

void nvdb_insert (NanoVDB * m, int l, NVDB_ARGS, int id)
{
  int x [dimension] = { NVDB_IDX };
  if (!nvdb_inside (l, x))
    nvdb_error ("insert: index out of range");
  if (id < 0)
    nvdb_error ("insert: negative id");

  if (!m->top [l]) {
    size_t size = nvdb_top_size (l)*sizeof (int);
    if (!(m->top [l] = (int *) malloc (size)))
      nvdb_error ("out of memory");
    memset (m->top [l], 0xFF, size);
  }

  /* new_node() can move a pool: only take addresses after calling it */
  int t = nvdb_top_slot (l, x);
  if (m->top [l][t] < 0)
    m->top [l][t] = new_node (&m->middle, &m->nmiddle, &m->maxmiddle,
                              NVDB_MIDDLE_SLOTS);

  size_t s = (size_t) m->top [l][t]*NVDB_MIDDLE_SLOTS + nvdb_middle_slot (x);
  if (m->middle [s] < 0)
    m->middle [s] = new_node (&m->leaf, &m->nleaf, &m->maxleaf,
                              NVDB_LEAF_SLOTS);

  m->leaf [(size_t) m->middle [s]*NVDB_LEAF_SLOTS + nvdb_leaf_slot (x)] = id;
}

void nvdb_remove (NanoVDB * m, int l, NVDB_ARGS)
{
  if (nvdb_get (m, l, NVDB_IDX) < 0)
    return;
  int x [dimension] = { NVDB_IDX };
  int n = m->top [l][nvdb_top_slot (l, x)];
  n = m->middle [(size_t) n*NVDB_MIDDLE_SLOTS + nvdb_middle_slot (x)];
  m->leaf [(size_t) n*NVDB_LEAF_SLOTS + nvdb_leaf_slot (x)] = NVDB_NONE;
}

void nvdb_clear (NanoVDB * m)
{
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    if (m->top [l])
      memset (m->top [l], 0xFF, nvdb_top_size (l)*sizeof (int));
  m->nmiddle = m->nleaf = 0; /* new_node() empties them again */
}

void nvdb_free (NanoVDB * m)
{
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    free (m->top [l]);
  free (m->middle);
  free (m->leaf);
  nvdb_init (m);
}

size_t nvdb_memory (const NanoVDB * m)
{
  size_t n = (size_t) m->nmiddle*NVDB_MIDDLE_SLOTS +
    (size_t) m->nleaf*NVDB_LEAF_SLOTS;
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    if (m->top [l])
      n += nvdb_top_size (l);
  return n*sizeof (int);
}
