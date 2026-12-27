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

static void * new_size (void * p, size_t n, size_t size)
{
  p = realloc (p, n*size);
  if (!p)
    nvdb_error ("out of memory");
  return p;
}

/* makes room for cell id in all the fields, with 25% to spare */
static void grow_fields (NanoVDB * m, int id)
{
  if (id < m->maxcell)
    return;
  m->maxcell = id + id/4 + 1024;
  for (int i = 0; i < m->maxscalar; i++)
    if (m->scalars [i])
      m->scalars [i] = (Real *) new_size (m->scalars [i], m->maxcell,
                                          sizeof (Real));
  for (int i = 0; i < m->maxfield; i++)
    if (m->fields [i].data)
      m->fields [i].data = new_size (m->fields [i].data, m->maxcell,
                                     m->fields [i].size);
}

void nvdb_insert (NanoVDB * m, int l, NVDB_ARGS, int id)
{
  int x [dimension] = { NVDB_IDX };
  if (!nvdb_inside (l, x))
    nvdb_error ("insert: index out of range");
  if (id < 0)
    nvdb_error ("insert: negative id");
  grow_fields (m, id);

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

void nvdb_renumber (NanoVDB * m, int nroot, int n, const int * to)
{
  const int run = 1024;                       /* leaves at once by a thread */
  OMP_LOOP
  for (int l = 0; l < m->nleaf; l += run) {
    size_t s = (size_t) l*NVDB_LEAF_SLOTS;
    size_t end = (size_t) (m->nleaf - l < run ? m->nleaf : l + run)*
      NVDB_LEAF_SLOTS;
    for (; s < end; s++) {
      int i = m->leaf [s] - nroot;
      if (i >= 0)
        m->leaf [s] = nroot + to [i/n]*n + i % n;
    }
  }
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
  for (int i = 0; i < m->maxscalar; i++)
    free (m->scalars [i]);
  free (m->scalars);
  for (int i = 0; i < m->maxfield; i++)
    free (m->fields [i].data);
  free (m->fields);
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

int nvdb_new_field (NanoVDB * m, size_t size)
{
  int i = 0;
  while (i < m->maxfield && m->fields [i].data) /* reuse removed ones */
    i++;
  if (i == m->maxfield) {
    m->maxfield += 8;
    m->fields = new_size (m->fields, m->maxfield, sizeof (m->fields [0]));
    memset (m->fields + i, 0, 8*sizeof (m->fields [0]));
  }
  grow_fields (m, 0);
  m->fields [i].size = size;
  m->fields [i].data = new_size (NULL, m->maxcell, size);
  return i;
}

void * nvdb_get_field (const NanoVDB * m, int i)
{
  return i < 0 || i >= m->maxfield ? NULL : m->fields [i].data;
}

void nvdb_remove_field (NanoVDB * m, int i)
{
  if (nvdb_get_field (m, i)) {
    free (m->fields [i].data);
    m->fields [i].data = NULL;
  }
}

Real * nvdb_new_scalar (NanoVDB * m, int iscalar)
{
  if (iscalar < 0)
    nvdb_error ("new_scalar: negative index");
  if (iscalar >= m->maxscalar) {
    int newmax = iscalar + 8;
    m->scalars = (Real **) new_size (m->scalars, newmax, sizeof (Real *));
    memset (m->scalars + m->maxscalar, 0,
            (newmax - m->maxscalar)*sizeof (Real *));
    m->maxscalar = newmax;
  }
  grow_fields (m, 0);
  if (!m->scalars [iscalar])
    m->scalars [iscalar] = (Real *) new_size (NULL, m->maxcell, sizeof (Real));
  return m->scalars [iscalar];
}

Real * nvdb_get_scalar (const NanoVDB * m, int iscalar)
{
  return iscalar < 0 || iscalar >= m->maxscalar ? NULL : m->scalars [iscalar];
}

void nvdb_remove_scalar (NanoVDB * m, int iscalar)
{
  if (nvdb_get_scalar (m, iscalar)) {
    free (m->scalars [iscalar]);
    m->scalars [iscalar] = NULL;
  }
}
