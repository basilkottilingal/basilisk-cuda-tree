/**
# Cell ids for Basilisk's tree

Gives every allocated cell of the tree an id and fills the [lookup
table](nano-vdb.h) with them. Halo and boundary cells are included, so
that stencils always find their neighbours.

Ids go level by level, in the order of the parents:

* the cells of level `l` are `start[l] <= id < start[l+1]`,
* the 2^dimension children of a cell follow each other, in the order of
  `foreach_child()`,
* cells which are close in space tend to have close ids.

To be included after the grid, in a program compiled with qcc. */

#include "nano-vdb.h"

#if GHOST != GHOSTS
# error "nano-vdb.h and the grid use different numbers of ghost cells"
#endif

typedef struct {
  int x[dimension]; // indices, including ghost cells
  int level;
} TreeCell;

typedef struct {
  NanoVDB lookup;                 // (l, i, j, k) -> id
  TreeCell * index;               // id -> (i, j, k), l
  int n, max;                     // number of ids, allocated size of cell
  int start[TREE_MAX_DEPTH + 2];  // first id of each level
} TreeIds;

#if dimension == 1
# define TREE_X(x) (x)[0]
#elif dimension == 2
# define TREE_X(x) (x)[0], (x)[1]
#else
# define TREE_X(x) (x)[0], (x)[1], (x)[2]
#endif

/**
The address of a cell in Basilisk's tree, or NULL. */

static char * tree_cell_data (int l, const int * x)
{
  if (l < 0 || l > depth())
    return NULL;
  Memindex m = tree->L[l]->m;
  if (!mem_allocated (m, TREE_X (x)))
    return NULL;
#if dimension == 1
  return m->b[x[0]];
#elif dimension == 2
  return m->b[x[0]][x[1]];
#else
  return m->b[x[0]][x[1]][x[2]];
#endif
}

/**
With periodic boundaries several indices share one cell: they must all
return the same id. `d` is the direction being looped over. */

static void tree_ids_insert (TreeIds * t, int l, int * x, int d, int id)
{
  if (d == dimension) {
    nvdb_insert (&t->lookup, l, TREE_X (x), id);
    return;
  }
#if dimension == 1
  const bool periodic[] = {Period.x};
#elif dimension == 2
  const bool periodic[] = {Period.x, Period.y};
#else
  const bool periodic[] = {Period.x, Period.y, Period.z};
#endif
  if (!periodic[d])
    tree_ids_insert (t, l, x, d + 1, id);
  else {
    int xd = x[d], period = 1 << l;
    for (x[d] = xd % period; x[d] < nvdb_width (l); x[d] += period)
      tree_ids_insert (t, l, x, d + 1, id);
    x[d] = xd;
  }
}

static void tree_ids_append (TreeIds * t, int l, const int * x)
{
  if (t->n == t->max) {
    t->max = t->max ? 2*t->max : 1024;
    t->index = (TreeCell *) realloc (t->index, t->max*sizeof (TreeCell));
    assert (t->index);
  }
  TreeCell * c = &t->index[t->n];
  c->level = l;
  for (int d = 0; d < dimension; d++)
    c->x[d] = x[d];
  int y[dimension];
  for (int d = 0; d < dimension; d++)
    y[d] = x[d];
  tree_ids_insert (t, l, y, 0, t->n++);
}

/**
Numbers all the cells. To be called again each time the mesh has
changed: all the ids are then new. `t` must be zero the first time. */

trace
void tree_ids_update (TreeIds * t)
{
  assert (depth() <= TREE_MAX_DEPTH);
  nvdb_clear (&t->lookup);
  t->n = 0;

  /**
  The root cell and its boundary cells. Periodic images are skipped:
  they share the root cell. */

  t->start[0] = 0;
  int x[dimension], ncorner = 1, w = nvdb_width (0);
  for (int d = 0; d < dimension; d++)
    ncorner *= w;
  for (int p = 0; p < ncorner; p++) {
    bool image = false;
    for (int d = dimension - 1, q = p; d >= 0; d--, q /= w)
      x[d] = q % w;
#if dimension >= 1
    image |= Period.x && x[0] != GHOSTS;
#endif
#if dimension >= 2
    image |= Period.y && x[1] != GHOSTS;
#endif
#if dimension >= 3
    image |= Period.z && x[2] != GHOSTS;
#endif
    if (!image && tree_cell_data (0, x))
      tree_ids_append (t, 0, x);
  }

  /**
  Children are always allocated together by their parent, so the cells
  of a level are found from those of the previous level. */

  for (int l = 0; l <= depth(); l++) {
    t->start[l + 1] = t->n;
    for (int id = t->start[l]; id < t->start[l + 1]; id++) {
      int first[dimension];
      for (int d = 0; d < dimension; d++)
	first[d] = 2*t->index[id].x[d] - GHOSTS;
      if (tree_cell_data (l + 1, first))
	for (int c = 0; c < (1 << dimension); c++) {
	  for (int d = 0; d < dimension; d++)
	    x[d] = first[d] + ((c >> (dimension - 1 - d)) & 1);
	  tree_ids_append (t, l + 1, x);
	}
    }
  }
  for (int l = depth() + 1; l <= TREE_MAX_DEPTH + 1; l++)
    t->start[l] = t->n;
}

void tree_ids_free (TreeIds * t)
{
  nvdb_free (&t->lookup);
  free (t->index);
  *t = (TreeIds){0};
}
