/**
# From Basilisk's tree to flat arrays

To be included after the grid, in a program compiled with qcc. After each
change of the mesh:

~~~literatec
tree_ids_update (&t);
tree_links_update (&h, &t);
boundary ({p});               // halo and ghost cells must be up to date
Real * a = tree_field_get (&t, p);
~~~
*/

#include "tree-ids.h"
#include "tree-links.h"

static void tree_links_alloc (TreeLinks * h, int n)
{
  if (n <= h->max)
    return;
  h->max = n + n/4;
#define NEW(p, type) p = (type *) realloc (p, h->max*sizeof (type)); assert (p)
  for (int d = 0; d < 2*dimension; d++) {
    NEW (h->nbr[d], int);
  }
  NEW (h->parent, int);
  NEW (h->child, int);
  NEW (h->leaves, int);
  NEW (h->flags, uint8_t);
  NEW (h->level, uint8_t);
#undef NEW
}

/**
Fills the links from the lookup table. `h` must be zero the first time. */

trace
void tree_links_update (TreeLinks * h, const TreeIds * t)
{
  const NanoVDB * m = &t->lookup;
  tree_links_alloc (h, t->n);
  h->n = t->n;
  h->nleaves = 0;
  for (int l = 0; l < TREE_MAX_DEPTH + 2; l++)
    h->start[l] = t->start[l];

  for (int id = 0; id < t->n; id++) {
    int l = t->index[id].level, x[dimension], y[dimension];
    for (int d = 0; d < dimension; d++)
      x[d] = t->index[id].x[d];

    for (int d = 0; d < dimension; d++) {
      x[d]--;
      h->nbr[NBR (d, 0)][id] = nvdb_get (m, l, TREE_X (x));
      x[d] += 2;
      h->nbr[NBR (d, 1)][id] = nvdb_get (m, l, TREE_X (x));
      x[d]--;
    }

    for (int d = 0; d < dimension; d++)
      y[d] = (x[d] + GHOSTS)/2;
    h->parent[id] = nvdb_get (m, l - 1, TREE_X (y));

    for (int d = 0; d < dimension; d++)
      y[d] = 2*x[d] - GHOSTS;
    h->child[id] = nvdb_get (m, l + 1, TREE_X (y));

    Cell c = *((Cell *) tree_cell_data (l, x));
    uint8_t flags = 0;
    if (is_boundary (c))
      flags |= TREE_NODE_IS_BOUNDARY;
    else if (is_leaf (c)) {
      flags |= TREE_NODE_LEAF;
      h->leaves[h->nleaves++] = id;
    }
    else if (is_prolongation (c))
      flags |= TREE_NODE_IS_HALO;
    if (h->child[id] >= 0)
      flags |= TREE_NODE_HAS_CHILDREN;
    h->flags[id] = flags;
    h->level[id] = l;
  }
}

void tree_links_free (TreeLinks * h)
{
  for (int d = 0; d < 2*dimension; d++)
    free (h->nbr[d]);
  free (h->parent);
  free (h->child);
  free (h->leaves);
  free (h->flags);
  free (h->level);
  *h = (TreeLinks){0};
}

/**
Copies a scalar between Basilisk's cells and an array indexed by id. The
array is `nvdb_new_scalar (&t->lookup, s.i)`: it belongs to `t`. */

trace
Real * tree_field_get (TreeIds * t, scalar s)
{
  Real * f = nvdb_new_scalar (&t->lookup, s.i);
  for (int id = 0; id < t->n; id++) {
    char * c = tree_cell_data (t->index[id].level, t->index[id].x);
    f[id] = ((real *) (c + sizeof (Cell)))[s.i];
  }
  return f;
}

trace
void tree_field_set (const TreeIds * t, scalar s)
{
  const Real * f = nvdb_get_scalar (&t->lookup, s.i);
  assert (f);
  for (int id = 0; id < t->n; id++) {
    char * c = tree_cell_data (t->index[id].level, t->index[id].x);
    ((real *) (c + sizeof (Cell)))[s.i] = f[id];
  }
}
