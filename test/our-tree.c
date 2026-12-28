/* See test-tree.h */
#include <stdlib.h>
#include "tree.h"
#include "test-tree.h"

void * our_new (int level, int periodic) { return tree_new (level, periodic); }
void * our_like (const TreeLinks * h, int periodic)
{
  Tree * t = tree_new (0, periodic);
  for (int i = 0; i < h->nactive; i++) {      /* by level */
    int id = h->active [i], x [dimension];
    for (int d = 0; d < dimension; d++)
      x [d] = tree_x (h, id, d);
    if (tree_is_refined (h->flags [id]))
      tree_refine (t, our_get (t, tree_level (h, id), x));
  }
  tree_update (t);
  tree_commit (t);
  return t;
}
void our_free (void * t) { tree_free (t); }
const TreeLinks * our_links (const void * t) { return &((Tree *) t)->links; }
const uint8_t * our_nrefined (const void * t) { return ((Tree *) t)->nrefined; }
int our_get (const void * t, int l, const int * x)
{
  Index p;
  p.level = l;
  p.i = x [0];
#if dimension > 1
  p.j = x [1];
#endif
#if dimension > 2
  p.k = x [2];
#endif
  return tree_get (t, p);
}
int our_refine (void * t, int id) { return tree_refine (t, id); }
int our_coarsen (void * t, int id) { return tree_coarsen (t, id); }
int our_next (const void * t, int id)
{
  return id < 0 ? ((Tree *) t)->root : tree_next (t, id);
}
void our_update (void * t) { tree_update (t); }
void our_relist (void * t) { ((Tree *) t)->dirty = 1; tree_update (t); }
void our_commit (void * t) { tree_commit (t); }
void our_order (void * t) { tree_renumber ((Tree *) t, NULL); }
long our_check (const void * t) { return tree_errors (t); }
int our_scalar (void * t) { return tree_scalar_new (t); }
Real * our_data (const void * t, int s) { return ((Tree *) t)->data [s]; }
void our_boundary (void * t, int s, const TreeBC * bc, double L0)
{
  tree_boundary (t, s, bc, L0);
}
void our_changes (const void * t, int * added, int * removed)
{
  *added = family_added (((Tree *) t)->pool, NULL);
  *removed = family_removed (((Tree *) t)->pool, NULL);
}
size_t our_lookup_memory (const void * t)
{
  return nvdb_memory (&((Tree *) t)->lookup);
}

/* each iterator must visit the cells which have the right flags, once.
   Returns the number of errors */
long our_iterators (void * p)
{
  Tree * t = p;
  const TreeLinks * h = &t->links;
  long errors = 0;
  uint8_t * seen = calloc (h->n, 1);
#define VISITED(cond) for (int id = 0; id < h->n; id++) {                   \
    errors += seen [id] != (h->flags [id] && (cond)); seen [id] = 0; }
#define ACTIVE(id) (!(h->flags [id] & (TREE_NODE_IS_HALO | TREE_NODE_IS_BOUNDARY)))

  tree_foreach_leaf (t, id) seen [id]++;
  VISITED (h->flags [id] & TREE_NODE_LEAF);
  tree_foreach_cell (t, id) {
    errors += tree_level (h, id) > 0 && !seen [tree_parent (h, id)]; /* parent first */
    seen [id]++;
  }
  VISITED (ACTIVE (id));
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    tree_foreach_level (t, l, id) seen [id]++;
    VISITED (ACTIVE (id) && tree_level (h, id) == l);
    tree_foreach_level_or_leaf (t, l, id) seen [id]++;
    VISITED (ACTIVE (id) && (tree_level (h, id) == l ||
      (tree_level (h, id) < l && (h->flags [id] & TREE_NODE_LEAF))));
    tree_foreach_halo (t, l, id) seen [id]++;
    VISITED ((h->flags [id] & TREE_NODE_IS_HALO) && tree_level (h, id) == l);
  }
  tree_foreach_cell (t, id)
    if (tree_is_refined (h->flags [id]))
      tree_foreach_child (t, id, child) {
        errors += tree_parent (h, child) != id;
        seen [child]++;
      }
  VISITED (ACTIVE (id) && tree_level (h, id) > 0);
  for (int d = 0; d < dimension; d++) {
    tree_foreach_face (t, d, id) seen [id]++;
    VISITED (tree_beside (h, id, d, 0) >= 0 &&
             ((h->flags [id] | h->flags [tree_beside (h, id, d, 0)]) &
              TREE_NODE_LEAF) && !tree_is_refined (h->flags [id]) &&
             !tree_is_refined (h->flags [tree_beside (h, id, d, 0)]));
  }
  tree_foreach_leaf (t, id) {           /* a leaf has all its neighbours */
    int n = 0;
    tree_foreach_neighbor (t, id, i) n++;
    errors += n != TREE_NGROUPS;
  }
  free (seen);
  return errors;
}
