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

#define NEW(p, type) p = (type *) realloc (p, h->max*sizeof (type)); assert (p)

static void tree_links_alloc (TreeLinks * h, int n)
{
  if (n <= h->max)
    return;
  h->max = n + n/4;
  // the siblings share one entry
#define NEW_FAMILY(p, type)						\
  p = (type *) realloc (p, (h->max/TREE_NCHILDREN + 1)*sizeof (type));	\
  assert (p)
  NEW_FAMILY (h->level, uint8_t);
  NEW_FAMILY (h->parent, int);
  for (int d = 0; d < dimension; d++) {
    NEW_FAMILY (h->x[d], uint16_t);
  }
  for (int d = 0; d < TREE_NGROUPS; d++) {
    NEW_FAMILY (h->group[d], int);
  }
  NEW (h->child, int);
  NEW (h->leaves, int);
  NEW (h->active, int);
  for (int d = 0; d < dimension; d++) {
    NEW (h->faces[d], int);
  }
  NEW (h->flags, uint8_t);
}

/* empties a cache, with room for n edges */
static void hyperedges_init (HyperEdges * h, int n, int width, int run,
			     bool side)
{
  h->n = 0, h->width = width, h->run = run;
  if (n <= h->max)
    return;
  h->max = n + n/4;
  NEW (h->target, int);
  for (int w = 0; w < width; w++) {
    NEW (h->source[w], int);
  }
  if (side) {
    NEW (h->side, uint8_t);
  }
}
#undef NEW

static void hyperedges_free (HyperEdges * h)
{
  free (h->target);
  for (int w = 0; w < TREE_NCHILDREN; w++)
    free (h->source[w]);
  free (h->side);
}

/**
The groups of siblings around each group. */

static void tree_groups_update (TreeLinks * h, const TreeIds * t)
{
  int ngroup = t->n/TREE_NCHILDREN;
  for (int g = 0; g < ngroup; g++) {
    const TreeCell * c = &t->index[g*TREE_NCHILDREN];
    for (int dir = 0; dir < TREE_NGROUPS; dir++) {
      int y[dimension];
      for (int d = dimension - 1, q = dir; d >= 0; d--, q /= 3)
	y[d] = c->x[d] + 2*(q % 3 - 1);
      h->group[dir][g] = nvdb_get (&t->lookup, c->level, TREE_X (y));
    }
  }
}

/**
The cell inside the domain used by the ghost cell `id`, or -1 if none is
close enough, and the sides crossed. This follows `box_boundary_level()` in
[grid/tree.h](/src/grid/tree.h): first along the axes, then diagonals.

`mask()` is not supported: a side must be one of those of the box. */

static bool tree_is_inside (const TreeLinks * h, int id)
{
  return id >= 0 && h->flags[id] &&
    !(h->flags[id] & TREE_NODE_IS_BOUNDARY);
}

/* moves by o, without the axes which are not in `axes` */
static int tree_move (const TreeLinks * h, int id, const int * o, int axes)
{
  int m[3] = {0};
  for (int d = 0; d < dimension; d++)
    m[d] = axes & (1 << d) ? o[d] : 0;
  return tree_neighbor (h, id, TREE_X (m));
}

static int tree_side (const TreeIds * t, int id)
{
  Cell c = *((Cell *) tree_cell_data (t->index[id].level, t->index[id].x));
  int b = bid (c);
  assert (b >= 0 && b < 2*dimension);
  return 1 << b;
}

static int tree_ghost_source (const TreeLinks * h, const TreeIds * t,
			      int id, uint8_t * side)
{
  if (tree_id_is_copy (t, id)) { // as the cell of which it is a copy
    int x[dimension];
    for (int d = 0; d < dimension; d++)
      x[d] = tree_axis_is_periodic (d) ? GHOSTS : t->index[id].x[d];
    id = nvdb_get (&t->lookup, 0, TREE_X (x));
    if (id == TREE_ROOT_ID) {
      *side = 0;
      return id;
    }
  }
  for (int naxes = 1; naxes <= dimension; naxes++)
    for (int k = 1; k <= BGHOSTS; k++)
      for (int axes = 1; axes < (1 << dimension); axes++)
	if (__builtin_popcount (axes) == naxes)
	  for (int signs = 0; signs < (1 << dimension); signs++) {
	    if (signs & ~axes)
	      continue; // the sign of an axis which is not used
	    int o[dimension];
	    for (int d = 0; d < dimension; d++)
	      o[d] = signs & (1 << d) ? k : - k;
	    int source = tree_move (h, id, o, axes);
	    if (!tree_is_inside (h, source))
	      continue;
	    *side = 0;
	    if (naxes == 1)
	      *side = tree_side (t, id);
	    else
	      // seen from the source, the ghost cells one axis away from id
	      for (int d = 0; d < dimension; d++)
		if (axes & (1 << d)) {
		  int g = tree_move (h, id, o, axes & ~(1 << d));
		  if (g < 0 || tree_is_inside (h, g)) {
		    *side = 0;
		    break;
		  }
		  *side |= tree_side (t, g);
		}
	    if (*side)
	      return source;
	  }
  if (t->index[id].level == 0) {
    /* a corner of the root which is not at the same distance from its sides, with
       BGHOSTS = 2. Basilisk does not find the root (see tree_basilisk_fills()),
       but tree_mirror() does */
    *side = 0;
    for (int d = 0; d < dimension; d++)
      if (!tree_axis_is_periodic (d) && t->index[id].x[d] != GHOSTS)
	*side |= 1 << (2*d + (t->index[id].x[d] < GHOSTS));
    return TREE_ROOT_ID;
  }
  return -1;
}

/**
Does Basilisk give a value to this ghost cell of foreach_boundary_level()? It moves
by the same distance along all the axes. On level 0, which is a single cell, this
can end outside, and the value is `undefined`. */

static bool tree_basilisk_fills (Point point)
{
  int index[] = {point.i,
#if dimension > 1
		 point.j,
#endif
#if dimension > 2
		 point.k,
#endif
  }, distance = 0;
  if (point.level > 0)
    return true;
  for (int d = 0; d < dimension; d++) {
    int out = abs (index[d] - GHOSTS);
    if (out && distance && out != distance)
      return false;
    if (out)
      distance = out;
  }
  return true;
}

/**
Fills the hyperedges. The links must be up to date. */

static void tree_edges_update (TreeLinks * h, const TreeIds * t)
{
  int nhalo = 0, nghost = 0;
  for (int id = 0; id < h->n; id++) {
    nhalo += (h->flags[id] & TREE_NODE_IS_HALO) != 0;
    nghost += (h->flags[id] & TREE_NODE_IS_BOUNDARY) != 0;
  }
  HyperEdges * r = &h->edges[TREE_RESTRICTION];
  HyperEdges * p = &h->edges[TREE_PROLONGATION];
  HyperEdges * b = &h->edges[TREE_BOUNDARY];
  hyperedges_init (r, h->n - h->nleaves - nhalo - nghost, 1, TREE_NCHILDREN,
		   false);
  hyperedges_init (p, nhalo, TREE_NCHILDREN, 1, false);
  hyperedges_init (b, nghost, 1, 1, true);

  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    r->start[l] = r->n, p->start[l] = p->n, b->start[l] = b->n;
    for (int id = h->start[l]; id < h->start[l + 1]; id++)
      if (h->flags[id] & TREE_NODE_IS_BOUNDARY) {
	uint8_t side;
	int source = tree_ghost_source (h, t, id, &side);
	if (source >= 0) { // the others are too far: they are never used
	  b->target[b->n] = id;
	  b->source[0][b->n] = source;
	  b->side[b->n++] = side;
	}
      }
      else if (h->flags[id] & TREE_NODE_IS_HALO) {
	int parent = tree_parent (h, id), o[dimension];
	for (int d = 0; d < dimension; d++)
	  o[d] = tree_half (id, d) ? 1 : -1; // which half of the parent
	for (int w = 0; w < TREE_NCHILDREN; w++)
	  p->source[w][p->n] = tree_move (h, parent, o, w);
	p->target[p->n++] = id;
      }
      else if (h->flags[id] && !(h->flags[id] & TREE_NODE_LEAF)) {
	r->target[r->n] = id;
	r->source[0][r->n++] = h->child[id];
      }
  }
  r->start[TREE_MAX_DEPTH + 1] = r->n;
  p->start[TREE_MAX_DEPTH + 1] = p->n;
  b->start[TREE_MAX_DEPTH + 1] = b->n;

  h->halo = p->target; // the same list, not a copy
  h->nhalo = p->n;
  for (int l = 0; l < TREE_MAX_DEPTH + 2; l++)
    h->halostart[l] = p->start[l];
}

/**
The faces of the leaves, as in Basilisk's `foreach_face()`, and the coarse
faces which are replaced by finer ones, as in `halo_face()`.

A face is given by the cell on its right. If this cell and the one on the left
are

* leaf and leaf, or leaf and halo or ghost cell: it is a face of the list,
* leaf and refined: it is a coarse face. Its fine faces are the left faces of
  the children which touch it. Halo children are as good as others. */

static void tree_faces_update (TreeLinks * h)
{
  for (int d = 0; d < dimension; d++) {
    HyperEdges * a = &h->edges[TREE_FLUX + d];
    int ncoarse = 0, bit = 1 << (dimension - 1 - d); // of the child number
    h->nfaces[d] = 0;
    for (int pass = 0; pass < 2; pass++) { // counts, then fills
      if (pass)
	hyperedges_init (a, ncoarse, TREE_NCHILDREN/2, 1, false);
      for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
	a->start[l] = a->n;
	for (int id = h->start[l]; id < h->start[l + 1]; id++) {
	  int left = tree_beside (h, id, d, 0);
	  if (left < 0)
	    continue;
	  bool leaf = h->flags[id] & TREE_NODE_LEAF;
	  bool leafleft = h->flags[left] & TREE_NODE_LEAF;
	  if (!leaf && !leafleft)
	    continue;
	  if (!tree_is_refined (h->flags[id]) &&
	      !tree_is_refined (h->flags[left])) {
	    if (pass)
	      h->faces[d][h->nfaces[d]++] = id;
	  }
	  else if (!pass)
	    ncoarse++;
	  else {
	    for (int c = 0, w = 0; c < TREE_NCHILDREN; c++)
	      if (!(c & bit))
		a->source[w++][a->n] = h->child[id] + c;
	    a->target[a->n++] = id;
	  }
	}
      }
    }
    a->start[TREE_MAX_DEPTH + 1] = a->n;
  }
}

/**
Fills the links from the lookup table. `h` must be zero the first time. */

trace
void tree_links_update (TreeLinks * h, const TreeIds * t)
{
  const NanoVDB * m = &t->lookup;
  tree_links_alloc (h, t->n);
  h->n = t->n;
  h->periodic = 0;
  for (int d = 0; d < dimension; d++)
    h->periodic |= tree_axis_is_periodic (d) << d;
  h->nleaves = h->nactive = 0;
  for (int l = 0; l < TREE_MAX_DEPTH + 2; l++)
    h->start[l] = t->start[l];

  for (int id = 0; id < t->n; id++) {
    int l = t->index[id].level, x[dimension], y[dimension];
    for (int d = 0; d < dimension; d++)
      x[d] = t->index[id].x[d];

    if (id % TREE_NCHILDREN == 0) { // the same for its siblings
      int f = id/TREE_NCHILDREN;
      for (int d = 0; d < dimension; d++) {
	y[d] = (x[d] + GHOSTS)/2;
	h->x[d][f] = x[d];
      }
      h->parent[f] = nvdb_get (m, l - 1, TREE_X (y));
      h->level[f] = l;
    }

    bool copy = tree_id_is_copy (t, id); // it has the same children
    for (int d = 0; d < dimension; d++)
      y[d] = 2*(copy && tree_axis_is_periodic (d) ? GHOSTS : x[d]) - GHOSTS;
    h->child[id] = nvdb_get (m, l + 1, TREE_X (y));

    if (!tree_id_is_used (t, id)) {
      h->flags[id] = 0;
      h->child[id] = -1;
      continue;
    }

    Cell c = *((Cell *) tree_cell_data (l, x));
    uint8_t flags = 0;
    if (is_boundary (c) || tree_id_is_copy (t, id))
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
    if (!(flags & (TREE_NODE_IS_HALO | TREE_NODE_IS_BOUNDARY)))
      h->active[h->nactive++] = id;
  }

  /* ids increase with the level, so these lists are sorted by level */
  for (int l = 0, i = 0, j = 0; l < TREE_MAX_DEPTH + 2; l++) {
    while (i < h->nleaves && tree_level (h, h->leaves[i]) < l)
      i++;
    while (j < h->nactive && tree_level (h, h->active[j]) < l)
      j++;
    h->leafstart[l] = i, h->activestart[l] = j;
  }
  tree_groups_update (h, t);
  tree_edges_update (h, t);
  tree_faces_update (h);
}

void tree_links_free (TreeLinks * h)
{
  for (int d = 0; d < dimension; d++)
    free (h->x[d]), free (h->faces[d]);
  for (int d = 0; d < TREE_NGROUPS; d++)
    free (h->group[d]);
  for (int k = 0; k < TREE_NEDGES; k++) // this frees h->halo
    hyperedges_free (&h->edges[k]);
  free (h->parent);
  free (h->child);
  free (h->leaves);
  free (h->active);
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
    f[id] = tree_id_is_used (t, id) ? ((real *) (c + sizeof (Cell)))[s.i] : 0.;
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
    if (tree_id_is_used (t, id) && !tree_id_is_copy (t, id))
      ((real *) (c + sizeof (Cell)))[s.i] = f[id];
  }
}
