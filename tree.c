#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tree.h"

#define NOT_ACTIVE (TREE_NODE_IS_HALO | TREE_NODE_IS_BOUNDARY)

static void tree_error (const char * message)
{
  fprintf (stderr, "tree: %s\n", message);
  abort ();
}

/**
## Lookup

With periodic boundaries several indices share one cell: they must all return
the same id, except on level 0 where they are copies. d is the axis being looped
over. id = -1 removes the cell. */

static void lookup_set (Tree * t, int l, int * x, int d, int id)
{
  if (d == dimension) {
#if dimension == 1
    if (id < 0) nvdb_remove (&t->lookup, l, x [0]);
    else        nvdb_insert (&t->lookup, l, x [0], id);
#elif dimension == 2
    if (id < 0) nvdb_remove (&t->lookup, l, x [0], x [1]);
    else        nvdb_insert (&t->lookup, l, x [0], x [1], id);
#else
    if (id < 0) nvdb_remove (&t->lookup, l, x [0], x [1], x [2]);
    else        nvdb_insert (&t->lookup, l, x [0], x [1], x [2], id);
#endif
  }
  else if (l == 0 || !(t->periodic & (1 << d)))
    lookup_set (t, l, x, d + 1, id);
  else {
    int xd = x [d], period = 1 << l;
    for (x [d] = xd % period; x [d] < nvdb_width (l); x [d] += period)
      lookup_set (t, l, x, d + 1, id);
    x [d] = xd;
  }
}

static void lookup_cell (Tree * t, int cell, int id)
{
  int x [dimension];
  for (int d = 0; d < dimension; d++)
    x [d] = tree_x (&t->links, cell, d);
  lookup_set (t, tree_level (&t->links, cell), x, 0, id);
}

/**
## Families */

/* The flags of cell id, or its children, are not the same any more: the card
   needs this family. See tree_changes() */
static void touch (Tree * t, int id)
{
  if (id >= t->nroot)
    t->changed [id >> dimension] = 1;
}

/* the cell which counts, if this one is a copy */
static int not_a_copy (const Tree * t, int id)
{
  return id >= 0 && id < t->nroot ? t->cell [id] : id;
}

/* The copies of level 0 follow their cell. Only with periodic boundaries */
static void update_copies (Tree * t)
{
  TreeLinks * h = &t->links;
  if (t->periodic)
    for (int id = 0; id < t->nroot; id++) {
      int from = t->cell [id];
      if (from == id)
        continue;
      h->child [id] = h->child [from];
      h->flags [id] = TREE_NODE_IS_BOUNDARY |
        (h->flags [from] & TREE_NODE_HAS_CHILDREN);
      t->nrefined [id] = t->nrefined [from];
      for (int s = 0; s < t->maxscalar; s++)
        if (t->data [s])
          t->data [s][id] = t->data [s][from];
    }
}

/* Gives children to a cell. They are halo cells, or ghost cells if their parent
is one. The links between families go both ways. */

static void new_family (Tree * t, int parent)
{
  TreeLinks * h = &t->links;
  int f = family_alloc (t->pool);        /* this can move the arrays */
  int first = family_first (t->pool, f), l = tree_level (h, parent) + 1;
  uint8_t flags = h->flags [parent] & TREE_NODE_IS_BOUNDARY ?
    TREE_NODE_IS_BOUNDARY : TREE_NODE_IS_HALO;
  h->child [parent] = first;
  h->flags [parent] |= TREE_NODE_HAS_CHILDREN;
  if (parent < t->nroot)
    update_copies (t);     /* used below, as are their values in tree_refine() */
  touch (t, first);
  touch (t, parent);

  h->level [f] = l;
  h->parent [f] = parent;
  for (int d = 0; d < dimension; d++)
    h->x [d][f] = 2*tree_x (h, parent, d) - GHOSTS;
  for (int c = 0; c < TREE_NCHILDREN; c++) {
    int id = first + c;
    h->flags [id] = flags;
    h->child [id] = -1;
    t->nrefined [id] = 0;
    lookup_cell (t, id, id);
  }
  /* The values are zero, as in Basilisk: ghost cells can be read before the
     next tree_boundary(), by tree_refine() */
  for (int s = 0; s < t->maxscalar; s++)
    if (t->data [s])
      memset (t->data [s] + first, 0, TREE_NCHILDREN*sizeof (Real));

  /* The families around this one are the children of the cells around its
     parent. In direction TREE_NGROUPS - 1 - dir, theirs is this one. */
  for (int dir = 0; dir < TREE_NGROUPS; dir++) {
    int n = tree_neighbor_dir (h, parent, dir);
    int g = n < 0 ? -1 : h->child [n];
    h->group [dir][f] = g;
    if (g >= 0)
      h->group [TREE_NGROUPS - 1 - dir][g >> dimension] = first;
  }
}

static void free_family (Tree * t, int parent)
{
  TreeLinks * h = &t->links;
  int first = h->child [parent], f = first >> dimension;
  for (int dir = 0; dir < TREE_NGROUPS; dir++) {
    int g = h->group [dir][f];
    if (g >= 0)
      h->group [TREE_NGROUPS - 1 - dir][g >> dimension] = -1;
  }
  for (int id = first; id < first + TREE_NCHILDREN; id++) {
    lookup_cell (t, id, -1);
    h->flags [id] = 0;
  }
  h->child [parent] = -1;
  h->flags [parent] &= ~TREE_NODE_HAS_CHILDREN;
  touch (t, first);
  touch (t, parent);
  family_free (t->pool, f);
}

/**
## Refine and coarsen */

/* The mesh only: no balance, no values */
int tree_split (Tree * t, int id)
{
  TreeLinks * h = &t->links;
  /* its own children first, to have them close to those of the last cell */
  if (t->nrefined [id] == 0)
    new_family (t, id);
  for (int dir = 0; dir < TREE_NGROUPS; dir++) {
    int n = not_a_copy (t, tree_neighbor_dir (h, id, dir));
    if (n >= 0 && t->nrefined [n]++ == 0 && n != id)
      new_family (t, n);
  }
  if (id < t->nroot)
    update_copies (t);

  int first = h->child [id];
  for (int c = 0; c < TREE_NCHILDREN; c++)
    h->flags [first + c] = TREE_NODE_LEAF;
  h->flags [id] &= ~TREE_NODE_LEAF;
  touch (t, first);
  touch (t, id);
  t->dirty = 1;
  return first;
}

void tree_merge (Tree * t, int id)
{
  TreeLinks * h = &t->links;
  int first = h->child [id];
  h->flags [id] |= TREE_NODE_LEAF;
  for (int c = 0; c < TREE_NCHILDREN; c++)
    h->flags [first + c] = TREE_NODE_IS_HALO;
  touch (t, first);
  touch (t, id);
  for (int dir = 0; dir < TREE_NGROUPS; dir++) {
    int n = not_a_copy (t, tree_neighbor_dir (h, id, dir));
    if (n >= 0 && --t->nrefined [n] == 0)
      free_family (t, n);
  }
  if (id < t->nroot)
    update_copies (t);
  t->dirty = 1;
}

int tree_refine (Tree * t, int id)
{
  TreeLinks * h = &t->links;
  if (id < 0 || !(h->flags [id] & TREE_NODE_LEAF) ||
      tree_level (h, id) == TREE_MAX_DEPTH)
    return -1;

  /* 2:1 balance: a halo cell next to a refined one would be too coarse. Its
     parent is a leaf, and refining it makes the halo cell a leaf. */
  for (int dir = 0; dir < TREE_NGROUPS; dir++) {
    int n = tree_neighbor_dir (h, id, dir);
    if (n >= 0 && (h->flags [n] & TREE_NODE_IS_HALO))
      tree_refine (t, tree_parent (h, n));
  }

  int first = tree_split (t, id);
  for (int s = 0; s < t->maxscalar; s++)
    if (t->data [s] && t->refine [s])
      t->refine [s] (t, id, s);
  return first;
}

int tree_coarsen (Tree * t, int id)
{
  TreeLinks * h = &t->links;
  if (id < 0 || !h->flags [id] || !tree_is_refined (h->flags [id]))
    return 0;
  int first = h->child [id];
  for (int c = 0; c < TREE_NCHILDREN; c++)
    if (t->nrefined [first + c])
      return 0;

  for (int s = 0; s < t->maxscalar; s++)
    if (t->data [s] && t->coarsen [s])
      t->coarsen [s] (t, id, s);

  tree_merge (t, id);
  return 1;
}

/**
## Creation */

Tree * tree_new (int level, int periodic)
{
  if (level < 0 || level > TREE_MAX_DEPTH)
    tree_error ("tree_new: this level is not possible");
  Tree * t = (Tree *) calloc (1, sizeof (Tree));
  if (!t)
    tree_error ("out of memory");
  TreeLinks * h = &t->links;
  t->periodic = periodic & ((1 << dimension) - 1);
  nvdb_init (&t->lookup);

  h->periodic = t->periodic;
  t->nroot = TREE_NLEVEL0;
  t->root = TREE_ROOT_ID;

  t->pool = family_pool_new (0, 0);
  family_attach_cells (t->pool, h->flags);
  family_attach_cells (t->pool, h->child);
  family_attach_cells (t->pool, t->nrefined);
  family_attach (t->pool, h->level);
  family_attach (t->pool, h->parent);
  for (int d = 0; d < dimension; d++)
    family_attach (t->pool, h->x [d]);
  for (int dir = 0; dir < TREE_NGROUPS; dir++)
    family_attach (t->pool, h->group [dir]);
  family_attach (t->pool, t->changed);
  h->start [1] = t->nroot;

  /* level 0: see tree-links.h. The families are 0 to TREE_NGROUPS - 1, in the
     order of the directions, and are never freed */
  for (int f = 0; f < TREE_NGROUPS; f++) {
    family_alloc (t->pool);
    h->level [f] = 0;
    h->parent [f] = -1;
    for (int d = 0, step = TREE_NGROUPS/3; d < dimension; d++, step /= 3)
      h->x [d][f] = 2*(f/step % 3);
    for (int dir = 0; dir < TREE_NGROUPS; dir++) {
      int g = 0;
      for (int d = 0, step = TREE_NGROUPS/3; d < dimension; d++, step /= 3) {
        int i = f/step % 3 + dir/step % 3 - 1;
        g = g < 0 || i < 0 || i > 2 ? -1 : 3*g + i;
      }
      h->group [dir][f] = g < 0 ? -1 : g << dimension;
    }
  }
  for (int id = 0; id < t->nroot; id++) {
    int used = 1, cell = 0, sibling = 0;
    for (int d = 0; d < dimension; d++) {
      int i = tree_x (h, id, d);
      used &= i < nvdb_width (0);
      if (t->periodic & (1 << d))
        i = GHOSTS;                      /* a copy of this one */
      cell = 3*cell + i/2, sibling = 2*sibling + i % 2;
    }
    t->cell [id] = used ? (cell << dimension) + sibling : id;
    h->flags [id] = id == t->root ? TREE_NODE_LEAF :
      used ? TREE_NODE_IS_BOUNDARY : 0;
    h->child [id] = -1;
    t->nrefined [id] = 0;
    if (used)
      lookup_cell (t, id, id);
  }
  t->dirty = 1;

  for (int l = 0; l < level; l++) {
    tree_update (t);
    tree_foreach_leaf (t, id)            /* only links.leaves is read here, */
      tree_refine (t, id);               /* and it stays until the update   */
  }
  tree_update (t);
  tree_commit (t);
  return t;
}

int tree_bghosts (void)
{
  return BGHOSTS;
}

static void edges_free (HyperEdges * a)
{
  free (a->target);
  for (int w = 0; w < TREE_NCHILDREN; w++)
    free (a->source [w]);
  free (a->side);
}

void tree_free (Tree * t)
{
  if (!t)
    return;
  TreeLinks * h = &t->links;
  family_pool_destroy (t->pool);         /* and all the arrays attached */
  nvdb_free (&t->lookup);
  free (h->leaves);
  free (h->active);
  for (int d = 0; d < dimension; d++)
    free (h->faces [d]);
  for (int k = 0; k < TREE_NEDGES; k++)  /* this frees h->halo */
    edges_free (&h->edges [k]);
  free (t->order);
  free (t);
}

void tree_commit (Tree * t)
{
  family_commit (t->pool);
  memset (t->changed, 0, family_end (t->pool));
}

int tree_changes (const Tree * t, TreeChange * list, int * start)
{
  const TreeLinks * h = &t->links;
  int n = family_end (t->pool), next [TREE_MAX_DEPTH + 2] = {0};
  /* sorted by level. There is no family of level 0: these are the removed */
#define LEVEL(id) (h->flags [id] ? tree_level (h, id) : 0)
  for (int f = 0; f < n; f++)
    if (t->changed [f])
      next [LEVEL (family_first (t->pool, f)) + 1]++;
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    next [l + 1] += next [l];
  int total = next [TREE_MAX_DEPTH + 1];
  if (start)
    memcpy (start, next, sizeof (next));
  if (list)
    for (int f = 0; f < n; f++)
      if (t->changed [f]) {
        int first = family_first (t->pool, f);
        TreeChange * c = &list [next [LEVEL (first)]++];
        c->family = f;
        c->parent = h->flags [first] ? tree_parent (h, first) : -1;
        memcpy (c->flags, h->flags + first, TREE_NCHILDREN);
      }
#undef LEVEL
  return total;
}

/**
## Lists

Ids are not sorted by level, so the cells are first sorted: those of level l
are order[start[l]] to order[start[l + 1] - 1], by increasing id. */

static void * renew (void * p, size_t n, size_t size)
{
  free (p);
  if (!(p = malloc ((n ? n : 1)*size)))
    tree_error ("out of memory");
  return p;
}

static void sort_by_level (Tree * t, int * start)
{
  TreeLinks * h = &t->links;
  if (h->n > t->maxorder) {
    t->maxorder = h->max;
    t->order = (int *) renew (t->order, h->max, sizeof (int));
    h->leaves = (int *) renew (h->leaves, h->max, sizeof (int));
    h->active = (int *) renew (h->active, h->max, sizeof (int));
    for (int d = 0; d < dimension; d++)
      h->faces [d] = (int *) renew (h->faces [d], h->max, sizeof (int));
  }
  int next [TREE_MAX_DEPTH + 2] = {0};
  for (int id = 0; id < h->n; id++)
    if (h->flags [id])
      next [tree_level (h, id) + 1]++;
  start [0] = 0;
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    start [l + 1] = next [l + 1] += next [l];
  for (int id = 0; id < h->n; id++)
    if (h->flags [id])
      t->order [next [tree_level (h, id)]++] = id;
}

/* empties a cache, with room for n edges */
static void edges_init (HyperEdges * a, int n, int width, int run, int side)
{
  a->n = 0, a->width = width, a->run = run;
  if (n <= a->max && a->target)
    return;
  a->max = n + n/4;
  a->target = (int *) renew (a->target, a->max, sizeof (int));
  for (int w = 0; w < width; w++)
    a->source [w] = (int *) renew (a->source [w], a->max, sizeof (int));
  if (side)
    a->side = (uint8_t *) renew (a->side, a->max, sizeof (uint8_t));
}

static void update_edges (Tree * t, const int * start)
{
  TreeLinks * h = &t->links;
  int nhalo = 0, nghost = 0, n = start [TREE_MAX_DEPTH + 1];
  for (int i = 0; i < n; i++) {
    nhalo += (h->flags [t->order [i]] & TREE_NODE_IS_HALO) != 0;
    nghost += (h->flags [t->order [i]] & TREE_NODE_IS_BOUNDARY) != 0;
  }
  HyperEdges * r = &h->edges [TREE_RESTRICTION];
  HyperEdges * p = &h->edges [TREE_PROLONGATION];
  HyperEdges * b = &h->edges [TREE_BOUNDARY];
  edges_init (r, h->nactive - h->nleaves, 1, TREE_NCHILDREN, 0);
  edges_init (p, nhalo, TREE_NCHILDREN, 1, 0);
  edges_init (b, nghost, 1, 1, 1);

  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    r->start [l] = r->n, p->start [l] = p->n, b->start [l] = b->n;
    for (int i = start [l]; i < start [l + 1]; i++) {
      int id = t->order [i];
      if (h->flags [id] & TREE_NODE_IS_BOUNDARY) {
        uint8_t side;
        int source = tree_mirror (h, id, &side);
        if (source >= 0) {   /* the others are too far: they are never used */
          b->target [b->n] = id;
          b->source [0][b->n] = source;
          b->side [b->n++] = side;
        }
      }
      else if (h->flags [id] & TREE_NODE_IS_HALO) {
        int o [dimension];
        for (int d = 0; d < dimension; d++)
          o [d] = tree_half (id, d) ? 1 : -1;     /* which half of the parent */
        for (int w = 0; w < TREE_NCHILDREN; w++)
          p->source [w][p->n] = tree_offset (h, tree_parent (h, id), o, w);
        p->target [p->n++] = id;
      }
      else if (!(h->flags [id] & TREE_NODE_LEAF)) {
        r->target [r->n] = id;
        r->source [0][r->n++] = h->child [id];
      }
    }
  }
  r->start [TREE_MAX_DEPTH + 1] = r->n;
  p->start [TREE_MAX_DEPTH + 1] = p->n;
  b->start [TREE_MAX_DEPTH + 1] = b->n;

  h->halo = p->target;                   /* the same list, not a copy */
  h->nhalo = p->n;
  memcpy (h->halostart, p->start, sizeof (p->start));
}

/* The faces of the leaves, and the coarse faces which are replaced by finer
   ones: see tree_faces_update() in test/tree-fields.h */
static void update_faces (Tree * t, const int * start)
{
  TreeLinks * h = &t->links;
  for (int d = 0; d < dimension; d++) {
    HyperEdges * a = &h->edges [TREE_FLUX + d];
    int ncoarse = 0, bit = 1 << (dimension - 1 - d);   /* of the child */
    for (int pass = 0; pass < 2; pass++) {             /* counts, then fills */
      if (pass)
        edges_init (a, ncoarse, TREE_NCHILDREN/2, 1, 0);
      h->nfaces [d] = 0;
      for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
        a->start [l] = a->n;
        for (int i = start [l]; i < start [l + 1]; i++) {
          int id = t->order [i], left = tree_beside (h, id, d, 0);
          if (left < 0 ||
              !((h->flags [id] | h->flags [left]) & TREE_NODE_LEAF))
            continue;
          if (!tree_is_refined (h->flags [id]) &&
              !tree_is_refined (h->flags [left]))
            h->faces [d][h->nfaces [d]++] = id;
          else if (!pass)
            ncoarse++;
          else {
            for (int c = 0, w = 0; c < TREE_NCHILDREN; c++)
              if (!(c & bit))
                a->source [w++][a->n] = h->child [id] + c;
            a->target [a->n++] = id;
          }
        }
      }
    }
    a->start [TREE_MAX_DEPTH + 1] = a->n;
  }
}

void tree_update (Tree * t)
{
  if (!t->dirty)
    return;
  TreeLinks * h = &t->links;
  int start [TREE_MAX_DEPTH + 2];
  h->n = family_ids (t->pool);
  h->max = family_first (t->pool, family_max (t->pool));
  for (int l = 2; l < TREE_MAX_DEPTH + 2; l++)
    h->start [l] = h->n;                 /* no meaning here */
  sort_by_level (t, start);

  h->nleaves = h->nactive = 0;
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    h->leafstart [l] = h->nleaves, h->activestart [l] = h->nactive;
    for (int i = start [l]; i < start [l + 1]; i++) {
      int id = t->order [i];
      if (h->flags [id] & TREE_NODE_LEAF)
        h->leaves [h->nleaves++] = id;
      if (!(h->flags [id] & NOT_ACTIVE))
        h->active [h->nactive++] = id;
    }
  }
  h->leafstart [TREE_MAX_DEPTH + 1] = h->nleaves;
  h->activestart [TREE_MAX_DEPTH + 1] = h->nactive;

  update_edges (t, start);
  update_faces (t, start);
  t->dirty = 0;
}

/**
## Renumbering

The families of level l + 1 are taken in the order of their parents in level
l, so each level follows the same curve as the one before, only finer. */

int tree_order (const Tree * t, int * order)
{
  const TreeLinks * h = &t->links;
  int n = 0;
  while (n < TREE_NGROUPS)
    order [n] = n, n++;                               /* level 0 */
  for (int i = 0; i < n; i++) {                       /* n grows in the loop */
    int first = family_first (t->pool, order [i]);
    for (int id = first; id < first + TREE_NCHILDREN; id++) {
      int child = h->child [id];
      if (child >= 0 && tree_parent (h, child) == id)      /* not those of a copy */
        order [n++] = child >> dimension;
    }
  }
  return n;
}

void tree_renumber (Tree * t, const int * order)
{
  TreeLinks * h = &t->links;
  int n = family_used (t->pool), * list = NULL;
  if (tree_changes (t, NULL, NULL))
    tree_error ("tree_renumber: call tree_commit() before");
  int * to = (int *) malloc ((family_end (t->pool) + 1)*sizeof (int));
  if (!to || (!order && !(list = (int *) malloc ((n + 1)*sizeof (int)))))
    tree_error ("out of memory");
  if (!order)
    tree_order (t, list), order = list;
  for (int f = 0; f < n; f++)
    to [order [f]] = f;

  family_renumber (t->pool, order);
  /* the ids in the arrays: all per family, but not child */
#define NEW_ID(id) ((id) < 0 ? (id) : (to [(id) >> dimension] << dimension) \
                    + ((id) & (TREE_NCHILDREN - 1)))
  int nid = family_ids (t->pool);
  OMP_LOOP
  for (int i = 0; i < TREE_NGROUPS + 2; i++) {
    int * a = i < TREE_NGROUPS ? h->group [i] :
      i == TREE_NGROUPS ? h->parent : h->child;
    int na = i <= TREE_NGROUPS ? n : nid;
    for (int j = 0; j < na; j++)
      a [j] = NEW_ID (a [j]);
  }
#undef NEW_ID
  nvdb_renumber (&t->lookup, 0, TREE_NCHILDREN, to);
  t->dirty = 1;
  free (to);
  free (list);
}

int tree_next (const Tree * t, int id)
{
  const TreeLinks * h = &t->links;
  if (tree_is_refined (h->flags [id]))
    return h->child [id];
  /* up, as long as this is the last child */
  while (id >= t->nroot &&
         (id & (TREE_NCHILDREN - 1)) == TREE_NCHILDREN - 1)
    id = tree_parent (h, id);
  return id < t->nroot ? -1 : id + 1;
}

/**
## Scalars */

int tree_scalar_new (Tree * t)
{
  int s = 0;
  while (s < TREE_MAX_SCALARS && t->data [s])
    s++;
  if (s == TREE_MAX_SCALARS)
    return -1;
  family_attach_cells (t->pool, t->data [s]);
  t->refine [s] = tree_refine_bilinear;
  t->coarsen [s] = tree_coarsen_average;
  if (s >= t->maxscalar)
    t->maxscalar = s + 1;
  return s;
}

void tree_scalar_free (Tree * t, int s)
{
  family_detach (t->pool, t->data [s]);
}

/* bilinear interpolation between the parent of a cell and its neighbours, as
   bilinear() in Basilisk */
static double bilinear (const Real * a, const int * source)
{
  double sum = 0;
  for (int w = 0; w < TREE_NCHILDREN; w++) {
    double weight = 1;
    for (int d = 0; d < dimension; d++)
      weight *= w & (1 << d) ? 0.25 : 0.75;
    sum += weight*a [source [w]];
  }
  return sum;
}

void tree_refine_bilinear (Tree * t, int id, int s)
{
  const TreeLinks * h = &t->links;
  Real * a = t->data [s];
  for (int c = 0; c < TREE_NCHILDREN; c++) {
    int o [dimension], source [TREE_NCHILDREN];
    for (int d = 0; d < dimension; d++)
      o [d] = (c >> (dimension - 1 - d)) & 1 ? 1 : -1;
    for (int w = 0; w < TREE_NCHILDREN; w++)
      source [w] = tree_offset (h, id, o, w);
    a [h->child [id] + c] = bilinear (a, source);
  }
}

void tree_refine_injection (Tree * t, int id, int s)
{
  Real * a = t->data [s];
  tree_foreach_child (t, id, child)
    a [child] = a [id];
}

void tree_coarsen_average (Tree * t, int id, int s)
{
  Real * a = t->data [s];
  double sum = 0;
  tree_foreach_child (t, id, child)
    sum += a [child];
  a [id] = sum/TREE_NCHILDREN;
}

void tree_boundary (Tree * t, int s, const TreeBC * bc, double L0)
{
  tree_update (t);
  const TreeLinks * h = &t->links;
  const HyperEdges * r = &h->edges [TREE_RESTRICTION];
  const HyperEdges * p = &h->edges [TREE_PROLONGATION];
  const HyperEdges * b = &h->edges [TREE_BOUNDARY];
  Real * a = t->data [s];
  for (int l = TREE_MAX_DEPTH; l >= 0; l--)
    for (int e = r->start [l]; e < r->start [l + 1]; e++)
      tree_coarsen_average (t, r->target [e], s);
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    for (int e = p->start [l]; e < p->start [l + 1]; e++) {
      int source [TREE_NCHILDREN];
      for (int w = 0; w < TREE_NCHILDREN; w++)
        source [w] = p->source [w][e];
      a [p->target [e]] = bilinear (a, source);
    }
    for (int e = b->start [l]; e < b->start [l + 1]; e++) {
      double v = a [b->source [0][e]], sum = v;
      for (int i = 0; i < 2*dimension; i++)
        if (b->side [e] & (1 << i))
          sum += bc [i].a*v + bc [i].b + bc [i].c*L0/(1 << l) - v;
      a [b->target [e]] = sum;
    }
  }
}

/**
## Checks

The links were set step by step by tree_refine(), tree_coarsen() and
tree_update(). They are compared here with what the lookup table gives. */

#define CHECK(cond) do { if (!(cond) && errors++ < 5)                       \
      fprintf (stderr, "tree_errors: cell %d: %s\n", id, #cond); } while (0)

long tree_errors (const Tree * t)
{
  const TreeLinks * h = &t->links;
  long errors = 0;
  int noffset = 1, nused = 1;
  for (int d = 0; d < dimension; d++)
    noffset *= 5, nused *= nvdb_width (0);
  for (int f = 0; f < TREE_NGROUPS; f++) {
    int id = family_first (t->pool, f);
    CHECK (family_is_used (t->pool, f));
  }
  for (int f = TREE_NGROUPS; f < family_end (t->pool); f++) {
    int id = family_first (t->pool, f), used = family_is_used (t->pool, f);
    nused += used*TREE_NCHILDREN;
    for (int c = 0; c < TREE_NCHILDREN; c++, id++)
      CHECK ((h->flags [id] != 0) == used);
  }

  int n = 0;
  for (int id = 0; id < family_ids (t->pool); id++) {
    uint8_t flags = h->flags [id];
    if (!flags)
      continue;
    n++;
    Index p = tree_index (t, id);
    CHECK (tree_get (t, p) == id);
    int from = not_a_copy (t, id);
    if (from != id) {
      CHECK (flags == (TREE_NODE_IS_BOUNDARY |
                       (h->flags [from] & TREE_NODE_HAS_CHILDREN)));
      CHECK (h->child [id] == h->child [from] && tree_parent (h, id) == -1 &&
             t->nrefined [id] == t->nrefined [from]);
      continue;
    }
    CHECK (p.level == 0 ? tree_parent (h, id) == -1 :
           tree_parent (h, id) == tree_get (t, index_parent (p)));
    int kind = !!(flags & TREE_NODE_LEAF) + !!(flags & TREE_NODE_IS_HALO) +
      !!(flags & TREE_NODE_IS_BOUNDARY);
    CHECK (kind <= 1);

    /* children, and the counter from which they depend */
    int nrefined = 0;
    tree_foreach_neighbor (t, id, i)
      nrefined += h->flags [i] &&
        tree_is_refined (h->flags [not_a_copy (t, i)]);
    CHECK (t->nrefined [id] == nrefined);
    CHECK ((h->child [id] >= 0) == (nrefined > 0));
    CHECK ((h->child [id] >= 0) == !!(flags & TREE_NODE_HAS_CHILDREN));
    if (h->child [id] >= 0)
      for (int c = 0; c < TREE_NCHILDREN; c++)
        CHECK (h->child [id] + c == tree_get (t, index_child (p, c)));
    else if (p.level < TREE_MAX_DEPTH) {
      Index q = index_child (p, TREE_NCHILDREN - 1);
      CHECK (tree_get (t, q) == -1);
    }

    /* all the cells up to 2 away */
    for (int i = 0; i < noffset; i++) {
      int o [3] = {0}, outside = 0;
      Index q = p;
      for (int d = dimension - 1, r = i; d >= 0; d--, r /= 5)
        o [d] = r % 5 - 2;
      int * x [3] = { &q.i };
#if dimension > 1
      x [1] = &q.j;
#endif
#if dimension > 2
      x [2] = &q.k;
#endif
      for (int d = 0; d < dimension; d++) {
        *x [d] += o [d];
        if (p.level > 0 && (t->periodic & (1 << d)))
          *x [d] = GHOSTS + ((*x [d] - GHOSTS) & ((1 << p.level) - 1));
        outside |= *x [d] < 0 || *x [d] >= nvdb_width (p.level);
      }
      int m = tree_offset (h, id, o, (1 << dimension) - 1);
      CHECK ((m >= 0 && !h->flags [m] ? -1 : m) ==   /* or a cell not in use */
             (outside ? -1 : tree_get (t, q)));
      /* a refined cell needs all those around it */
      int near = 1, axis = -1, naxes = 0;
      for (int d = 0; d < dimension; d++) {
        near &= abs (o [d]) <= 1;
        if (o [d])
          axis = d, naxes++;
      }
      if (near && tree_is_refined (flags))
        CHECK (m >= 0 && !(h->flags [m] & TREE_NODE_IS_HALO));
      if (near && naxes == 1)
        CHECK (tree_beside (h, id, axis, o [axis] > 0) == m);
    }
  }
  int id = n;
  CHECK (n == nused);
  return errors;
}
