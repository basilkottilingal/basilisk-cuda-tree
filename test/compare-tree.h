/**
# Compares our tree with Basilisk's

For the tests written in Basilisk C. TreeLinks filled by tree-fields.h is the
reference: it is itself checked in test-tree-links.c. */

#include "tree-fields.h"
#include "test-tree.h"

static long checks = 0, failures = 0;
#define CHECK(cond) do { checks++; if (!(cond) && failures++ < 10)	\
      printf ("line %d: failed: %s\n", __LINE__, #cond); } while (0)

/* ours -> reference, with -1 for no cell */
static const int * map;
#define MAP(id) ((id) < 0 ? -1 : map[id])

static void check_edges (const HyperEdges * a, const HyperEdges * b,
			 const TreeLinks * h, int kind, int * where)
{
  CHECK (a->n == b->n && a->width == b->width && a->run == b->run);
  CHECK (!memcmp (a->start, b->start, sizeof (a->start)));
  for (int e = 0; e < b->n; e++)
    where[b->target[e]] = e;
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    for (int e = a->start[l]; e < a->start[l + 1]; e++) {
      CHECK (h->level[a->target[e]] == l);
      int r = where[MAP (a->target[e])];
      CHECK (r >= 0);
      if (r < 0)
	continue;
      where[MAP (a->target[e])] = -1; // only once
      for (int w = 0; w < a->width; w++)
	CHECK (MAP (a->source[w][e]) == b->source[w][r]);
      if (kind == TREE_BOUNDARY)
	CHECK (a->side[e] == b->side[r]);
    }
  for (int e = 0; e < b->n; e++)
    where[b->target[e]] = -1;
}

/* a list by level: the same cells for each level */
static void check_list (const int * a, const int * starta, int na,
			const int * b, const int * startb, int nb, int * where)
{
  CHECK (na == nb);
  if (na != nb)
    return;
  if (starta)
    CHECK (!memcmp (starta, startb, (TREE_MAX_DEPTH + 2)*sizeof (int)));
  for (int i = 0; i < nb; i++)
    where[b[i]] = i;
  for (int l = 0, i = 0; i < na; i++) {
    int r = where[MAP (a[i])];
    CHECK (r >= 0);
    if (starta) {
      while (i >= starta[l + 1])
	l++;
      CHECK (r >= startb[l] && r < startb[l + 1]);
    }
    where[MAP (a[i])] = -1;
  }
  for (int i = 0; i < nb; i++)
    where[b[i]] = -1;
}

static int * make_map (const void * our, const TreeIds * t)
{
  const TreeLinks * a = our_links (our);
  int * m = (int *) malloc (a->n*sizeof (int));
  for (int id = 0; id < a->n; id++) {
    int x[dimension];
    for (int d = 0; d < dimension; d++)
      x[d] = a->x[d][id];
    m[id] = a->flags[id] ? nvdb_get (&t->lookup, a->level[id], TREE_X (x)) : -1;
  }
  return m;
}

static void compare (void * our, const TreeIds * t, const TreeLinks * b)
{
  const TreeLinks * a = our_links (our);
  int * m = make_map (our, t), n = 0;
  int * where = (int *) malloc (t->n*sizeof (int));
  map = m;
  long before = failures;
  for (int id = 0; id < t->n; id++)
    where[id] = -1;
  for (int id = 0; id < a->n; id++)
    if (a->flags[id]) {
      int r = map[id];
      CHECK (r >= 0 && where[r] == -1);
      if (r < 0)
	continue;
      where[r] = id, n++;
      CHECK (a->flags[id] == b->flags[r] && a->level[id] == b->level[r]);
      CHECK (MAP (a->parent[id]) == b->parent[r]);
      CHECK (MAP (a->child[id]) == b->child[r]);
      for (int d = 0; d < dimension; d++)
	CHECK (a->x[d][id] == b->x[d][r]);
      for (int i = 0; i < 2*dimension; i++)
	CHECK (MAP (a->nbr[i][id]) == b->nbr[i][r]);
      if (a->level[id] > 0) {
	int f = (id - a->start[1]) >> dimension;
	int g = (r - b->start[1]) >> dimension;
	for (int dir = 0; dir < TREE_NGROUPS; dir++)
	  CHECK (MAP (a->group[dir][f]) == b->group[dir][g]);
      }
      Cell c = *((Cell *) tree_cell_data (t->index[r].level, t->index[r].x));
      CHECK (our_nrefined (our)[id] == c.neighbors);
    }
  CHECK (n == t->n);
  if (failures > before) { // the lists cannot be compared
    free (m);
    free (where);
    return;
  }
  for (int id = 0; id < t->n; id++)
    where[id] = -1;
  check_list (a->leaves, a->leafstart, a->nleaves,
	      b->leaves, b->leafstart, b->nleaves, where);
  check_list (a->active, a->activestart, a->nactive,
	      b->active, b->activestart, b->nactive, where);
  check_list (a->halo, a->halostart, a->nhalo,
	      b->halo, b->halostart, b->nhalo, where);
  for (int d = 0; d < dimension; d++)
    check_list (a->faces[d], NULL, a->nfaces[d],
		b->faces[d], NULL, b->nfaces[d], where);
  for (int k = 0; k < TREE_NEDGES; k++)
    check_edges (&a->edges[k], &b->edges[k], a, k, where);
  CHECK (our_check (our) == 0);
  CHECK (our_iterators (our) == 0);
  free (m);
  free (where);
}
