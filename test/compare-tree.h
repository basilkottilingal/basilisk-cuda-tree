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

/* the ghost cells, with what is known for each */
static void check_ghosts (const TreeLinks * a, const TreeLinks * b, int * where)
{
  for (int i = 0; i < b->nghost; i++)
    where[b->ghost_target[i]] = i;
  for (int i = 0; i < a->nghost; i++) {
    int r = where[MAP (a->ghost_target[i])];
    CHECK (r >= 0);
    if (r < 0)
      continue;
    CHECK (MAP (a->ghost_source[i]) == b->ghost_source[r]);
    CHECK (a->ghost_side[i] == b->ghost_side[r]);
  }
  for (int i = 0; i < b->nghost; i++)
    where[b->ghost_target[i]] = -1;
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
      x[d] = tree_x (a, id, d);
    m[id] = a->flags[id] ? nvdb_get (&t->lookup, tree_level (a, id), TREE_X (x)) : -1;
  }
  return m;
}

static void compare (void * our, const TreeIds * t, const TreeLinks * b)
{
  const TreeLinks * a = our_links (our);
  int * m = make_map (our, t), n = 0, nused = 0;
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
      CHECK (a->flags[id] == b->flags[r] && tree_level (a, id) == tree_level (b, r));
      CHECK (MAP (tree_parent (a, id)) == tree_parent (b, r));
      CHECK (MAP (a->child[id]) == b->child[r]);
      for (int d = 0; d < dimension; d++)
	CHECK (tree_x (a, id, d) == tree_x (b, r, d));
      for (int dir = 0; dir < TREE_NGROUPS; dir++)
	CHECK (MAP (a->group[dir][id >> dimension]) ==
	       b->group[dir][r >> dimension]);
      Cell c = *((Cell *) tree_cell_data (t->index[r].level, t->index[r].x));
      CHECK (our_nrefined (our)[id] == c.neighbors);
    }
  for (int id = 0; id < t->n; id++)
    nused += b->flags[id] != 0;
  CHECK (n == nused);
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
  check_list (a->refined, a->refinedstart, a->nrefined,
	      b->refined, b->refinedstart, b->nrefined, where);
  check_list (a->ghost_target, a->ghoststart, a->nghost,
	      b->ghost_target, b->ghoststart, b->nghost, where);
  check_ghosts (a, b, where);
  for (int d = 0; d < dimension; d++) {
    check_list (a->faces[d], NULL, a->nfaces[d],
		b->faces[d], NULL, b->nfaces[d], where);
    check_list (a->coarse[d], NULL, a->ncoarse[d],
		b->coarse[d], NULL, b->ncoarse[d], where);
  }
  CHECK (our_check (our) == 0);
  CHECK (our_iterators (our) == 0);
  free (m);
  free (where);
}
