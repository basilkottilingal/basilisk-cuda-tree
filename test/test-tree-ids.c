/**
# Checks the cell ids against Basilisk's own tree

See test.sh. usage: test-tree-ids LEVEL PERIODIC (0: no, 1: x, 3: all) */

#include "utils.h"
#include "tree-ids.h"

static long checks = 0, failures = 0;
#define CHECK(cond) do { checks++; if (!(cond) && failures++ < 5)	\
      printf ("line %d: failed: %s\n", __LINE__, #cond); } while (0)

static void check (TreeIds * t, const char * name)
{
  /* Every possible index of every level: same cell as Basilisk, or none */
  long roots = 0, children = 0;
  for (int l = 0; l <= depth(); l++) {
    int w = nvdb_width (l), x[dimension];
    long size = 1;
    for (int d = 0; d < dimension; d++)
      size *= w;
    for (long p = 0; p < size; p++) {
      long q = p;
      for (int d = dimension - 1; d >= 0; d--, q /= w)
	x[d] = q % w;
      char * data = tree_cell_data (l, x);
      int id = nvdb_get (&t->lookup, l, TREE_X (x));
      CHECK ((id >= 0) == (data != NULL));
      if (id >= 0) {
	CHECK (id >= t->start[l] && id < t->start[l + 1]);
	CHECK (tree_cell_data (l, t->index[id].x) == data);
      }
    }
    if (l > 0)
      children += tree->L[l]->nc << dimension;
  }

  /* As many ids as allocated cells: with the above, one id per cell */
  long copies = 0, images = 1, inside = 1;
  for (int d = 0; d < dimension; d++) {
    inside *= tree_axis_is_periodic (d) ? 1 : nvdb_width (0);
    images *= nvdb_width (0);
  }
  for (int id = 0; id < t->n; id++) {
    CHECK (tree_id_is_used (t, id) || t->index[id].level == 0);
    if (tree_id_is_copy (t, id))
      copies++;
    else if (tree_id_is_used (t, id) && t->index[id].level == 0)
      roots++;
  }
  CHECK (roots == inside && copies == images - inside);
  CHECK (t->start[1] == TREE_NGROUPS << dimension);
  CHECK (t->n == t->start[1] + children);

  /* From each leaf, using Basilisk's own neighbour, parent and child */
  long leaves = 0, missing2 = 0;
  foreach (serial) {
    leaves++;
    foreach_neighbor (1)
      CHECK (allocated(0) &&
	     nvdb_get (&t->lookup, point.level, point.i
#if dimension > 1
		       , point.j
#endif
#if dimension > 2
		       , point.k
#endif
		       ) >= 0);
    foreach_neighbor (2)
      missing2 += !allocated(0);
  }
  /* Siblings are consecutive, in the order of foreach_child() */
  foreach_cell() {
    if (!is_leaf (cell) && allocated_child(0)) {
      int first = -1, c = 0;
      foreach_child() {
	int id = nvdb_get (&t->lookup, point.level, point.i
#if dimension > 1
			   , point.j
#endif
#if dimension > 2
			   , point.k
#endif
			   );
	if (c == 0) first = id;
	CHECK (id == first + c);
	c++;
      }
      CHECK (c == 1 << dimension);
    }
    if (is_leaf (cell))
      continue;
  }
  printf ("%-10s %dD depth %d: %ld leaves, %d cells, lookup %.2f MB, "
	  "leaves' 5^d neighbours missing: %ld\n", name, dimension, depth(),
	  leaves, t->n, nvdb_memory (&t->lookup)/1e6, missing2);
}

static double ring (double x, double y, double z)
{
  double r = sqrt (x*x + y*y) - 1.;
  return exp (-(r*r + z*z)/sq(0.3));
}

int main (int argc, char * argv[])
{
  int maxlevel = argc > 1 ? atoi (argv[1]) : 5;
  int periodic = argc > 2 ? atoi (argv[2]) : 0;
  L0 = 8. [0];
  origin (-L0/2., -L0/2., -L0/2.);
  if (periodic)
    periodic (right);
#if dimension > 1
  if (periodic > 1)
    periodic (top);
#endif
#if dimension > 2
  if (periodic > 1)
    periodic (front);
#endif
  TreeIds t = {0};

  init_grid (1);
  tree_ids_update (&t); check (&t, "root");
  init_grid (16);
  tree_ids_update (&t); check (&t, "uniform");

  /* The ring moves, across the box side: refines and coarsens */
  scalar f[];
  for (int n = 0; n < 3; n++) {
    double shift = 1.9*n;
    for (int l = 0; l < maxlevel; l++) {
      foreach()
	f[] = ring (x - shift, y, z);
      adapt_wavelet ({f}, (double[]){1e-2}, maxlevel, 2);
    }
    timer tm = timer_start();
    tree_ids_update (&t);
    double elapsed = timer_elapsed (tm);
    check (&t, n == 0 ? "ring" : "moved");
    printf ("           tree_ids_update: %.1f ms\n", 1e3*elapsed);
  }
  tree_ids_free (&t);
  printf ("%ld checks, %ld failures\n", checks, failures);
  return failures > 0;
}
