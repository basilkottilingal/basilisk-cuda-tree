/**
# Checks the links, the copies of fields and, with -DTEST_GPU, the Laplacian

See test.sh. usage: test-tree-links LEVEL PERIODIC (0: no, 1: x, 3: all) */

#include <float.h>
#include "utils.h"
#include "tree-fields.h"

static long checks = 0, failures = 0;
#define CHECK(cond) do { checks++; if (!(cond) && failures++ < 5)	\
      printf ("line %d: failed: %s\n", __LINE__, #cond); } while (0)

/* does this id stand for the cell at this address? */
static bool same (const TreeIds * t, int id, const char * data)
{
  return data ? id >= 0 && id < t->n &&
    tree_cell_data (t->index[id].level, t->index[id].x) == data : id == -1;
}

static void check_links (const TreeIds * t, const TreeLinks * h)
{
  for (int id = 0; id < h->n; id++) {
    int l = t->index[id].level, x[dimension], first[dimension], up[dimension];
    for (int d = 0; d < dimension; d++) {
      x[d] = t->index[id].x[d];
      first[d] = 2*x[d] - GHOSTS, up[d] = (x[d] + GHOSTS)/2;
    }
    CHECK (h->level[id] == l);
    CHECK (same (t, h->parent[id], tree_cell_data (l - 1, up)));
    CHECK (same (t, h->child[id], tree_cell_data (l + 1, first)));
    for (int d = 0; d < dimension; d++)
      for (int side = 0; side <= 1; side++) {
	int n = h->nbr[NBR (d, side)][id];
	x[d] += 2*side - 1;
	CHECK (same (t, n, tree_cell_data (l, x)));
	x[d] -= 2*side - 1;
	if (n >= 0) // and back
	  CHECK (h->nbr[NBR (d, !side)][n] == id);
	else
	  CHECK (!(h->flags[id] & TREE_NODE_LEAF));
      }
    if (h->child[id] >= 0)
      for (int c = 0; c < (1 << dimension); c++)
	CHECK (h->parent[h->child[id] + c] == id);
  }
  CHECK (h->nleaves == grid->n);
}

/* the flags against Basilisk's own lists: marks each list in a field */
static void check_flags (TreeIds * t, const TreeLinks * h, scalar mark)
{
  reset ({mark}, 0.);
  foreach (serial)
    mark[] = 1.;
  for (int l = 0; l < depth(); l++)
    foreach_halo (prolongation, l)
      foreach_child()
        if (!is_boundary (cell))
	  mark[] = 2.;
  const Real * f = tree_field_get (t, mark);
  for (int id = 0; id < h->n; id++) {
    CHECK (((h->flags[id] & TREE_NODE_LEAF) != 0) == (f[id] == 1.));
    CHECK (((h->flags[id] & TREE_NODE_IS_HALO) != 0) == (f[id] == 2.));
  }
}

/* Reads the cells directly: a foreach() would first refill the halo and
   ghost cells of `copy`, and hide what tree_field_set() wrote there. */
static void check_copy (TreeIds * t, scalar p, scalar copy)
{
  const Real * f = tree_field_get (t, p);
  Real * g = nvdb_new_scalar (&t->lookup, copy.i);
  memcpy (g, f, t->n*sizeof (Real));
  reset ({copy}, -1.);
  tree_field_set (t, copy);
  long nonzero = 0;
  for (int id = 0; id < t->n; id++) {
    char * c = tree_cell_data (t->index[id].level, t->index[id].x);
    real * data = (real *) (c + sizeof (Cell));
    CHECK (data[copy.i] == (Real) data[p.i]);
    nonzero += f[id] != 0.;
  }
  CHECK (nonzero > t->n/10);
}

#if TEST_GPU
static void check_laplacian (TreeIds * t, const TreeLinks * h, TreeLinks * d,
			     scalar p, scalar lap)
{
  timer tm = timer_start();
  gpu_links_upload (d, h);
  gpu_wait();
  double upload = timer_elapsed (tm);

  Real * dp = gpu_field_new (d->max), * dlap = gpu_field_new (d->max);
  gpu_field_upload (dp, tree_field_get (t, p), t->n);
  const int repeat = 200;
  gpu_laplacian (d, dp, dlap, L0);
  gpu_wait();
  tm = timer_start();
  for (int i = 0; i < repeat; i++)
    gpu_laplacian (d, dp, dlap, L0);
  gpu_wait();
  double gpu = timer_elapsed (tm)/repeat;

  Real * f = nvdb_new_scalar (&t->lookup, lap.i);
  gpu_field_download (f, dlap, t->n);
  for (int id = 0; id < t->n; id++) // only leaves must be written
    CHECK ((h->flags[id] & TREE_NODE_LEAF) || f[id] == 0.);
  tree_field_set (t, lap);

  scalar ref[];
  tm = timer_start();
  foreach (serial) {
    double sum = 0.;
    foreach_dimension()
      sum += p[1] + p[-1];
    ref[] = (sum - 2.*dimension*p[])/sq(Delta);
  }
  double cpu = timer_elapsed (tm);

  double eps = sizeof (Real) == 4 ? FLT_EPSILON : DBL_EPSILON, emax = 0., big = 0.;
  foreach (serial) {
    // rounding: a few eps times the largest term
    double scale = 4.*dimension*1.5/sq(Delta), e = fabs (lap[] - ref[])/scale;
    CHECK (e <= 4.*eps);
    emax = max(emax, e), big = max(big, fabs (ref[]));
  }
  CHECK (big > 1.);
  printf ("  %d leaves, %d cells: laplacian GPU %.3f ms, CPU (1 core) %.2f ms, "
	  "upload of links %.1f ms, error/eps %.2f\n",
	  h->nleaves, h->n, 1e3*gpu, 1e3*cpu, 1e3*upload, emax/eps);
  gpu_field_free (dp);
  gpu_field_free (dlap);
}
#endif

static double ring (double x, double y, double z)
{
  double r = sqrt (x*x + y*y) - 1.;
  return exp (-(r*r + z*z)/sq(0.3));
}

int main (int argc, char * argv[])
{
  int maxlevel = argc > 1 ? atoi (argv[1]) : 5;
  int periodic = argc > 2 ? atoi (argv[2]) : 0;
  double tolerance = argc > 3 ? atof (argv[3]) : 1e-2;
  L0 = 8.;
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
  TreeLinks h = {0};
#if TEST_GPU
  TreeLinks d = {0};
#endif

  init_grid (1);
  tree_ids_update (&t);
  tree_links_update (&h, &t);
  check_links (&t, &h);

  init_grid (16);
  scalar p[], tmp[];
  for (int n = 0; n < 3; n++) { // the ring moves across the box side
    double shift = 1.9*n;
    for (int l = 0; l < maxlevel; l++) {
      foreach()
	p[] = ring (x - shift, y, z);
      adapt_wavelet ({p}, (double[]){tolerance}, maxlevel, 2);
    }
    boundary ({p});
    tree_ids_update (&t);
    timer tm = timer_start();
    tree_links_update (&h, &t);
    printf ("  links of %d cells: %.1f ms\n", h.n, 1e3*timer_elapsed (tm));
    check_links (&t, &h);
    check_flags (&t, &h, tmp);
    check_copy (&t, p, tmp);
#if TEST_GPU
    check_laplacian (&t, &h, &d, p, tmp);
#endif
  }
#if TEST_GPU
  gpu_links_free (&d);
#endif
  tree_links_free (&h);
  tree_ids_free (&t);
  printf ("%ld checks, %ld failures\n", checks, failures);
  return failures > 0;
}
