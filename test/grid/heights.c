/* The heights, normals and curvature of an ellipse, without a solver: a small test
   of what they need from the grid, that is two layers of ghost cells, with their
   corners, and functions called through the attributes of a field */

#ifndef WALLS
# define WALLS 0
#endif
/* column_propagation(), in heights.h, reads the values which it is changing: its
   result depends on the order of the cells, and there is none on the card. With
   ORDER_FREE it is replaced by the function below, for exact comparisons. The
   macros rename the function in heights.h: "column_propagation (vector h)" is its
   definition, and "column_propagation (h)" the call */
#if ORDER_FREE
# define column_propagation(x) PROPAGATION_##x)
# define PROPAGATION_vector column_propagation_basilisk (vector
# define PROPAGATION_h propagation_order_free (h
#endif

#include "utils.h"
#include "fractions.h"
#if ORDER_FREE
static void propagation_order_free (vector h);
#endif
#include "curvature.h"

#if ORDER_FREE
static void propagation_order_free (vector h)
{
  vector old[];
  foreach_dimension() {
    old.x.restriction = h.x.restriction;
    old.x.prolongation = h.x.prolongation;
    for (int b = 0; b < nboundary; b++)
      old.x.boundary[b] = h.x.boundary[b];
  }
  boundary ((scalar *){h});
  for (int l = 0; l <= depth(); l++)        /* the neighbours can be refined */
    foreach_level (l)
      foreach_dimension()
	old.x[] = h.x[];
  foreach()
    for (int i = -2; i <= 2; i++)
      foreach_dimension()
	if (fabs(height(old.x[i])) <= 3.5 &&
	    fabs(height(old.x[i]) + i) < fabs(height(h.x[])))
	  h.x[] = old.x[i] + i;
}
#endif

scalar f[], k[], c2[], g[];
vector h[], s[], n[];
#if WALLS
f[left] = 1.;
h.t[bottom] = 0.3;
#endif
int main()
{
#if !WALLS
  foreach_dimension()
    periodic (right);
#endif
  origin (-0.5, -0.5, -0.5);
  init_grid (16);
  f.refine = f.prolongation = fraction_refine;
  double y0 = -0.3*WALLS;
  for (int l = 0; l < 4; l++) {
    fraction (f, 1. - sq((x - 0.013)/0.31) - sq((y - y0 + 0.021)/0.23) - (dimension > 2)*sq((z - 0.037)/0.27));
    adapt_wavelet ({f}, (double[]){1e-3}, dimension == 2 ? 6 : 5, 3);
  }
  fraction (f, 1. - sq((x - 0.013)/0.31) - sq((y - y0 + 0.021)/0.23) - (dimension > 2)*sq((z - 0.037)/0.27));
  foreach()
    foreach_dimension()
      s.x[] = f[2] + 10.*f[-2];
  heights (f, h);
  foreach() {
    coord m = mycs (point, f);
    foreach_dimension()
      n.x[] = m.x;
    double a = 0.;
    foreach_neighbor()
      a = 0.7*a + f[];
    c2[] = a;
    a = 0.;
    foreach_neighbor(1)
      a = 0.7*a + f[];
    g[] = a;
  }
  curvature (f, k);
  foreach_cell()
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      for (scalar v in {f, s, h, n, c2, g, k})
	printf (" %.15g", v[] == nodata ? -1000. : v[]);
      printf ("\n");
    }
}
