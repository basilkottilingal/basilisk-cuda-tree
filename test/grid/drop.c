/* A drop which oscillates and falls, with VOF, surface tension, two densities and
   viscosities, a tracer inside the drop, and an adapted mesh. Prints all the
   leaves: the same file must come out of all the grids */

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

#include "poisson-mixed.h"             /* only used with -DPOISSON_MIXED=1 */
#include "navier-stokes/centered.h"
#if ORDER_FREE
static void propagation_order_free (vector h);
#endif
#include "two-phase.h"
#if CURVATURE_CARD                    /* the curvature on the card */
# include "curvature-card.h"
#endif
#include "tension.h"
#if RENUMBER
# define RENUMBERING_STEPS 1
# include "renumbering-event.h"
#endif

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

#if REDUCED
# include "reduced.h"
#endif

#ifndef MAXLEVEL
# define MAXLEVEL (dimension == 2 ? 6 : 5)
#endif
#ifndef TOL
# define TOL 1e-6
#endif
#ifndef STEPS
# define STEPS 12
#endif

/* FIXED_MESH: to compare single and double precision. A cell can be refined in only
   one of them, or be at the interface in only one of them: then the mesh, or the
   curvature, cannot be compared */
#ifndef FIXED_MESH
# define FIXED_MESH 0
#endif
#ifndef WALLS
# define WALLS 0
#endif

/* RESTART: the first run stops half-way and writes a snapshot. When the file exists, the
   run continues from it. The name of the file is the argument of the program */
#if RESTART
static const char * snapshot;
#endif

scalar T[], kappa[], Y[];

#if WALLS
u.t[bottom] = dirichlet (0.);
u.n[top]    = neumann (0.);
p[top]      = dirichlet (0.);
pf[top]     = dirichlet (0.);
#endif

/* not in the middle, and three different axes: with equal slopes or equal
   heights, the last bit decides */
#define DROP (1. - sq((x - 0.013)/0.31) - sq((y + 0.021 + 0.1*WALLS)/0.23) - \
	      (dimension > 2)*sq((z - 0.037)/0.27))

int main (int argc, char * argv[])
{
#if RESTART
  snapshot = argv[1];
#endif
#if !WALLS
  foreach_dimension()
    periodic (right);
#endif
  size (1.);
  origin (-0.5, -0.5, -0.5);
  rho1 = 1., rho2 = 0.1;
  mu1 = 1e-2, mu2 = 2e-3;
  f.sigma = 1.;
  f.tracers = {T};
#if REDUCED
  G.y = -5.;
#endif
  TOLERANCE = TOL;
  N = 32;
  run();
}

event init (i = 0)
{
#if RESTART
  if (restore (snapshot))
    return 0;
#endif
  for (int l = 0; l < 3; l++) {
    fraction (f, DROP);
    adapt_wavelet ({f}, (double[]){1e-3}, MAXLEVEL, 3);
  }
  fraction (f, DROP);
  foreach() {
    T[] = f[]*(1. + x);
    u.x[] = f[]*(0.3 + y);
    u.y[] = - 0.2*f[];
  }
}

#if !REDUCED
event acceleration (i++)
{
  face vector av = a;
  foreach_face(y)
    av.y[] -= 5.;
}
#endif

#if !FIXED_MESH
event adapt (i++)
  adapt_wavelet ({f, u}, (double[]){1e-3,0.02,0.02,0.02}, MAXLEVEL, 3);
#endif

#if RESTART
event stop (i = STEPS/2)
{
  if (access (snapshot, F_OK)) {
    dump (snapshot);
    return 1;
  }
}
#endif

event finish (i = STEPS)
{
  curvature (f, kappa);
  position (f, Y, {0.,1.,0.});
  double area = interface_area (f);
  stats s = statsf (f), sT = statsf (T);
  printf ("# step %d leaves %ld depth %d\n", i, grid->tn, depth());
  printf ("0 0 0 0 0 0 0 0 %.15g %.15g %.15g %.15g\n", t, s.sum, sT.sum, area);
  fprintf (stderr, "volume %.12g area %.6g curvature %g umax %g\n", s.sum, area,
	   statsf (kappa).max, normf (u.y).max);
#if POISSON_MIXED && !WALLS       /* periodic: p is known up to a constant */
  double mean = statsf (p).sum/statsf (p).volume;
  foreach()
    p[] -= mean;
#endif
  foreach_cell()                    /* always in the same order, unlike foreach() */
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      printf (" %.15g %.15g %.15g %.15g %.15g", f[], T[], p[],
	      kappa[] == nodata || FIXED_MESH ? -1000. : kappa[],
	      Y[] == nodata || FIXED_MESH ? -1000. : Y[]);
      foreach_dimension()
	printf (" %.15g", u.x[]);
      printf ("\n");
    }
}
