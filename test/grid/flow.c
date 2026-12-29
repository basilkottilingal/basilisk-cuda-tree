/* A vortex in a box, or a periodic one, with the whole Navier-Stokes solver and
   an adapted mesh. Prints all the leaves: the same file must come out of all the
   grids */
#include "poisson-mixed.h"             /* only used with -DPOISSON_MIXED=1 */
#include "navier-stokes/centered.h"
#include "tracer.h"
#include "diffusion.h"

#ifndef MAXLEVEL
# define MAXLEVEL (dimension == 2 ? 6 : 5)
#endif

scalar T[], * tracers = {T};

#if WALLS
u.n[left]  = dirichlet (0.);
u.t[left]  = dirichlet (0.);
u.t[top]   = dirichlet (1.);
u.n[right] = neumann (0.);
p[right]   = dirichlet (0.);
pf[right]  = dirichlet (0.);
T[bottom]  = dirichlet (1.);
#endif

int main()
{
#if !WALLS
  foreach_dimension()
    periodic (right);
#endif
  size (1.);
  origin (-0.5, -0.5, -0.5);
  const face vector muc[] = {1e-2, 1e-2, 1e-2};
  mu = muc;
#if TOLERANCE_FLOAT
  TOLERANCE = 1e-3;          /* single precision cannot do much better */
#else
  TOLERANCE = 1e-6;
#endif
  N = 16;
  run();
}

static void fields()
{
  /* not in the middle: where a velocity is zero by symmetry, its sign is only
     rounding, and the upwind scheme takes its side from it */
  foreach() {
    double X = x - 0.013, Y = y + 0.021, Z = z - 0.037;
    double e = exp (- 40.*(sq(X) + sq(Y) + sq(Z)));
    u.x[] = - 8.*Y*e;
    u.y[] = 8.*X*e;
    T[] = e;
  }
}

event init (i = 0)
{
  for (int l = 0; l < 3; l++) {
    fields();
    adapt_wavelet ((scalar *){u}, (double[]){0.02,0.02,0.02}, MAXLEVEL, 3);
  }
  fields();
}

event tracer_diffusion (i++)
  diffusion (T, dt, mu);

event adapt (i++)
  adapt_wavelet ({T, u}, (double[]){0.02,0.02,0.02,0.02}, MAXLEVEL, 3);

event finish (i = 12)
{
  stats s = statsf (T);
  printf ("# step %d leaves %ld depth %d\n", i, grid->tn, depth());
  printf ("# values %.10g %.10g %.10g %.10g\n", t, s.sum, s.max, normf (u.x).rms);
  foreach_cell()                    /* always in the same order, unlike foreach() */
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      printf (" %.15g %.15g", T[], p[]);
      foreach_dimension()
	printf (" %.15g", u.x[]);
      printf ("\n");
    }
}
