/* poisson() of Basilisk against poisson_mixed(), on an adapted mesh. Prints the
   statistics, and all the leaves.
   CASE 0: alpha = 1, 1: alpha variable, with a ratio of RATIO, 2: the same and
   lambda variable, 3: lambda constant, 4: as 0, but the condition on the left is
   another field, which changes just before.
   WALLS: conditions of all kinds, which change along the sides */
#include "poisson-mixed.h"
#include "utils.h"

#ifndef MAXLEVEL
# define MAXLEVEL (dimension == 2 ? 7 : 5)
#endif
#ifndef RATIO
# define RATIO 100.
#endif

scalar a[], b[], lam[], r[], c[];
face vector al[];

#if CASE == 4
a[left]   = dirichlet (c[]);
#elif WALLS
a[right]  = dirichlet (1. + y);
a[left]   = neumann (0.3*y);
a[top]    = y > 0. && x > 0.1 ? dirichlet (x) : neumann (1.);
a[bottom] = dirichlet (-2.);
#endif

#define R2 (sq(x - 0.113) + sq(y + 0.071) + (dimension > 2)*sq(z - 0.037))

int main()
{
#if !WALLS && CASE < 4
  foreach_dimension()
    periodic (right);
#endif
  origin (-0.5, -0.5, -0.5);
  init_grid (8);
  refine (level < MAXLEVEL && fabs (sqrt (R2) - 0.2) < 2.*Delta);
  double sum = 0., volume = 0.;
  foreach (reduction(+:sum) reduction(+:volume)) {
    b[] = 100.*exp (- 40.*R2)*(1. + x);
    lam[] = - 5. - 3.*x;
    a[] = 0.1*x*y;                            /* not from zero */
    sum += b[]*dv(), volume += dv();
  }
#if !WALLS && CASE < 2
  foreach()                   /* there is a solution only if the average is 0 */
    b[] -= sum/volume;
#endif
  foreach_face()        /* periodic: the first and the last face are the same */
    al.x[] = (1. + 0.1*sin (2.*pi*x))/(R2 < sq(0.2) ? 1. : RATIO);
  TOLERANCE = 1e-6;
#if TREE_CARD && !CPU
  if (!poisson_mixed_can (a, false)) {
    fprintf (stderr, "error: this is poisson(), not poisson_mixed()\n");
    return 1;
  }
#endif
  mgstats s;
#if CASE == 0
  s = poisson_mixed (a, b, tolerance = 1e-8);
#elif CASE == 1
  s = poisson_mixed (a, b, al, res = {r}, nrelax = 3);
#elif CASE == 2
  s = poisson_mixed (a, b, al, lam, minlevel = 2);
#elif CASE == 4
  foreach()
    c[] = 1.;
  boundary ({a, c});
  foreach()
    c[] = 5. + y;
  s = poisson_mixed (a, b, tolerance = 1e-6);
  s.i = s.nrelax = s.resb = 0;                    /* Basilisk starts from the old one */
#else
  const scalar l[] = -10.;
  s = poisson_mixed (a, b, lambda = l);
#endif
  double mean = 0.;
#if !WALLS && CASE < 2
  foreach (reduction(+:mean))
    mean += a[]*dv()/volume;
#endif
  printf ("0 0 0 0 0 0 0 0 %d %d %d %.6g %.6g\n", s.i, s.nrelax, s.minlevel,
	  s.resb, s.sum);
  fprintf (stderr, "%d iterations, %g -> %g, nrelax %d\n",
	   s.i, s.resb, s.resa, s.nrelax);
  foreach_cell()
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      printf (" %.15g\n", a[] - mean);
    }
}
