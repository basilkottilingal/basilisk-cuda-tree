/* discharge.h: the level of the water for a given flux through a side. It calls
   foreach_boundary() in functions, with reductions */
#include "saint-venant.h"
#include "discharge.h"

int main()
{
  size (2.);
  origin (-1., -1.);
  init_grid (16);
  refine (level < 6 && sq(x + 1.) + sq(y) < sq(0.9 - 0.1*level));
  scalar which[];
  foreach() {
    zb[] = sq(y) + 0.1*x;
    h[] = max (0., 0.6 - zb[]);
    eta[] = zb[] + h[];
    u.x[] = 0.3*(1. - sq(y)), u.y[] = 0.1*x;
    which[] = y > 0.;
  }
  for (int s = 0; s < 2; s++)                          /* right, left */
    for (double Q = 0.05; Q < 0.5; Q *= 3.)
      printf ("discharge %d %g 0 0 0 0 %.17g %.17g\n", s, Q,
	      eta_b (Q, s), eta_b (Q, s, which, 1));
}
