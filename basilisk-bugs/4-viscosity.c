/* relax_viscosity(): ua is not set on the leaves coarser than l */
#include "utils.h"
#include "viscosity.h"
vector u[];
int main()
{
  init_grid (16);
  refine (level < 6 && x < 0.3 && y < 0.3);
  foreach() {
    u.x[] = sin (2.*pi*x)*cos (2.*pi*y);
    u.y[] = x*y;
  }
  mgstats s = viscosity (u, unityf, unity, 0.1);
  double sum = 0.;
  foreach (reduction(+:sum))
    sum += (sq(u.x[]) + sq(u.y[]))*dv();
  fprintf (stderr, "cycles %d residual %g sum %.12g\n", s.i, s.resa, sum);
}
