/* The same bug in a solver of Basilisk: in 3D, two-phase-levelset.h calls fractions()
   without its face vector at each time step. Prints the number of fields in memory */

#include "navier-stokes/centered.h"
#include "two-phase-levelset.h"

int main()
{
  origin (-0.5, -0.5, -0.5);
  init_grid (16);
  DT = 0.001;
  run();
}

event init (t = 0)
{
  foreach()
    d[] = 0.3 - sqrt (sq(x) + sq(y) + sq(z));
}

event count (i++; i <= 5)
  fprintf (stderr, "step %d: %d fields\n", i, (int) (datasize/sizeof(real)));
