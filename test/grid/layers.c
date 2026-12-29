/* Are all the layers of ghost cells filled which the program asks for (BGHOSTS)?
   See layers() in test.sh, which also adds heights.h: it asks for two, after the
   grid. This cannot be done with #if here, as qcc does not look at it */
#include "utils.h"

scalar a[];
a[left] = dirichlet (3.);

int main()
{
  init_grid (8);
  foreach()
    a[] = 1.;
  boundary ({a});
  /* the ghost value is 2*3 - 1 = 5 in both layers */
  int layers = 0;
  foreach_boundary_level (depth(), nowarning, serial)
    if (point.j == GHOSTS && point.i < GHOSTS && a[] == 5.)
      layers++;
  printf ("%d %d\n", BGHOSTS, layers);
  return layers != BGHOSTS;
}
