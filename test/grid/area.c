/* line_area() when a component of the normal is very small: with floats it can be only a
   rounding error, but it is not 0. First alone, then in fraction() of planes nearly along
   an axis, on a mesh with several levels, then in the transport of f in 2D */

#include "utils.h"
#include "fractions.h"
face vector uf[];
double dt = 0.;
#include "vof.h"

scalar f[], g[], v[], a[], b[], * interfaces = NULL;

int main()
{
  origin (-0.5, -0.5, -0.5);
  init_grid (8);
  refine (level < 4 && sq(x - 0.1) + sq(y) + (dimension > 2)*sq(z) < sq(0.3));

  /* components from 1e-2 to 1e-12 */
  foreach() {
    a[] = b[] = 0.;
    for (int i = 2; i <= 12; i++) {
      double n = pow (10., - i);
      a[] += line_area (n, 1. - n, 0.8*x);
      b[] += line_area (n - 1., - n, 0.7*y);
    }
  }
  fraction (f, 0.1 + 0.3*x - y);
  fraction (g, 0.0937 + 0.317*x - y);
  fraction (v, 0.0937 + 1e-7*x - y);

#if dimension == 2
  foreach_face()
    uf.x[] = 0.6;
  dt = 0.4*L0/16./0.6;
  CFL = 0.5;
  for (int i = 0; i < 6; i++)
    vof_advection ({f, g, v}, i);
#endif

  foreach_cell()
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      for (scalar s in {a, b, f, g, v})
	printf (" %.15g", s[]);
      printf ("\n");
    }
}
