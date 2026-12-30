/* Casts of pointers in a kernel, as in geometry.h and embed.h, which read or write the
   members of a structure as an array. Then plane_area_center() with a normal along each
   of the axes, and interface_area() */

#include "utils.h"
#include "fractions.h"

static double sum (double * p, int n)
{
  double s = 0.;
  for (int i = 0; i < n; i++)
    s += (i + 1)*p[i];
  return s;
}

static void set (coord * c, double a)
{
  ((double *) c)[1] = a;
  *((double *) c) += 2.*a;
}

scalar a[], b[], c[], d[], f[];

int main()
{
  origin (-0.5, -0.5, -0.5);
  init_grid (8);
  refine (level < 4 && sq(x - 0.1) + sq(y) + (dimension > 2)*sq(z) < sq(0.3));
  foreach() {
    coord n = {x, 2.*y, 3.*z + 1.};
    double w[3] = {0.5, 0.25, 0.125};
    ((double *)&n)[0] += 1.;
    a[] = ((double *)&n)[0] + 10.*((double *)&n)[1];
    set (&n, y);
    double * p = (double *) &n;
    b[] = sum ((double *) &n, 2) + p[1] + *((double *) w) + ((double *) w)[2];
    /* not casts of pointers */
    double real_a = x + 2., int_b = 3.;
    int i = (int) (4.*w[0]);
    c[] = real_a*(y + 1.) + int_b *(z + 1.) + (double) i*(x + 1.) +
      (int) sizeof (double *)*(w[1]) + (double) (i)*(w[2]);
  }
  foreach() {
    d[] = 0.;
#if dimension == 3
    foreach_dimension() {
      coord m = {0., 0., 0.}, q;
      m.x = x > 0. ? 0.6 : - 0.6, m.y = 0.4;
      double area = plane_area_center (m, 0.1*x, &q);
      d[] += area + q.x + 2.*q.y + 3.*q.z;
      m.x = 0., m.y = 1.;
      area = plane_area_center (m, 0.3*y, &q);
      d[] += area + q.x + 2.*q.y + 3.*q.z;
    }
#endif
  }
  /* not along an axis: in single precision, line_area() is wrong if a component of the
     normal is only a rounding error */
  fraction (f, 0.0937 + 0.317*x - y + 0.21*(dimension > 2)*z);
  double area = interface_area (f);
  fraction (f, sq(0.31) - sq(x) - sq(y) - (dimension > 2)*sq(z));
  double area1 = interface_area (f);
  foreach_cell()
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      for (scalar s in {a, b, c, d})
	printf (" %.15g", s[]);
      printf (" %.15g %.15g\n", area, area1);
    }
}
