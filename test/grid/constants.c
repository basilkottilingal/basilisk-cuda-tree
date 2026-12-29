/* Constants which are not floats, as in geometry.h: in single precision, such a kernel
   calculates in double, with fields and arguments which are still floats. Here with
   all that such a kernel can use: functions, coordinates, arrays, constant fields,
   reductions, nodata, and a loop on faces */

#include "utils.h"

static double divide (double a, double b)
{
  return a/max (b, 1e-50);
}

static coord scaled (coord a, coord b, double c)
{
  coord r;
  foreach_dimension()
    r.x = divide (a.x, 1e-45)*1e-45*b.x + c;   /* 1e45 is too large for a float */
  return r;
}

double shift = 0.37;
coord global = {0.3, 0.7, -0.4};
scalar a[], b[], c[], d[], m[];
face vector g[];

static void times (scalar a, (const) scalar k)
{
  foreach()
    a[] = divide (a[]*k[]*1e-48, 1e-48);
}

int main()
{
  foreach_dimension()
    periodic (right);
  origin (-0.5, -0.5, -0.5);
  init_grid (8);
  refine (level < 4 && sq(x - 0.1) + sq(y) + (dimension > 2)*sq(z) < sq(0.3));
  coord local = {1.5, -0.25, 0.8};
  double weights[3] = {0.5, 0.125, 0.25};
  foreach()
    a[] = sin (2.*pi*x)*cos (2.*pi*y) + 0.1*level;
  foreach() {
    /* a product which is 0 as a float: 1e-24*1e-24 */
    double tiny = 1e-24*(1.5 + a[]);
    b[] = divide (tiny*1e-24, 1e-48);
    c[] = a[] > 0. ? a[] : nodata;
  }
  double sum = 0., largest = - HUGE;
  int missing = 0;
  foreach (reduction(+:sum) reduction(max:largest) reduction(+:missing)) {
    coord p = {x, y, z}, q = scaled (p, local, shift), s = scaled (local, global, x);
    double t = q.x + 2.*q.y + s.x*s.y + weights[1];
    foreach_neighbor(1)
      if (c[] < 1000.)             /* larger: an average with nodata, on a coarser cell */
	t += weights[2]*c[];
    d[] = t;
    if (c[] == nodata)
      missing++, m[] = nodata;
    else
      m[] = min (c[], 0.5) + max (1e-40, 1e-3);
    sum += dv()*d[];
    if (d[] > largest)
      largest = d[];
  }
  foreach_face()
    g.x[] = divide ((a[] - a[-1])*1e-42, Delta*1e-42);
  foreach()
    b[] = b[]*1e45/2e45;                       /* only constants which are too large */
  const scalar two[] = 2.;
  times (b, two);
  int count = 0;
  foreach (serial, reduction(+:count))
    count += (c[] == nodata) != (m[] == nodata);
  foreach_cell()
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      for (scalar v in {a, b, d, m, g})
	printf (" %.15g", v[] == nodata ? -1000. : v[]);
      printf (" %.15g %.15g %d %d\n", sum, largest, missing, count);
    }
}
