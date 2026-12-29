/* curvature() and position() of curvature-card.h against those of curvature.h, in the
   same program and with the same heights: small droplets, a thin film and a drop, so
   that all the methods are needed. Prints the largest differences */

#if AXIS                              /* -DAXIS=1: axisymmetric */
# include "axi.h"
#else
# include "utils.h"
#endif
#include "fractions.h"
#include "curvature-card.h"

#ifndef AXIS
# define AXIS 0
#endif
#ifndef SCALE
# define SCALE 1.
#endif

static double sphere (double x, double y, double z,
		      double a, double b, double c, double r)
{
  return sq(r) - sq(x - a) - sq(y - b) - (dimension > 2)*sq(z - c);
}

static double shapes (double x, double y, double z)
{
  double d = sphere (x, y, z, -0.213, 0.187, 0.031, 0.17);
  /* droplets, from 3 cells to less than one */
  for (int i = 0; i < 8; i++)
    d = max (d, sphere (x, y, z, 0.05 + 0.055*i - 0.003*i*i, -0.05 + 0.041*i,
			0.02*i - 0.07, SCALE*(0.045 - 0.0052*i)));
  /* a thin film with waves */
  return max (d, SCALE*0.012 - fabs (y + 0.3 + 0.03*sin (17.*x + 5.*z)));
}

scalar f[], k1[], k2[], p1[], p2[];
vector h[];

static double largest (scalar a, scalar b, double scale)
{
  double d = 0.;
  int wrong = 0;
  foreach (serial) {
    if ((a[] == nodata) != (b[] == nodata))
      wrong++;
    else if (a[] != nodata)
      d = max (d, fabs (a[] - b[])*(scale ? scale : Delta));
  }
  return wrong ? HUGE : d;
}

int main()
{
  origin (-0.5, AXIS ? 0. : -0.5, -0.5);
  init_grid (16);
  f.refine = f.prolongation = fraction_refine;
  for (int l = 0; l < 4; l++) {
    fraction (f, shapes (x, y - 0.5*AXIS, z));
    adapt_wavelet ({f}, (double[]){1e-2}, dimension == 2 ? 6 : 5, 4);
  }
  fraction (f, shapes (x, y - 0.5*AXIS, z));
  heights (f, h);
  f.height = h;

  coord G = {0.3, -1.2, 0.7}, Z = {0.1, 0.05, -0.2};
  cstats s2 = curvature (f, k2);
  curvature (f, k2, 0.7, add = true);
  position (f, p2, G, Z);
  position (f, p2, G, Z, add = true);
#undef curvature
#undef position
  cstats s1 = curvature (f, k1);
  curvature (f, k1, 0.7, add = true);
  position (f, p1, G, Z);
  position (f, p1, G, Z, add = true);

  double dk = largest (k1, k2, 0.), dp = largest (p1, p2, 1.);
  fprintf (stderr, "cells: heights %d parabola %d average %d centroids %d\n",
	   s2.h, s2.f, s2.a, s2.c);
  fprintf (stderr, "largest difference: curvature*Delta %g position %g\n", dk, dp);
  bool same = s1.h == s2.h && s1.f == s2.f && s1.a == s2.a && s1.c == s2.c;
  if (!same)
    fprintf (stderr, "curvature.h: %d %d %d %d\n", s1.h, s1.f, s1.a, s1.c);
  bool all = s2.h && s2.f && s2.a && s2.c;
  if (!all)
    fprintf (stderr, "a method was not needed\n");
  double tol = sizeof (real) == 4 ? 1e-2 : 1e-8;
  printf ("%s\n", same && all && dk < tol && dp < tol ? "same" : "different");
  return !(same && all && dk < tol && dp < tol);
}
