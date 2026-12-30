/* A tracer transported with a volume fraction explodes when a cell which is almost
   empty is refined. In such a cell the tracer is only a round-off error, here 1e-17,
   and T/f can be anything. The fractions of the new cells are not exact either, so
   that the tracer of the new cells is (error on f)*T/f.

   Very likely what happened in a simulation of drops falling into a pool: there are
   cells with f = 1e-70 or less, and after 6000 steps the tracer became 4e12 times too
   large */

#include "utils.h"
#include "fractions.h"
face vector uf[];
double dt = 0.;
#include "vof.h"

scalar f[], T[], * interfaces = {f};

int main()
{
  f.tracers = {T};
  for (int inverse = 0; inverse <= 1; inverse++)
    for (double tiny = 1e-20; tiny > 1e-81; tiny *= 1e-20) {
      if (inverse && tiny < 1e-16)            /* 1. - 1e-20 is 1. */
	tiny = 1e-15;
      init_grid (16);
      T.inverse = inverse, T.c = f;
      f.refine = f.prolongation = fraction_refine;
      T.refine = T.prolongation = vof_concentration_refine;
      /* full below a plane, and almost empty in the cells just above it */
      foreach() {
	double h = (0.4 + 0.11*x + 0.07*(dimension > 2)*z - y)/Delta + 0.5;
	double a = h > 0. ? min (h, 1.) : h > -1. ? tiny : 0.;
	f[] = inverse ? 1. - a : a;
	T[] = a > 2.*tiny ? a : a > 0. ? 1e-17 : 0.;
      }
      double before = statsf (T).sum;
      refine (level < 5);
      double after = statsf (T).sum;
      fprintf (stderr, "%s = %.0e: amount of tracer %g -> %g\n",
	       inverse ? "1 - f" : "f", tiny, before, after);
      if (inverse)
	break;
    }
}
