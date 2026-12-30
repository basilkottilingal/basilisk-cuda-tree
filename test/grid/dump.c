/* dump() and restore(). usage: ./dump write FILE, or ./dump read FILE COPY
   Prints all the leaves after it, and after two more adaptations. With COPY, reads the
   file again and writes it: the copy must be the same */

#include "utils.h"
#include "fractions.h"

scalar a[], b[], f[];
vector u[];
face vector g[];                        /* not written: restore() sets it to 0 */

#if WALLS
u.t[bottom] = dirichlet (0.3);
a[top]      = neumann (2.);
a[left]     = dirichlet (y);
#endif

#define MAXLEVEL (dimension == 2 ? 7 : 5)
/* not in the middle, and three different axes: as in drop.c */
#define DROP(x0) (1. - sq((x - (x0) - 0.013)/0.61) - sq((y + 0.041)/0.53) - \
		  (dimension > 2)*sq((z - 0.057)/0.57))

static void show()
{
  scalar lap[];                         /* with the neighbours, so the ghost cells */
  foreach() {
    double l = 0.;
    foreach_dimension()
      l += a[1] - 2.*a[] + a[-1];
    foreach_neighbor(1)
      l += 0.1*b[];
    lap[] = l;
  }
  double sum = 0., face = 0.;
  foreach (reduction(+:sum))
    sum += b[]*dv();
  foreach_face (reduction(+:face))
    face += fabs (g.x[]);
  printf ("# step 0 leaves %ld depth %d\n", grid->tn, depth());
  printf ("0 0 0 0 0 0 0 0 %g %g %g %.15g %.15g\n", t, X0, L0, sum, face);
  foreach_cell()
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      for (scalar s in {a, b, f, u, lap})
	printf (" %.15g", s[]);
      printf ("\n");
    }
}

int main (int argc, char * argv[])
{
#if !WALLS
  foreach_dimension()
    periodic (right);
#endif
  f.refine = f.prolongation = fraction_refine;
  if (!strcmp (argv[1], "write")) {
    size (2.7);
    origin (-1.35, -1.35, -1.35);
    init_grid (16);
    foreach()
      a[] = sin (3.*x)*cos (2.*y) + z;
    fraction (f, DROP(0.1));
    for (int i = 0; i < 4; i++) {
      adapt_wavelet ({f, a}, (double[]){1e-2, 1e-2}, MAXLEVEL, 2);
      foreach() {
	a[] = sin (3.*x)*cos (2.*y) + z;
	foreach_dimension()
	  u.x[] = x*y + a[];
      }
      fraction (f, DROP(0.1 + 0.1*i));
    }
    foreach()                           /* the last values are only on the card */
      b[] = a[1] + f[]/3.;
    dump (argv[2]);
  }
  else {
    /* another mesh, domain and values before: nothing may remain */
    init_grid (32);
    foreach() {
      a[] = 1e6*x, b[] = 7.;
      foreach_dimension()
	u.x[] = 1e5;
    }
    foreach_face()
      g.x[] = 9.;
    refine (level < 6 && fabs (x - 0.3) < 0.1);
    foreach()
      a[] = b[] + 1e6;
    if (!restore (argv[2]))
      return 1;
  }
  show();
  adapt_wavelet ({f, a}, (double[]){3e-2, 3e-2}, MAXLEVEL - 1, 2);
  show();
  adapt_wavelet ({f, a}, (double[]){5e-3, 5e-3}, MAXLEVEL, 2);
  show();
  if (argc > 3) {
    restore (argv[2]);
    dump (argv[3]);
  }
}
