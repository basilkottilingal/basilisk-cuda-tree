/* adapt_wavelet() with all kinds of refine() and prolongation(): prints all the
   leaves after each step. The same file must come out of all the grids.

   -DCPU_REFINE=1: with functions which cannot be kernels. They are done on the
   CPU, between the others, with a warning.
   -DCOARSEN=1: a field has its own coarsen(): all is done by Basilisk's version */
/* it reads values two cells away: Basilisk only fills one layer by default */
#define BGHOSTS 2
#include "utils.h"
#include "fractions.h"

#ifndef MAXLEVEL
# define MAXLEVEL (dimension == 2 ? 7 : 5)
#endif

scalar lin[], lim[], inj[], c[], w[], * list = {lin, lim, inj, c, w};
vector v[];
face vector uf[], ug[];
scalar other[];                            /* not in the list of adapt_wavelet() */

#if WALLS
lin[left]  = dirichlet (1.);
lin[right] = neumann (2.);
lim[top]   = dirichlet (y);
v.n[left]  = dirichlet (0.5);
v.t[top]   = dirichlet (2.);
uf.n[left] = 0.25;
#endif

#if CPU_REFINE
/* it writes in a table of the program, which is not possible on the card */
static double table[16];
static void refine_table (Point point, scalar s)
{
  table[level] = s[];
  double gx = (s[1] - s[-1])/8.;
  foreach_child()
    s[] = table[level - 1] + child.x*gx;
}
#endif

#if COARSEN
static void coarsen_mark (Point point, scalar s)
{
  s[] += 0.01;
}
#endif

static double weight[3] = {1., 4., 9.};

/* reads the diagonal neighbours, another field, and a table of the program */
static void refine_diagonal (Point point, scalar s)
{
  double g = (s[1,1] - s[-1,-1] + s[1,-1] - s[-1,1])/16., a = lin[]*weight[1]/400.;
  foreach_child()
    s[] = coarse(s) + child.x*g + child.y*a;
}

static double shape (double x, double y, double z, double t)
{
#if WALLS
  t *= 1.3;                                 /* it goes along the walls */
  double r = 0.42;
#else
  double r = 0.25;
#endif
  return exp (- 200.*(sq(x - r*cos(t)) + sq(y - r*sin(t)) + sq(z - 0.05*t)));
}

static double divergence (void)
{
  double max = 0.;
  foreach (reduction(max:max)) {
    double d = 0.;
    foreach_dimension()
      d += uf.x[1] - uf.x[];
    d = fabs(d)/Delta;
    if (d > max)
      max = d;
  }
  return max;
}

int main()
{
#if !WALLS
  foreach_dimension()
    periodic (right);
#endif
  size (1.);
  origin (-0.5, -0.5, -0.5);
  init_grid (16);
  lim.gradient = minmod2;
  lin.refine = lim.refine = refine_linear;
  inj.refine = inj.prolongation = refine_injection;
  c.refine = c.prolongation = fraction_refine;
  w.refine = refine_diagonal;
#if CPU_REFINE
  w.refine = refine_table;
  inj.prolongation = refine_table;
#endif
#if COARSEN
  w.coarsen = coarsen_mark;
#endif
  uf.x.refine = refine_face_solenoidal;
  /* the curl of a potential, on the uniform mesh: no divergence */
  foreach_face() {
    double k = 2.*pi, h = Delta/2.;
    uf.x[] = (sin (k*(y + h))*cos (k*x) - sin (k*(y - h))*cos (k*x))/Delta;
    ug.x[] = sin (k*x) + y;
  }
#if dimension == 3
  foreach_face(z) uf.z[] = 0.;
#endif
  foreach_face(y) {
    double k = 2.*pi, h = Delta/2.;
    uf.y[] = - (cos (k*(x + h))*sin (k*y) - cos (k*(x - h))*sin (k*y))/Delta;
  }
  foreach() {
    inj[] = x + 2.*y;
    /* not centred: with equal slopes, the last bit decides in mycs() */
    c[] = clamp (0.5 + 20.*(0.3 - sqrt (sq(x - 0.013) + sq(y + 0.027) +
					sq(z - 0.0071))), 0., 1.);
    w[] = x*y;
    other[] = x;
    foreach_dimension()
      v.x[] = cos (3.*x)*y;
  }
  for (int step = 0; step < 8; step++) {
    foreach() {
      lin[] = shape (x, y, z, 0.5*step) + 0.1*x;
      lim[] = 2.*shape (x, y, z, 0.5*step + 1.);
    }
    /* on the CPU: it must go to the card, although it is not in the list */
    foreach_cell()
      if (is_leaf (cell))
	other[] = step + x;
    /* the last field decides nothing by itself, but its error is computed */
    astats s = adapt_wavelet ({lin, lim, inj}, (double[]){2e-3, 1e-2, 10.},
			      MAXLEVEL, step == 5 ? 5 : 2,
			      (scalar *){lin, lim, inj, c, w, v, uf, ug});
    printf ("# step %d leaves %ld depth %d\n", step, grid->tn, depth());
    if (s.nf + s.nc == 0)
      printf ("0 1 2 3 4 nothing has changed\n");
    double d = divergence();
    if (d > 1e-10)
      printf ("0 1 2 3 4 divergence %g\n", d);
    double sides = 0.;                         /* on the CPU, on the new mesh */
    for (int b = 0; b < 2*dimension; b++)
      foreach_boundary (b, reduction(+:sides))
	sides += (b + 1)*lin[];
    printf ("0 1 2 3 4 0 0 0 %.10g\n", sides);
    /* no value is known in the new cells: this is a corner where the mesh does
       not change */
    double corner = 0.;
    if (step == 3)
      foreach (reduction(+:corner))
	if (x < -0.25 && y < -0.25)
	  corner += other[];
    printf ("0 1 2 3 4 0 0 0 %.10g\n", corner);
    foreach()
      other[] = 1.;
    boundary ({lin, lim, inj, c, w, v, uf, ug, other});
    foreach_cell()
      if (is_leaf (cell)) {
	printf ("%d %d %d %d %d %g %g", level, cell.pid, cell.neighbors,
		is_leaf (cell), is_active (cell), x, y);
#if dimension == 3
	printf (" %g", z);
#endif
	for (scalar s in {lin, lim, inj, c, w, v, uf, ug, other})
	  printf (" %.15g %.15g", s[], s.face ? s[] : s[1] + 2.*s[-1,1]);
	/* two cells away, also outside, where there is no boundary condition */
	printf (" %.15g %.15g\n", lin[2] + 3.*lin[-2], v.x[0,2] + 3.*v.x[0,-2]);
      }
  }
}
