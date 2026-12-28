/* Adapts to moving fields, and prints all the cells with all their values, the
   ghost cells too. The same file must come out of all the grids. */
#include "utils.h"
#include "poisson.h"

#ifndef MAXLEVEL
# define MAXLEVEL (dimension == 1 ? 9 : dimension == 2 ? 7 : 5)
#endif

scalar s[], c[], a[], b[];
vector v[];
face vector uf[];

#if WALLS
s[left]   = dirichlet (1.);
s[right]  = neumann (2.);
v.n[left] = dirichlet (0.5);
uf.n[left] = 0.25;
#if dimension > 1
s[top]    = dirichlet (y);
v.t[left] = dirichlet (x + 2.);
v.n[top]  = neumann (1.);
v.t[bottom] = dirichlet (-1.);
uf.t[top] = 3.;
uf.t[bottom] = - 2.;
uf.t[left] = 7.;
a[top]    = dirichlet (0.);
#endif
#if dimension > 2
s[front]  = dirichlet (z);
v.r[left] = dirichlet (7.);
v.t[front] = neumann (3.);
uf.n[back] = 0.5;
uf.r[top] = - 4.;                      /* all the sides, all different */
uf.r[bottom] = 4.;
uf.r[left] = 8.;
uf.t[back] = 5.;
uf.r[front] = 6.;
#endif
a[left]   = dirichlet (0.);
#endif

double shape (double x, double y, double z, double t)
{
  return exp (- 300.*(sq(x - 0.3*cos(t)) + sq(y - 0.3*sin(t)) + sq(z - 0.1*t)));
}

/* Applies the conditions on uf twice. Near an edge, a ghost face is a copy of a
   face on the wall, which has its own condition: with one pass, Basilisk's result
   depends on the order of its cells */
void boundary_uf()
{
  for (int i = 0; i < 2; i++) {
    foreach_face()
      uf.x[] = uf.x[] + 0.;
    boundary ((scalar *){uf});
  }
}

void dump_all (int step)
{
  boundary (all);
  printf ("# step %d leaves %ld depth %d\n", step, grid->tn, depth());
  foreach_cell() {
    printf ("%d %d %d %d %d", level, cell.pid, cell.neighbors,
	    is_leaf (cell) ? 1 : 0, is_active (cell) ? 1 : 0);
    double X[3] = {x, y, z};
    for (int d = 0; d < dimension; d++)
      printf (" %g", X[d]);
    if (is_active (cell))
      for (scalar f in all) {
	double sum = 0.;
	int o = f.face ? 0 : -1, axis = !f.face || f.i == f.v.x.i ? 0 :
	  dimension > 1 && f.i == f.v.y.i ? 1 : 2, w = 1;
	for (int i = axis == 0 ? o : -1; i <= 1; i++)
	  for (int j = dimension < 2 ? 0 : axis == 1 ? o : -1; j <= (dimension > 1); j++)
	    for (int k = dimension < 3 ? 0 : axis == 2 ? o : -1; k <= (dimension > 2); k++)
	      sum += (1. + 0.1*(w++))*f[i,j,k];
	printf (" %.15g %.15g", f[] + 0., sum + 0.);
      }
    printf ("\n");
  }
}

int main()
{
#if !WALLS
  foreach_dimension()
    periodic (right);
#elif PERIODIC_X
  periodic (right);
#endif
  size (1.);
  origin (-0.5, -0.5, -0.5);
  init_grid (16);
  s.gradient = minmod2;
#if TREE
  c.refine = c.prolongation = refine_injection;
#endif
  foreach() {
    s[] = shape (x, y, z, 0.);
    c[] = x + 2.*y - z;
    a[] = 0.;
    foreach_dimension()
      v.x[] = sin (3.*x) + cos (5.*y);
  }
  foreach_face()
    uf.x[] = cos (2.*x)*sin (3.*y + z);
  boundary_uf();
  for (int step = 0; step < 6; step++) {
    adapt_wavelet ({s, v}, (double[]){1e-3, 0.03, 0.03, 0.03}, MAXLEVEL, 2);
    boundary_uf();
    foreach() {
      s[] = shape (x, y, z, 0.3*(step + 1));
      c[] += s[];
    }
    foreach()
      foreach_dimension()
	v.x[] += 0.1*(s[1] - s[-1]);
    foreach_face()
      uf.x[] += face_value (s, 0);
    boundary_uf();
    double sum = 0., vol = 0.;
    foreach (reduction(+:sum) reduction(+:vol))
      sum += dv()*s[], vol += dv();
    foreach()
      b[] = s[] - sum/vol;
    TOLERANCE = 1e-6;
    mgstats mg = poisson (a, b);
    double amax = statsf (a).max;
    printf ("# poisson %d %d %.6g\n", mg.i, mg.nrelax, amax);
    dump_all (step);
  }
  /* the levels above the leaves, down to the root and its periodic copies */
  for (int l = 0; l <= 2; l++) {
    foreach_level (l)
      a[] = l == 0 ? 7. : coarse(a,child.x) + coarse(a,0,child.y) + x;
    boundary_level ({a}, l);
    foreach_level (l)
      b[] = a[1] + 2.*a[-1] + 3.*a[0,1] + 5.*a[0,-1];
  }
  foreach_cell() {
    if (level <= 2) {
      double X[3] = {x, y, z};
      printf ("%d 0 0 0 0", level);
      for (int d = 0; d < dimension; d++)
	printf (" %g", X[d]);
      printf (" %.15g %.15g\n", a[], b[]);
    }
    else
      continue;
  }
  unrefine (level > 3 && x > 0.);
  boundary_uf();
  dump_all (100);
  refine (level < 5 && x < - 0.3);
  boundary_uf();
  dump_all (101);
}
