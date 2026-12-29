/* foreach_vertex(): the corners of the leaves, each one once, on meshes with one leaf, one
   level, and several levels. Also is_vertex() and foreach_edge(), and fraction(). */
#include "fractions.h"

#define MAXLEVEL (dimension == 2 ? 7 : 5)

/* On periodic axes the vertices on the left and on the right are the same. Basilisk can
   give either position: only periodic functions of x are compared */
#if PERIODIC_X
# define X cos (2.*pi*(x - X0)/L0)
#else
# define X x
#endif

#if dimension == 3
# define END " 0"
#else
# define END ""
#endif

static void vertices (int mesh)
{
  vertex scalar a[], b[];
  scalar c[];
  long n = 0, edges = 0, right = 0;
  double s1 = 0., s2 = 0., s3 = 0., s4 = 0., high = - HUGE;
  foreach_vertex (reduction(+:n) reduction(+:s1) reduction(max:high)) {
    n++;
    s1 += Delta*level*(1. + X + 2.*y + 4.*z);
    if (X + y + z > high) high = X + y + z;
  }

  /* writing, then reading: each vertex must be done once */
  foreach_vertex()
    a[] = sin (3.*X) + 2.*cos (5.*y) + X*z, b[] = 0.;
  foreach_vertex()
    b[] += 1. + a[]*a[];
  foreach_vertex (reduction(+:s2))
    s2 += b[]*(1. + sq(X) + y);

  /* the corners of the leaves, which need the boundary conditions and the values
     between two levels */
  foreach() {
    c[] = 0.;
    for (int i = 0; i <= 1; i++)
      for (int j = 0; j <= 1; j++)
#if dimension == 3
	for (int k = 0; k <= 1; k++)
	  c[] += a[i,j,k]*(1 + i + 2*j + 4*k);
#else
	c[] += a[i,j]*(1 + i + 2*j);
#endif
  }
  foreach (reduction(+:s3))
    s3 += c[]*(1. + y);

  /* the flags of the neighbours */
  foreach_vertex (reduction(+:right))
    if (is_vertex (neighbor(1)))
      right++;
#if dimension == 3
  foreach_edge (reduction(+:edges) reduction(+:s4))
    edges++, s4 += Delta*(a[] + a[1]);
#endif
  printf ("vertices %d %ld %ld %ld 0 0%s %.17g %.17g %.17g %.17g %.17g\n", mesh, n,
	  right, edges, END, s1/n, s2/n, s3/n, s4/n, high);

  /* the usual reason to have vertices */
  scalar f[];
  face vector s[];
  fraction (f, sq(0.41) - sq(X/2.) - sq(y) - sq(z));
  vertex scalar phi[];
  foreach_vertex()
    phi[] = sq(0.37) - sq(X/2.) - sq(y - 0.05) - sq(z);
  scalar g[];
  fractions (phi, g, s);
  double v1 = 0., v2 = 0., v3 = 0.;
  foreach (reduction(+:v1) reduction(+:v2))
    v1 += f[]*dv()*(1. + y), v2 += g[]*dv()*(1. + y);
  foreach_face (reduction(+:v3))
    v3 += s.x[]*Delta*(1. + y);
  printf ("fraction %d 0 0 0 0 0%s %.17g %.17g %.17g\n", mesh, END, v1, v2, v3);
}

int main()
{
#if PERIODIC_X
  periodic (right);
#endif
  size (1.7);
  origin (-0.5, -0.6, -0.7);
  init_grid (1);
  vertices (0);
  init_grid (8);
  vertices (1);
  refine (level < MAXLEVEL && sq(x + 0.4) + sq(y + 0.2) + sq(z) <
	  sq(0.9 - 0.12*level));
  vertices (2);
}
