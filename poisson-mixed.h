/**
# poisson() in mixed precision, for our grids on the card

poisson_mixed() has the arguments of [poisson()](/src/poisson.h), and returns the
same statistics. The residual is computed in double, the multigrid correction in
float: see [poisson-mixed-cuda.h]().

With POISSON_MIXED, this header must be included first. The solvers included after
it then use poisson_mixed() in place of poisson(), also in project():

~~~c
#define POISSON_MIXED 1
#include "poisson-mixed.h"
#include "navier-stokes/centered.h"
~~~

The viscosity has its own solver, which is not changed. */

#if POISSON_MIXED
# define project project_basilisk
#endif
#include "poisson.h"
#undef project

#if TREE_CARD

/**
Is it a problem that the solver of the card can do? It only knows the usual
prolongation and restriction of scalars. In poisson() the correction has those of
*a*, and the residual those of *res*, or of *b* if there is no *res*. */

static bool poisson_mixed_can (scalar a, scalar b, scalar * res, bool flux)
{
#if EMBED
  return false;
#else
  scalar r = res ? res[0] : b;
  return _card_ready && !on_cpu && !flux && a.block <= 1 && depth() > 0 &&
    a.prolongation == refine_bilinear && a.restriction == restriction_average &&
    r.restriction == restriction_average;
#endif
}

#endif // TREE_CARD

/**
We solve for the change *e* of *a*, starting from the residual *r* of *a*:
$$
\nabla\cdot(\alpha\nabla e) + \lambda e = r = b - L(a)
$$
Basilisk computes *r*, with the boundary conditions of *a*, whatever they are. The
conditions of *e* are the homogeneous ones: a ghost cell is the cell inside times
a factor. To know the factors we apply these conditions to a field which is one
everywhere.

Where this is not possible, and on the CPU, it is poisson(). */

trace
mgstats poisson_mixed (scalar a, scalar b,
		       (const) face vector alpha = {{-1}},
		       (const) scalar lambda = {-1},
		       double tolerance = 0.,
		       int nrelax = 4,
		       int minlevel = 0,
		       scalar * res = NULL,
		       double (* flux) (Point, scalar, vector, double *) = NULL)
{
  if (alpha.x.i < 0)
    alpha[] = {1.,1.,1.};
  if (lambda.i < 0)
    lambda[] = 0.;
#if TREE_CARD
  if (poisson_mixed_can (a, b, res, flux != NULL)) {
    restriction ({alpha,lambda});
    struct Poisson p = {a, b, alpha, lambda, tolerance, nrelax, minlevel, res};
    if (!tolerance)
      tolerance = TOLERANCE;
    scalar r[], e[], factor[];
    mgstats s = {0};
    double sum = 0.;
    foreach (reduction(+:sum))
      sum += b[];
    s.sum = sum;
    s.nrelax = nrelax;
    s.minlevel = max(1, minlevel);

    /* the conditions of a can depend on other fields, which have changed */
    set_dirty_stencil (a);
    s.resb = s.resa = residual ({a}, {b}, {r}, &p);

    for (int d = 0; d < nboundary; d++)
      factor.boundary[d] = a.boundary_homogeneous[d];
    reset ({factor}, 1.);
    boundary ({factor});

    TreePoisson q = {0};
    int ialpha[dimension], n = 0;
    foreach_dimension() {
      ialpha[n] = is_constant (alpha.x) ? -1 : alpha.x.i;
      q.alphac[n++] = is_constant (alpha.x) ? constant (alpha.x) : 0.;
    }
    q.lambdac = is_constant (lambda) ? constant (lambda) : 0.;
    q.minlevel = s.minlevel;

    /**
    Once is enough. In double precision we make sure of it, with the residual of
    Basilisk for the new *a*. In single precision *a* is rounded, and this residual
    cannot be small. */

    bool again = true;
    while (again && s.i < NITERMAX) {
      q.nitermin = s.i ? 1 : NITERMIN, q.nitermax = NITERMAX - s.i;
      fields_on_card ({r, e, factor, alpha, lambda});
      TreeMgStats m = card_poisson_mixed (e.i, r.i, ialpha,
					  is_constant (lambda) ? -1 : lambda.i,
					  factor.i, &q, tolerance, s.nrelax, L0);
      e.gpu.stored = -1;
      foreach()
	a[] += e[];
      s.i += m.i, s.nrelax = m.nrelax, s.resa = m.resa;
      again = false;
#if !SINGLE_PRECISION
      s.resa = residual ({a}, {b}, {r}, &p);
      again = s.resa > 1.01*tolerance;
#endif
    }
    if (res)
      residual ({a}, {b}, res, &p);
    return s;
  }
#endif // TREE_CARD
  return poisson (a, b, alpha, lambda, tolerance, nrelax, minlevel, res, flux);
}

/**
The functions which the other solvers call. project() is that of poisson.h. */

#if POISSON_MIXED
trace
mgstats project (face vector uf, scalar p,
		 (const) face vector alpha = unityf,
		 double dt = 1.,
		 int nrelax = 4)
{
  scalar div[];
  foreach() {
    div[] = 0.;
    foreach_dimension()
      div[] += uf.x[1] - uf.x[];
    div[] /= dt*Delta;
  }
  mgstats mgp = poisson_mixed (p, div, alpha,
			       tolerance = TOLERANCE/sq(dt), nrelax = nrelax);
  foreach_face()
    uf.x[] -= dt*alpha.x[]*face_gradient_x (p, 0);
  return mgp;
}
# define poisson poisson_mixed
#endif // POISSON_MIXED
