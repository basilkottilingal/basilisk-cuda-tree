/**
# The Poisson solver on the GPU, against poisson.h

Solves
$$\nabla^2 a + \lambda a = b$$
on an adapted mesh. The solver on the card does the same operations as
`poisson.h` with red/black relaxation, so it must need the same number of
iterations, have the same residuals and give the same solution, up to
round-off. For a Gaussian the exact solution is known too.

See test.sh. usage: test-poisson LEVEL CASE
CASE 0: Gaussian, 1: Gaussian in a periodic box, 2: different conditions on the
walls, 3: as 0 with lambda = -10 (implicit diffusion), 4: as 0, uniform mesh */

#include <float.h>
#define GAUSS_SEIDEL 1
#include "poisson.h"
#include "utils.h"
#include "tree-fields.h"

static long checks = 0, failures = 0;
#define CHECK(cond) do { checks++; if (!(cond) && failures++ < 5)	\
      printf ("line %d: failed: %s\n", __LINE__, #cond); } while (0)

#define S0 0.25 // width (squared) of the Gaussian

int main (int argc, char * argv[])
{
  int maxlevel = argc > 1 ? atoi (argv[1]) : 6;
  int test = argc > 2 ? atoi (argv[2]) : 0;
  L0 = 8.;
  origin (-L0/2., -L0/2., -L0/2.);
  if (test == 1) {
    periodic (right);
#if dimension > 1
    periodic (top);
#endif
#if dimension > 2
    periodic (front);
#endif
  }
  init_grid (8);
  scalar a[], b[], exact[];
  TreeBC bc[6];
  for (int s = 0; s < 6; s++)
    bc[s] = tree_dirichlet (0.);
  a[right] = dirichlet (0.);
  a[left] = dirichlet (0.);
#if dimension > 1
  a[top] = dirichlet (0.);
  a[bottom] = dirichlet (0.);
#endif
#if dimension > 2
  a[front] = dirichlet (0.);
  a[back] = dirichlet (0.);
#endif
  if (test == 2) {
    a[right] = dirichlet (1.);   bc[0] = tree_dirichlet (1.);
    a[left] = neumann (-0.5);    bc[1] = tree_neumann (-0.5);
#if dimension > 1
    a[top] = dirichlet (-2.);    bc[2] = tree_dirichlet (-2.);
    a[bottom] = neumann (0.);    bc[3] = tree_neumann (0.);
#endif
  }
  double lambda = test == 3 ? -10. : 0.;

  refine (level < (test == 4 ? maxlevel : min (maxlevel, 3)) ||
	  (level < maxlevel && sqrt (sq(x) + sq(y) + sq(z)) <
	   1.25*(1 << (maxlevel - level - 1))));
  double sum = 0., volume = 0.;
  foreach (serial) {
    double r2 = sq(x) + sq(y) + sq(z);
    exact[] = exp (- r2/S0);
    b[] = (4.*r2/sq(S0) - 2.*dimension/S0 + lambda)*exact[];
    a[] = 0.;
    sum += b[]*pow (Delta, dimension), volume += pow (Delta, dimension);
  }
  if (test == 1) // there is a solution only if the average of b is zero
    foreach (serial)
      b[] -= sum/volume;

  TreeIds t = {0};
  TreeLinks h = {0}, d = {0};
  tree_ids_update (&t);
  tree_links_update (&h, &t);
  gpu_links_upload (&d, &h);
  double tolerance = sizeof (Real) == 4 ? 2e-3 : 1e-8;

  /**
  On the card. Only the leaves are given. */

  Real * da = gpu_field_new (d.max), * db = gpu_field_new (d.max);
  Real * f = tree_field_get (&t, b);
  for (int id = 0; id < t.n; id++)
    if (!(h.flags[id] & TREE_NODE_LEAF))
      f[id] = 1e30;
  gpu_field_upload (db, f, t.n);
  gpu_wait();
  timer tm = timer_start();
  TreeMgStats s = gpu_poisson (&d, da, db, bc, lambda, tolerance, 4, L0);
  gpu_wait();
  double gpu = timer_elapsed (tm);

  /**
  With Basilisk. */

  const scalar lam[] = lambda;
  tm = timer_start();
  mgstats m = poisson (a, b, lambda = lam, tolerance = tolerance);
  double cpu = timer_elapsed (tm);

  Real * r = (Real *) malloc (t.n*sizeof (Real));
  gpu_field_download (r, da, t.n);
  const Real * c = tree_field_get (&t, a), * e = tree_field_get (&t, exact);
  double diff = 0., error = 0., amax = 0., shift = 0., v = 0.;
  if (test == 1) { // the solution is known up to a constant
    for (int i = 0; i < h.nleaves; i++) {
      int id = h.leaves[i];
      double dv = pow (L0/(1 << tree_level (&h, id)), dimension);
      shift += (r[id] - e[id])*dv, v += dv;
    }
    shift /= v;
  }
  for (int i = 0; i < h.nleaves; i++) {
    int id = h.leaves[i];
    diff = max(diff, fabs (r[id] - c[id]));
    error = max(error, fabs (r[id] - shift - e[id]));
    amax = max(amax, fabs (r[id]));
  }
  printf ("  levels %d-%d, %d leaves, %d cells\n", tree_level (&h, h.leaves[0]),
	  tree_level (&h, h.leaves[h.nleaves - 1]), h.nleaves, h.n);
  printf ("  GPU: %d iterations, residual %.6e -> %.6e, nrelax %d, %.2f ms\n",
	  s.i, s.resb, s.resa, s.nrelax, 1e3*gpu);
  printf ("  CPU: %d iterations, residual %.6e -> %.6e, nrelax %d, %.2f ms "
	  "(1 core)\n", m.i, m.resb, m.resa, m.nrelax, 1e3*cpu);
  printf ("  difference %.1e, largest value %.2f", diff, amax);
  if (test != 2)
    printf (", error with the exact solution %.2e", error);
  printf ("\n");

  CHECK (s.resa <= tolerance && s.i > 2);
  CHECK (amax > 0.5);
  if (sizeof (Real) == 8) {
    CHECK (s.i == m.i && s.nrelax == m.nrelax);
    CHECK (fabs (s.resb - m.resb) <= 1e-11*m.resb);
    CHECK (fabs (s.resa - m.resa) <= 1e-3*m.resa);
    CHECK (fabs (s.sum - m.sum) <= 1e-9*h.nleaves);
    CHECK (diff <= 1e-11*amax);
  }
  else
    CHECK (diff <= 1e-4*amax);
  if (test != 2 && maxlevel >= 6) // coarser meshes are not accurate enough
    CHECK (error < 0.05);

  /**
  In mixed precision, the same solver with and without SINGLE_PRECISION. The
  residual must become as small as in double: in float alone it cannot. The correction is only roughly the same, so the number of
  iterations can change by one. With a residual below the tolerance on both
  sides, the solutions differ by at most about L0^2*tolerance. In a periodic box
  they can also differ by a constant. */

  double * dm = gpu_double_new (d.max), * dbm = gpu_double_new (d.max);
  double * q = (double *) malloc (t.n*sizeof (double));
  for (int id = 0; id < t.n; id++)
    q[id] = f[id];
  gpu_double_upload (dbm, q, t.n);
  TreeMgStats x = gpu_poisson_mixed (&d, dm, dbm, bc, lambda, 1e-8, 4, L0);
  gpu_double_download (q, dm, t.n);
  double mean = 0., mixed = 0.;
  if (test == 1) {
    for (int i = 0; i < h.nleaves; i++) {
      int id = h.leaves[i];
      mean += (q[id] - r[id])*pow (L0/(1 << tree_level (&h, id)), dimension);
    }
    mean /= v;
  }
  for (int i = 0; i < h.nleaves; i++) {
    int id = h.leaves[i];
    mixed = max(mixed, fabs (q[id] - r[id] - mean));
  }
  printf ("  mixed: %d iterations, residual %.6e -> %.6e, nrelax %d, "
	  "difference %.1e\n", x.i, x.resb, x.resa, x.nrelax, mixed);
  CHECK (x.resa <= 1e-8);
  if (sizeof (Real) == 8)
    CHECK (abs (x.i - s.i) <= 1);
  else
    CHECK (x.i > s.i && x.i < 30);
  CHECK (fabs (x.resb - s.resb) <= 1e-6*s.resb);
  CHECK (mixed <= sq(L0)*tolerance);
  free (q);
  gpu_double_free (dm);
  gpu_double_free (dbm);

  free (r);
  gpu_field_free (da);
  gpu_field_free (db);
  gpu_links_free (&d);
  tree_links_free (&h);
  tree_ids_free (&t);
  printf ("%ld checks, %ld failures\n", checks, failures);
  return failures > 0;
}
