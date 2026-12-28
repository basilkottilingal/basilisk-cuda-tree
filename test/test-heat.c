/**
# Heat equation on the GPU

Solves
$$\partial_t T = \nabla^2 T$$
with explicit time steps on a fixed adapted mesh. The leaves are uploaded once,
all the steps are done on the card, and the result is downloaded once.

It is compared with the same scheme written with Basilisk's `foreach()`, and
for a Gaussian far from the walls, with the exact solution.

The Laplacian is either computed directly in the cells, or as the divergence of
fluxes on the faces (FLUX = 1). Only the second one conserves heat when the mesh
has several levels.

See test.sh. usage: test-heat LEVEL CASE STEPS FLUX
CASE 0: Gaussian, 1: Gaussian in a periodic box, 2: walls at different
temperatures */

#include <float.h>
#include "utils.h"
#include "tree-fields.h"

/* test-heat.cu */
void gpu_heat_step (const TreeLinks * d, Real * T, Real * lap,
		    const TreeBC * bc, double L0, double dt);
void gpu_heat_flux_step (const TreeLinks * d, Real * T, Real * lap, FaceField g,
			 const TreeBC * bc, double L0, double dt);

static long checks = 0, failures = 0;
#define CHECK(cond) do { checks++; if (!(cond) && failures++ < 5)	\
      printf ("line %d: failed: %s\n", __LINE__, #cond); } while (0)

#define S0 0.25 // initial width (squared) of the Gaussian

static double gaussian (double x, double y, double z, double time)
{
  double s = S0 + 4.*time;
  return pow (S0/s, dimension/2.)*exp (- (x*x + y*y + z*z)/s);
}

static double total (scalar s)
{
  double sum = 0.;
  foreach (serial)
    sum += s[]*pow (Delta, dimension);
  return sum;
}

int main (int argc, char * argv[])
{
  int maxlevel = argc > 1 ? atoi (argv[1]) : 6;
  int test = argc > 2 ? atoi (argv[2]) : 0;
  int steps = argc > 3 ? atoi (argv[3]) : 100;
  bool flux = argc > 4 && atoi (argv[4]);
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
  scalar T[], lap[], start[];
  TreeBC bc[6];
  for (int b = 0; b < 6; b++)
    bc[b] = tree_neumann (0.);
  if (test == 2) {
    T[right] = dirichlet (1.);   bc[0] = tree_dirichlet (1.);
    T[left] = neumann (-0.5);    bc[1] = tree_neumann (-0.5);
#if dimension > 1
    T[top] = dirichlet (-2.);    bc[2] = tree_dirichlet (-2.);
#endif
  }

  /**
  The mesh is refined around the origin, one level less each time the distance
  doubles. For the walls, the finest cells must touch them: the centre is
  moved to a corner. */

  double c = test == 2 ? L0/2. : 0., cz = dimension > 2 ? c : 0.;
  refine (level < maxlevel && sqrt (sq(x - c) + sq(y - c) + sq(z - cz)) <
	  1.25*(1 << (maxlevel - level - 1)));
  foreach()
    T[] = start[] = gaussian (x, y, z, 0.);

  TreeIds t = {0};
  TreeLinks h = {0}, d = {0};
  tree_ids_update (&t);
  tree_links_update (&h, &t);
  gpu_links_upload (&d, &h);
  int lmin = maxlevel, lmax = 0;
  for (int e = 0; e < h.nleaves; e++)
    lmin = min(lmin, tree_level (&h, h.leaves[e])), lmax = max(lmax, tree_level (&h, h.leaves[e]));
  CHECK (lmax == maxlevel && lmin < lmax); // the mesh must have level jumps

  /* half of the largest stable time step */
  double dt = 0.5*sq(L0/(1 << maxlevel))/(2.*dimension), before = total (T);

  /**
  On the card. Only the leaves are given: the rest is set to a huge value, so
  that a cell which is not filled would be noticed. */

  Real * f = tree_field_get (&t, T);
  for (int id = 0; id < t.n; id++)
    if (!(h.flags[id] & TREE_NODE_LEAF))
      f[id] = 1e30;
  Real * dT = gpu_field_new (d.max), * dlap = gpu_field_new (d.max);
  FaceField dg = gpu_face_new (d.max);
  gpu_field_upload (dT, f, t.n);
  gpu_wait();
  timer tm = timer_start();
  for (int i = 0; i < steps; i++)
    if (flux)
      gpu_heat_flux_step (&d, dT, dlap, dg, bc, L0, dt);
    else
      gpu_heat_step (&d, dT, dlap, bc, L0, dt);
  gpu_wait();
  double gpu = timer_elapsed (tm)/steps;
  gpu_field_download (f, dT, t.n);

  /**
  The same with Basilisk. */

  tm = timer_start();
  face vector g[];
  for (int i = 0; i < steps; i++) {
    if (flux) {
      foreach_face (serial)
	g.x[] = (T[] - T[-1])/Delta;
      foreach (serial) { // Basilisk matches the fluxes before this loop
	double sum = 0.;
	foreach_dimension()
	  sum += g.x[1] - g.x[];
	lap[] = sum/Delta;
      }
    }
    else
      foreach (serial) {
	double sum = 0.;
	foreach_dimension()
	  sum += T[1] + T[-1];
	lap[] = (sum - 2.*dimension*T[])/sq(Delta);
      }
    foreach (serial)
      T[] += dt*lap[];
  }
  double cpu = timer_elapsed (tm)/steps;

  double eps = sizeof (Real) == 4 ? FLT_EPSILON : DBL_EPSILON;
  double emax = 0., change = 0., exact = 0.;
  scalar card[];
  for (int id = 0; id < t.n; id++)
    if (h.flags[id] & TREE_NODE_LEAF)
      ((real *) (tree_cell_data (t.index[id].level, t.index[id].x) +
		 sizeof (Cell)))[card.i] = f[id];
  foreach (serial) {
    double e = fabs (card[] - T[]);
    CHECK (e <= 10.*steps*eps); // round-off can add up at each step
    emax = max(emax, e);
    change = max(change, fabs (T[] - start[]));
    exact = max(exact, fabs (card[] - gaussian (x, y, z, dt*steps)));
  }
  CHECK (change > 0.02); // something must have happened
  printf ("  levels %d-%d, %d leaves, %d cells, %d steps to t = %.3g\n",
	  lmin, lmax, h.nleaves, h.n, steps, dt*steps);
  printf ("  GPU %.3f ms/step, CPU (1 core) %.2f ms/step, difference %.1e, "
	  "change of T %.2f\n", 1e3*gpu, 1e3*cpu, emax, change);
  if (test != 2) {
    double gain = total (card)/before - 1.;
    printf ("  error with the exact solution %.2e, heat gained %+.2e\n",
	    exact, gain);
    CHECK (exact < 0.1*change);
    if (flux)
      CHECK (fabs (gain) < (sizeof (Real) == 4 ? 1e-5 : 1e-12));
    else
      CHECK (fabs (gain) > 1e-3); // shows that the test can see it
  }

  gpu_field_free (dT);
  gpu_field_free (dlap);
  gpu_face_free (&dg);
  gpu_links_free (&d);
  tree_links_free (&h);
  tree_ids_free (&t);
  printf ("%ld checks, %ld failures\n", checks, failures);
  return failures > 0;
}
