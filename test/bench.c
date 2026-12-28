/**
# Times the kernels on the GPU, or the same operations with Basilisk

See bench.sh. usage: bench LEVEL

Compiled with -DBENCH_GPU=1 for the GPU. Prints the number of leaves and of
cells, the times in ms of each operation in the order of `names`, and for the
GPU its arithmetic speed in Gflop/s.

The last ones are for the mesh. They run on one core of the CPU in all the
programs: with our tree (tree.c) in those for the GPU, and with Basilisk's tree
in the others.

* remesh: refines some of the leaves, then coarsens them again,
* lists: rebuilds the lists of cells, when the mesh has not changed,
* remesh+lists: both. This is more than their sum for our tree, which also
  updates the links of the cells which have changed,
* links-upload: copies all the links and lists to the card (0 for the CPU).

To add an operation: a name, and a case in both run() functions. */

#define GAUSS_SEIDEL 1 // the same relaxation as on the GPU
#include "poisson.h"
#include "utils.h"
#include "tree-fields.h"
#include "test-tree.h"

static const char * names[] = {"boundary", "laplacian", "heat-step",
			       "gradient", "matching", "divergence",
			       "flux-step", "poisson",
			       "remesh", "lists", "remesh+lists",
			       "links-upload"};
#define NOP ((int) (sizeof (names)/sizeof (names[0])))

scalar T[], lap[], sol[], rhs[]; // sol, rhs: solution and r.h.s. for poisson
const double tolerance = 1e-2;
face vector g[];
double dt;

/* the leaves to refine: their indices in Basilisk's tree, their ids in ours */
typedef struct { int level, x[dimension], id; } Pick;
static Pick * picks = NULL;
static int npick = 0;

#if BENCH_GPU
void gpu_heat_step (const TreeLinks * d, Real * T, Real * lap,
		    const TreeBC * bc, double L0, double dt); // test-heat.cu
void gpu_heat_flux_step (const TreeLinks * d, Real * T, Real * lap, FaceField g,
			 const TreeBC * bc, double L0, double dt);
double gpu_arithmetic (void); // bench.cu

static TreeLinks d = {0};
static TreeBC bc[6], bcsol[6];
static Real * dT, * dlap;
static FaceField dg;
static Real * dsol, * dzero, * drhs;
static void * our; // our tree, with the same mesh
static TreeLinks dour = {0};

static void run (int op)
{
  switch (op) {
  case 0: gpu_boundary (&d, dT, bc, L0); break;
  case 1: gpu_laplacian (&d, dT, dlap, L0); break;
  case 2: gpu_heat_step (&d, dT, dlap, bc, L0, dt); break;
  case 3: gpu_face_gradient (&d, dT, dg, L0); break;
  case 4: gpu_flux_matching (&d, dg); break;
  case 5: gpu_divergence (&d, dg, dlap, L0); break;
  case 6: gpu_heat_flux_step (&d, dT, dlap, dg, bc, L0, dt); break;
  case 7: // from zero each time
    gpu_field_copy (dsol, dzero, d.n);
    gpu_poisson (&d, dsol, drhs, bcsol, 0., tolerance, 4, L0);
    break;
  case 8:
    for (int i = 0; i < npick; i++)
      our_refine (our, picks[i].id);
    for (int i = 0; i < npick; i++)
      our_coarsen (our, picks[i].id);
    our_commit (our);
    break;
  case 9: our_relist (our); break;
  case 10: run (8), run (9); break;
  case 11: gpu_links_upload (&dour, our_links (our)); break;
  }
}
#else // CPU
static void laplacian()
{
  foreach() {
    double sum = 0.;
    foreach_dimension()
      sum += T[1] + T[-1];
    lap[] = (sum - 2.*dimension*T[])/sq(Delta);
  }
}

static void gradient()
{
  foreach_face()
    g.x[] = (T[] - T[-1])/Delta;
}

static void matching()
{
  vectorl list = {NULL};
  foreach_dimension()
    list.x = list_append (list.x, g.x);
  boundary_face (list);
  foreach_dimension()
    free (list.x);
}

static void divergence()
{
  foreach() {
    double sum = 0.;
    foreach_dimension()
      sum += g.x[1] - g.x[];
    lap[] = sum/Delta;
  }
}

static Point pick_point (int i)
{
  Point point = {0};
  point.level = picks[i].level;
  point.i = picks[i].x[0], point.j = picks[i].x[1], point.k = picks[i].x[2];
  return point;
}

static void run (int op)
{
  switch (op) {
  case 0: boundary_level ({T}, -1); break;
  case 1: laplacian(); break; // the halo cells are already filled
  case 2:
    laplacian();
    foreach()
      T[] += dt*lap[];
    break;
  case 3: gradient(); break;
  case 4: matching(); break;
  case 5: divergence(); break;
  case 6:
    gradient();
    divergence(); // the matching is automatic
    foreach()
      T[] += dt*lap[];
    break;
  case 7:
    foreach()
      sol[] = 0.;
    poisson (sol, rhs, tolerance = tolerance);
    break;
  case 8:
    for (int i = 0; i < npick; i++)
      refine_cell (pick_point (i), {T}, 0, NULL);
    for (int i = 0; i < npick; i++)
      coarsen_cell (pick_point (i), {T});
    break;
  case 9: update_cache_f(); break;
  case 10: run (8), run (9); break;
  }
}

void gpu_wait (void) {} // nothing to wait for
#endif // CPU

static double seconds (int op, int n)
{
  gpu_wait();
  timer t = timer_start();
  for (int i = 0; i < n; i++)
    run (op);
  gpu_wait();
  return timer_elapsed (t);
}

int main (int argc, char * argv[])
{
  if (argc < 2) {
    for (int op = 0; op < NOP; op++)
      printf ("%s ", names[op]);
    printf ("\n");
    return 0;
  }
  int maxlevel = atoi (argv[1]);
  L0 = 8.;
  origin (-L0/2., -L0/2., -L0/2.);
  init_grid (8);
  refine (level < maxlevel && sqrt (sq(x) + sq(y) + sq(z)) <
	  2.5*(1 << (maxlevel - level - 1)));
  sol[right] = dirichlet (0.);  sol[left] = dirichlet (0.);
  sol[top] = dirichlet (0.);    sol[bottom] = dirichlet (0.);
  sol[front] = dirichlet (0.);  sol[back] = dirichlet (0.);
  foreach() {
    double r2 = sq(x) + sq(y) + sq(z);
    T[] = exp (- r2/0.25);
    rhs[] = (4.*r2/sq(0.25) - 2.*dimension/0.25)*T[], sol[] = 0.;
  }
  boundary ({T});
  dt = 0.5*sq(L0/(1 << maxlevel))/(2.*dimension);

  TreeIds t = {0};
  TreeLinks h = {0};
  tree_ids_update (&t);
  tree_links_update (&h, &t);
  picks = (Pick *) malloc (h.nleaves*sizeof (Pick));
  for (int e = h.leafstart[maxlevel - 1]; e < h.leafstart[maxlevel]; e += 8) {
    Pick * c = &picks[npick++];
    c->level = maxlevel - 1;
    for (int a = 0; a < dimension; a++)
      c->x[a] = tree_x (&h, h.leaves[e], a);
  }
#if BENCH_GPU
  our = our_new (0, 0);
  int s = our_scalar (our);
  our_data (our, s)[our_next (our, -1)] = 0.;
  for (int i = 0; i < h.nactive; i++) { // by level
    int id = h.active[i], x[dimension];
    for (int a = 0; a < dimension; a++)
      x[a] = tree_x (&h, id, a);
    if (tree_is_refined (h.flags[id]))
      our_refine (our, our_get (our, tree_level (&h, id), x));
  }
  our_update (our), our_commit (our);
  assert (our_links (our)->nleaves == h.nleaves);
  for (int i = 0; i < npick; i++)
    picks[i].id = our_get (our, picks[i].level, picks[i].x);
  for (int b = 0; b < 6; b++)
    bc[b] = tree_neumann (0.), bcsol[b] = tree_dirichlet (0.);
  gpu_links_upload (&d, &h);
  dT = gpu_field_new (d.max), dlap = gpu_field_new (d.max);
  dg = gpu_face_new (d.max);
  gpu_field_upload (dT, tree_field_get (&t, T), t.n);
  dsol = gpu_field_new (d.max), dzero = gpu_field_new (d.max);
  drhs = gpu_field_new (d.max);
  gpu_field_upload (drhs, tree_field_get (&t, rhs), t.n);
#endif

  printf ("%d %d", h.nleaves, h.n);
  for (int op = 0; op < NOP; op++) {
    double best = seconds (op, 1); // the first one also loads the kernel
    if (best < 1.) { // slower ones are timed only once
      int n = 0.05/max (seconds (op, 1), 1e-6);
      n = max (1, min (n, 1000));
      for (int r = 0; r < 6; r++)
	best = min (best, seconds (op, n)/n);
    }
    printf (" %.4f", 1e3*best);
  }
#if BENCH_GPU
  printf (" %.0f", gpu_arithmetic());
#endif
  printf ("\n");
  return 0;
}
