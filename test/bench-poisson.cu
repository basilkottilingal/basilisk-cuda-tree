/**
# Multigrid in single, double and mixed precision: time and memory

See bench-poisson.sh, which compiles this file twice. In single precision it
runs poisson-cuda.h and poisson-mixed-cuda.h; in double precision, only poisson-cuda.h:
poisson-mixed-cuda.h is the same in both.

The mesh is refined around the centre, as in bench.c. We choose the solution, a
Gaussian, and the right-hand side is its Laplacian *on this mesh*, computed in
double: the exact solution of the discrete problem is thus known. Both programs
use the same right-hand side: the first one writes it in FILE, the other one
reads it.

usage: bench-poisson LEVEL FILE

Each line of the results: name, then a value for each solver (poisson-cuda.h, and
poisson-mixed-cuda.h in single precision). */

#include <cuda_runtime.h>
#include <map>
#include <string>
#include <algorithm>

/* counts the memory of the card, in bytes, exactly */
static std::map<void *, size_t> blocks;
static size_t used = 0, most = 0;

template <typename T> static cudaError_t counted_malloc (T ** p, size_t n)
{
  cudaError_t e = cudaMalloc ((void **) p, n);
  if (e == cudaSuccess)
    blocks [*p] = n, used += n, most = std::max (most, used);
  return e;
}

static cudaError_t counted_free (void * p)
{
  if (p)
    used -= blocks [p], blocks.erase (p);
  return cudaFree (p);
}

#define cudaMalloc counted_malloc
#define cudaFree counted_free
#include "tree-gpu.cu"
#include "adapt-cuda.h"                                          /* AdaptTimer */

static const double L0 = 8., S0 = 0.25;
static const int NRELAX = 4;

static TreeLinks d = {};
static TreeBC bc [2*dimension];
static Real * a, * b, * zero;
static double * am, * bm;                 /* for poisson-mixed-cuda.h */
static std::vector<double> exact;
static int depth;

static double radius2 (const Tree * t, int id)
{
  double r2 = 0, Delta = L0/(1 << tree_level (&t->links, id));
  for (int i = 0; i < dimension; i++) {
    double x = - L0/2 + (tree_x (&t->links, id, i) - GHOSTS + 0.5)*Delta;
    r2 += x*x;
  }
  return r2;
}

static Tree * mesh (int level)
{
  Tree * t = tree_new (3, 0);
  for (int l = 3; l < level; l++) {
    tree_update (t);
    std::vector<int> list;
    tree_foreach_level (t, l, id)
      if ((t->links.flags [id] & TREE_NODE_LEAF) &&
          sqrt (radius2 (t, id)) < 1.25*(1 << (level - l - 1)))
        list.push_back (id);
    for (int id : list)
      tree_refine (t, id);
  }
  tree_commit (t);
  tree_renumber (t, NULL);
  tree_update (t);
  return t;
}

/* the time of f(), in ms: the median of several runs */
template <class F> static double time_of (F f)
{
  std::vector<double> ms;
  f ();
  for (int r = 0; r < 9; r++) {
    AdaptTimer timer (true);
    double t = 0;
    f ();
    timer.step (&t);
    ms.push_back (t);
  }
  std::sort (ms.begin (), ms.end ());
  return ms [ms.size ()/2];
}

/* The parts of a cycle, one kind at a time on all the levels. T is the type of
   the correction */
struct Profile { double part [7]; };
static const char * parts [] = { "residual", "restriction", "boundary", "relax",
                                 "bilinear", "add", "cycle" };

template <typename T, class Residual, class RelaxLevel, class BilinearLevel,
          class AddLeaves, class Cycle>
static Profile profile (T * da, T * res, const TreeBC * h, Residual residual,
                        RelaxLevel relax, BilinearLevel bilinear, AddLeaves add,
                        Cycle cycle)
{
  Profile p;
  p.part [0] = time_of (residual);
  p.part [1] = time_of ([&] { restriction_all (&d, res); });
  p.part [2] = time_of ([&] {
    for (int l = 1; l <= depth; l++) {
      if (l > 1)
        boundary_level (&d, da, h, L0, l - 1);
      for (int i = 0; i < NRELAX; i++)
        boundary_level (&d, da, h, L0, l);
    }
  });
  p.part [3] = time_of ([&] {
    for (int l = 1; l <= depth; l++)
      for (int i = 0; i < NRELAX; i++)
        relax (l);
  });
  p.part [4] = time_of ([&] {
    for (int l = 2; l <= depth; l++)
      bilinear (l);
  });
  p.part [5] = time_of (add);
  p.part [6] = time_of (cycle);
  return p;
}

/* solver 0 is poisson-cuda.h, 1 is poisson-mixed-cuda.h */
static TreeMgStats solve (int solver, double tolerance)
{
  return solver ? gpu_poisson_mixed (&d, am, bm, bc, 0, tolerance, NRELAX, L0) :
    gpu_poisson (&d, a, b, bc, 0, tolerance, NRELAX, L0);
}

static void from_zero (int solver)
{
  if (solver)
    CUDA (cudaMemset (am, 0, d.n*sizeof (double)));
  else
    gpu_field_copy (a, zero, d.n);
}

static double error (const Tree * t, int solver)
{
  std::vector<double> h (d.n);
  double e = 0;
  if (solver)
    gpu_double_download (h.data (), am, d.n);
  else {
    std::vector<Real> r (d.n);
    gpu_field_download (r.data (), a, d.n);
    h.assign (r.begin (), r.end ());
  }
  tree_foreach_leaf (t, id)
    e = std::max (e, fabs (h [id] - exact [id]));
  return e;
}

int main (int argc, char * argv [])
{
  const bool is_double = sizeof (Real) == 8;
  Tree * t = mesh (atoi (argv [1]));
  gpu_links_upload (&d, &t->links);
  size_t links = used;
  depth = tree_depth (&d);
  a = gpu_field_new (d.max), b = gpu_field_new (d.max);
  size_t fields = used - links, fieldsm = 0;
  if (!is_double) {
    am = gpu_double_new (d.max), bm = gpu_double_new (d.max);
    fieldsm = used - links - fields;
  }
  zero = gpu_field_new (d.max);
  for (int i = 0; i < 2*dimension; i++)
    bc [i] = tree_dirichlet (0);

  exact.assign (d.n, 0);
  tree_foreach_leaf (t, id)
    exact [id] = exp (- radius2 (t, id)/S0);
  std::vector<double> rhs (d.n);
  std::vector<Real> h (exact.begin (), exact.end ());
  if (is_double) {
    gpu_field_upload (a, h.data (), d.n);
    Poisson p = { bc, 0, L0, gpu_face_new (d.max) };
    residual (&d, a, zero, b, &p);                              /* -L(a) */
    gpu_face_free (&p.g);
    gpu_field_download (h.data (), b, d.n);
    tree_foreach_leaf (t, id)
      rhs [id] = - (double) h [id];
    FILE * fp = fopen (argv [2], "wb");
    if (!fp || fwrite (rhs.data (), sizeof (double), d.n, fp) != (size_t) d.n)
      return 1;
    fclose (fp);
  }
  else {
    FILE * fp = fopen (argv [2], "rb");
    if (!fp || fread (rhs.data (), sizeof (double), d.n, fp) != (size_t) d.n)
      return 1;
    fclose (fp);
    gpu_double_upload (bm, rhs.data (), d.n);
  }
  for (int id = 0; id < d.n; id++)
    h [id] = rhs [id];
  gpu_field_upload (b, h.data (), d.n);
  printf ("leaves %d\ncells %d\n", d.nleaves, d.n);

  /* memory */
  int nsolver = is_double ? 1 : 2;
  size_t work [2];
  for (int s = 0; s < nsolver; s++) {
    size_t before = used;
    most = used;
    from_zero (s);
    solve (s, 1e30);                                      /* only one cycle */
    work [s] = most - before;
    if (used != before)
      return fprintf (stderr, "bench-poisson: memory leak\n"), 1;
  }
  auto row = [&] (const char * name, double x, double y, const char * format) {
    printf ("%s ", name), printf (format, x);
    if (!is_double)
      printf (" "), printf (format, y);
    printf ("\n");
  };
  row ("mem:mesh", links/1e6, links/1e6, "%.1f");
  row ("mem:a,b", fields/1e6, fieldsm/1e6, "%.1f");
  row ("mem:solver", work [0]/1e6, work [1]/1e6, "%.1f");
  row ("mem:solver/cell", work [0]/(double) d.max, work [1]/(double) d.max,
       "%.0f");

  /* the parts of one iteration */
  Profile q [2];
  {
    Poisson p = { bc, 0, L0, gpu_face_new (d.max) };
    Real * da = gpu_field_new (d.max), * res = gpu_field_new (d.max);
    q [0] = profile (da, res, bc,
      [&] { residual (&d, a, b, res, &p); },
      [&] (int l) { relax (&d, da, res, l, &p); },
      [&] (int l) { foreach_level (&d, l, L0, Bilinear { da }); },
      [&] { foreach_leaf (&d, L0, Add { a, da }); },
      [&] { mg_cycle (&d, a, res, da, bc, relax, &p, NRELAX, 1, depth, L0); });
    gpu_field_free (da), gpu_field_free (res), gpu_face_free (&p.g);
  }
  if (!is_double) {
    TreePoisson constant = mixed_constant (bc, 0);
    MixedSolver m = mixed_new (&d, &constant, L0);
    Coefficients<float> k = coefficients<float> (&constant);
    q [1] = profile (m.da, m.res, bc,
      [&] { mixed_residual (&d, am, bm, &m); },
      [&] (int l) {
        for (int parity = 0; parity < 2; parity++)
          foreach_level_or_leaf<float> (&d, l, L0,
                                        MixedRelax { m.da, m.res, k, parity });
      },
      [&] (int l) { foreach_level<float> (&d, l, L0, MixedBilinear { m.da }); },
      [&] { foreach_leaf<float> (&d, L0, MixedAdd { am, m.da }); },
      [&] { mixed_cycle (&d, am, &m, NRELAX, 1, depth); });
    mixed_free (&m);
  }
  for (int i = 0; i < 7; i++)
    row ((std::string ("ms:") + parts [i]).c_str (), q [0].part [i],
         q [1].part [i], "%.3f");
  row ("ms:iteration", q [0].part [0] + q [0].part [6],
       q [1].part [0] + q [1].part [6], "%.3f");

  /* convergence: one iteration at each call, always with NRELAX */
  double res [2][15] = {}, lowest [2] = {1e30, 1e30}, err [2] = {0, 0};
  for (int s = 0; s < nsolver; s++) {
    from_zero (s);
    for (int i = 0; i < 15; i++) {
      TreeMgStats m = solve (s, 1e30);
      res [s][i] = m.resa;
      lowest [s] = std::min (lowest [s], m.resa);
    }
    err [s] = error (t, s);
  }
  for (int i = 0; i < 15; i++)
    row (("res:" + std::to_string (i + 1)).c_str (), res [0][i], res [1][i],
         "%.1e");
  row ("error", err [0], err [1], "%.1e");

  /* whole solutions, from zero, if the solver can go so low */
  for (double tolerance : {1e-2, 1e-3, 1e-6, 1e-9}) {
    double ms [2] = {-1, -1}, n [2] = {-1, -1};
    for (int s = 0; s < nsolver; s++)
      if (lowest [s] < tolerance) {
        ms [s] = time_of ([&] {
          from_zero (s);
          n [s] = solve (s, tolerance).i;
        });
      }
    char name [40];
    snprintf (name, sizeof (name), "solve:%g", tolerance);
    row (name, ms [0], ms [1], "%.2f");
    snprintf (name, sizeof (name), "iterations:%g", tolerance);
    row (name, n [0], n [1], "%.0f");
  }

  gpu_field_free (a), gpu_field_free (b), gpu_field_free (zero);
  gpu_double_free (am), gpu_double_free (bm);
  gpu_links_free (&d);
  tree_free (t);
  return 0;
}
