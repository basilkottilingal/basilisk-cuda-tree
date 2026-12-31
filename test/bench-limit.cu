/**
# How large can the mesh be?

A sphere grows at a given level, and the mesh follows it, until the memory of
the card is nearly full. The pool gets its final size at once: when it doubles,
the old and the new arrays are both in memory.

usage: bench-limit LEVEL MAXCELLS (in millions) [MARGIN (in MB, left free)]

In a temporary folder, with D the folder of tree.c:

  gcc -std=c99 -O2 -fopenmp -Ddimension=3 -c $D/{nano-vdb,family-pool,tree}.c
  nvcc -arch=sm_86 -O2 -Ddimension=3 -I$D $D/test/bench-limit.cu *.o -lgomp \
    -o bench-limit

If the memory of the CPU runs out the graphics driver can hang, so limit it.
9 GB is for a computer with 16 GB:

  systemd-run --user --scope -p MemoryMax=9G -p MemorySwapMax=0 \
    ./bench-limit 11 36 150

36 million cells is the most for 6 GB on the card. */

#include "tree-gpu.cu"
#include "renumber-cuda.h"

static const double L0 = 8.;

struct Sphere {
  Real * s; Real radius, width;
  __device__ void operator() (const Point & p) const
  {
    Real r = 0;
    for (int d = 0; d < dimension; d++) {
      Real x = - Real (L0)/2 + (p.index (d) - GHOSTS + Real (0.5))*p.Delta;
      r += x*x;
    }
    s [p.id] = (1 - tanh ((sqrt (r) - radius)/width))/2;
  }
};

static double free_mb (void)
{
  size_t a, b;
  CUDA (cudaMemGetInfo (&a, &b));
  return a/1e6;
}

static double host_mb (void)
{
  FILE * fp = fopen ("/proc/self/status", "r");
  char line [200];
  double kb = 0;
  while (fgets (line, sizeof (line), fp))
    sscanf (line, "VmRSS: %lf", &kb);
  fclose (fp);
  return kb*1024/1e6;
}

/* the arrays of the card against those of the CPU, for the ids in use */
template <typename T> static long differ (const T * d, const T * h, int n,
                                          const uint8_t * flags)
{
  std::vector<T> a (n);
  CUDA (cudaMemcpy (a.data (), d, n*sizeof (T), cudaMemcpyDeviceToHost));
  long bad = 0;
  for (int i = 0; i < n; i++)
    bad += (!flags || flags [i]) && a [i] != h [i];
  return bad;
}

int main (int argc, char * argv [])
{
  int level = atoi (argv [1]);
  double maxcells = atof (argv [2])*1e6;
  double margin = argc > 3 ? atof (argv [3]) : 500;
  double Delta = L0/(1 << level), before = free_mb ();
  Tree * t = tree_new (3, 0);
  family_reserve (t->pool, maxcells/TREE_NCHILDREN + 1);
  TreeLinks d = {};
  gpu_links_upload (&d, &t->links);
  TreeField a = tree_field_new (&d), b = tree_field_new (&d);
  for (int i = 0; i < 2*dimension; i++)
    b.bc [i] = tree_dirichlet (0);
  Sphere sphere = { a.s, 0, 0 };
  auto adapt = [&] (int maxlevel, double radius, AdaptTimes * times) {
    sphere.s = a.s, sphere.radius = radius;
    sphere.width = 2*L0/(1 << maxlevel);
    foreach_leaf (&d, L0, sphere);
    return adapt_wavelet (t, &d, {&a}, {1e-2}, maxlevel, 1, {&a, &b}, L0,
                          times);
  };
  double cells = 24;                                /* radius, in fine cells */
  for (int l = 4; l <= level; l++)
    for (int i = 0; i < 3; i++)
      adapt (l, cells*Delta, NULL);

  printf ("level %d, room for %.1f million ids\n"
          "  radius  leaves     ids  card (MB)  CPU (MB)   adapt    mesh   "
          "links   lists  laplacian  poisson (ms)\n", level,
          family_max (t->pool)*8/1e6);
  double last = family_ids (t->pool), next = 0;
  for (int step = 0;; step++) {
    double n = family_ids (t->pool);
    /* the lists need more room when the mesh grows, and Poisson three fields */
    bool full = n + 3*(n - last) > maxcells ||
      free_mb () < margin + 3*8.*d.max/1e6;
    if (n > next || full) {
      AdaptTimes m = {};
      AdaptTimer total (true);
      double ms = 0, lap = 0, poisson = 0;
      cells += 0.5;
      adapt (level, cells*Delta, &m);
      total.step (&ms);
      AdaptTimer timer (true);
      for (int i = 0; i < 5; i++)
        gpu_laplacian (&d, a.s, b.s, L0);
      timer.step (&lap);
      TreeField r = tree_field_new (&d);
      AdaptTimer solve (true);
      int it = gpu_poisson (&d, r.s, b.s, b.bc, 0., 1e-3, 4, L0).i;
      solve.step (&poisson);
      printf ("  %6.3f %7.2fM %6.2fM %10.0f %9.0f %7.1f %7.1f %7.1f %7.1f "
              "%10.2f %8.0f (%d)\n", cells*Delta, d.nleaves/1e6, d.n/1e6,
              before - free_mb (), host_mb (), ms, m.mesh, m.links, m.lists,
              lap/5, poisson, it);
      fflush (stdout);
      tree_field_free (&r);
      next = n*1.6;
    }
    if (full || cells*Delta > 0.45*L0) {
      printf ("  stops: %s\n", n + 3*(n - last) > maxcells ?
              "the pool is full" : full ? "the card is nearly full" :
              "the sphere is as large as the box");
      break;
    }
    last = n, cells += 2;
    adapt (level, cells*Delta, NULL);
  }

  AdaptTimer timer (true);
  double ms = 0;
  gpu_renumber (t, &d, {&a, &b});
  timer.step (&ms);
  printf ("  gpu_renumber: %.0f ms\n", ms);
  adapt (level, (cells + 1)*Delta, NULL);
  printf ("  memory: %.0f bytes per id on the card, %.0f in use\n",
          (before - free_mb ())*1e6/d.max, (before - free_mb ())*1e6/d.n);

  /* is it still the same mesh on both sides? */
  tree_update (t);
  const TreeLinks * h = &t->links;
  long bad = d.n != h->n || d.nleaves != h->nleaves || d.nhalo != h->nhalo;
  if (!bad) {
    bad += differ (d.flags, h->flags, h->n, NULL);
    bad += differ (d.leaves, h->leaves, h->nleaves, NULL);
    bad += differ (d.halo, h->halo, h->nhalo, NULL);
    bad += differ (d.child, h->child, h->n, h->flags);
    std::vector<uint8_t> used;                  /* one for each family */
    for (int id = 0; id < h->n; id += TREE_NCHILDREN)
      used.push_back (h->flags [id]);
    bad += differ (d.parent, h->parent, h->n/TREE_NCHILDREN, used.data ());
    bad += differ (d.level, h->level, h->n/TREE_NCHILDREN, used.data ());
    for (int i = 0; i < TREE_NGROUPS; i++)
      bad += differ (d.group [i], h->group [i], h->n/TREE_NCHILDREN,
                     used.data ());
  }
  long errors = d.n < 3e6 ? tree_errors (t) : -1;
  int deepest = 0;
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    if (h->leafstart [l + 1] > h->leafstart [l])
      deepest = l;
  printf ("  finest leaves: level %d; card against CPU: %ld differences; "
          "tree_errors: %ld%s\n", deepest, bad, errors,
          errors < 0 ? " (not run)" : "");
  tree_field_free (&a), tree_field_free (&b);
  gpu_links_free (&d);
  adapt_free ();
  tree_free (t);
  return bad > 0 || errors > 0;
}
