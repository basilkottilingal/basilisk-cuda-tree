/**
# Are the sources of the prolongation worth storing?

Three kernels which fill the halo cells, with the same mesh and the same values:

  stored     reads them from 2^d arrays, as the driver did before
  by cell    one thread for each halo cell, which finds them with the links:
             prolongation() of boundary-cuda.h
  by family  one thread for each halo family: reads the 3^d cells around the
             parent once, then does all the children

They must give the same bits: this is checked first, and a difference is an
error. Then each one is timed

  alone       all the levels, one after the other
  boundary    in the whole gpu_boundary(), with the restriction and the ghost cells

on a mesh which is refined around a sphere, after some adaptations ("aged"), and
again with new ids ("new").

usage: bench-prolongation DEPTH RADIUS STEPS     (the size of the box is 8)

In a temporary folder, with D the folder of tree.c:

  gcc -std=c99 -O2 -fopenmp -Ddimension=3 -c $D/{nano-vdb,family-pool,tree}.c
  nvcc -arch=sm_86 -O2 -Ddimension=3 -I$D $D/test/bench-prolongation.cu *.o \
    -lgomp -o bench-prolongation */

#include <algorithm>
#include <vector>
#include "tree-gpu.cu"
#include "renumber-cuda.h"

static const double L0 = 8.;

/* -1 or 1: which half of its parent */
#define HALF(c, d) ((c) >> (dimension - 1 - (d)) & 1 ? 1 : -1)

__device__ static __forceinline__ Real weight (int w)
{
  Real a = 1;
  for (int d = 0; d < dimension; d++)
    a *= w & (1 << d) ? Real (0.25) : Real (0.75);
  return a;
}

/**
## The other kernels

The sources of all the halo cells: source w of halo cell i is at w*nhalo + i. */

__global__ void find_sources (TreeLinks t, int * source)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < t.nhalo) {
    int id = t.halo [i], o [dimension];
    for (int d = 0; d < dimension; d++)
      o [d] = HALF (id, d);
    for (int w = 0; w < TREE_NCHILDREN; w++)
      source [w*t.nhalo + i] = tree_offset (&t, tree_parent (&t, id), o, w);
  }
}

__global__ void stored (const int * target, const int * source, int nhalo,
                        int n, Real * p)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    Real sum = 0;
    for (int w = 0; w < TREE_NCHILDREN; w++)
      sum += weight (w)*p [source [w*nhalo + i]];
    p [target [i]] = sum;
  }
}

/* target has complete families, so only its first cell is read */
__global__ void by_family (TreeLinks t, const int * target, int n, Real * p)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int first = target [i << dimension], parent = tree_parent (&t, first);
    Real box [TREE_NGROUPS];
    for (int k = 0; k < TREE_NGROUPS; k++)
#if dimension == 2
      box [k] = p [tree_neighbor (&t, parent, k/3 - 1, k % 3 - 1)];
#else
      box [k] = p [tree_neighbor (&t, parent, k/9 - 1, k/3 % 3 - 1, k % 3 - 1)];
#endif
    for (int c = 0; c < TREE_NCHILDREN; c++) {
      Real sum = 0;
      for (int w = 0; w < TREE_NCHILDREN; w++) {
        int k = 0;
        for (int d = 0; d < dimension; d++)
          k = 3*k + 1 + (w & (1 << d) ? HALF (c, d) : 0);
        sum += weight (w)*box [k];
      }
      p [first + c] = sum;
    }
  }
}

enum { STORED, BY_CELL, BY_FAMILY, NWAY };
static const char * names [NWAY] = { "stored", "by cell", "by family" };

static int * sources, maxsources;

static void prolongation_way (int way, const TreeLinks * d, Real * p, int l)
{
  int start = d->halostart [l], n = d->halostart [l + 1] - start;
  int * target = d->halo + start;
  if (n == 0)
    return;
  if (way == STORED)
    stored<<<BLOCKS (n), THREADS>>> (target, sources + start, d->nhalo, n, p);
  else if (way == BY_CELL)
    prolongation<<<BLOCKS (n), THREADS>>> (*d, start, n, p);
  else {
    n >>= dimension;
    by_family<<<BLOCKS (n), THREADS>>> (*d, target, n, p);
  }
  CUDA (cudaGetLastError ());
}

static void all_levels (int way, const TreeLinks * d, Real * p)
{
  for (int l = 1; l <= TREE_MAX_DEPTH; l++)
    prolongation_way (way, d, p, l);
}

/* as gpu_boundary() */
static void boundary_way (int way, const TreeLinks * d, Real * p,
                          const TreeBC * bc)
{
  for (int l = TREE_MAX_DEPTH; l >= 0; l--)
    restriction_level (d, p, l);
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    prolongation_way (way, d, p, l);
    ghosts_level (d, p, bc, L0, l);
  }
}

/**
## Checks */

template <typename T> static std::vector<T> download (const T * p, int n)
{
  std::vector<T> h (n);
  CUDA (cudaMemcpy (h.data (), p, n*sizeof (T), cudaMemcpyDeviceToHost));
  return h;
}

/* The values must be those of gpu_boundary(), to the last bit. The halo cells are
   spoiled before, otherwise a kernel which does nothing would also be right */
static int check (const TreeLinks * d, const TreeField & a)
{
  int errors = 0, n = d->nhalo;
  std::vector<int> halo = download (d->halo, n);
  for (int i = 0; i < n; i++)
    errors += halo [i] != (halo [i] & ~(TREE_NCHILDREN - 1)) + i % TREE_NCHILDREN;
  if (errors)
    printf ("ERROR: %d halo cells are not in complete families\n", errors);
  std::vector<Real> right = download (a.s, d->n), bad = right;
  for (int id : halo)
    bad [id] = 1e10;
  for (int way = 0; way < NWAY; way++) {
    upload (a.s, bad.data (), d->n);
    all_levels (way, d, a.s);
    std::vector<Real> now = download (a.s, d->n);
    int different = 0;
    for (int id : halo)
      different += memcmp (&now [id], &right [id], sizeof (Real)) != 0;
    if (different)
      printf ("ERROR: %s: %d of %d halo cells are different\n", names [way],
              different, n);
    errors += different;
  }
  upload (a.s, right.data (), d->n);
  return errors;
}

/**
## Timing

The kernels take turns, so that a change of the clock of the card is the same for
all. The median is shown, and the best time. */

static void measure (const char * mesh, const TreeLinks * d, const TreeField & a)
{
  const int samples = 41;
  int repeat = std::max (2, (int) (6e7/d->n));
  for (int whole = 0; whole < 2; whole++) {
    std::vector<double> t [NWAY];
    for (int i = - 3; i < samples; i++)                  /* the first: warm-up */
      for (int k = 0; k < NWAY; k++) {
        int way = (k + i + 3) % NWAY;
        double ms = 0;
        AdaptTimer timer (true);
        for (int j = 0; j < repeat; j++)
          if (whole)
            boundary_way (way, d, a.s, a.bc);
          else
            all_levels (way, d, a.s);
        timer.step (&ms);
        if (i >= 0)
          t [way].push_back (ms/repeat);
      }
    printf ("  %-5s %-9s", mesh, whole ? "boundary" : "alone");
    double reference = 0;
    for (int way = 0; way < NWAY; way++) {
      std::sort (t [way].begin (), t [way].end ());
      double median = t [way][samples/2];
      if (way == STORED)
        reference = median;
      printf ("  %8.4f (%8.4f) x%.2f", median, t [way][0], median/reference);
    }
    printf ("\n");
  }
  fflush (stdout);
}

struct Sphere {
  Real * s; Real x0, radius, width;
  __device__ void operator() (const Point & p) const
  {
    Real r = 0;
    for (int d = 0; d < dimension; d++) {
      Real x = - Real (L0)/2 + (p.index (d) - GHOSTS + Real (0.5))*p.Delta;
      if (d == 0)
        x -= x0;
      r += x*x;
    }
    s [p.id] = (1 - tanh ((sqrt (r) - radius)/width))/2;
  }
};

int main (int argc, char * argv [])
{
  int depth = argc > 1 ? atoi (argv [1]) : 7;
  double radius = argc > 2 ? atof (argv [2]) : 2.;
  int steps = argc > 3 ? atoi (argv [3]) : 40, errors = 0;
  Tree * t = tree_new (3, 0);
  TreeLinks d = {};
  gpu_links_upload (&d, &t->links);
  TreeField a = tree_field_new (&d);
  for (int i = 0; i < 2*dimension; i++)
    a.bc [i] = tree_dirichlet (1e-3*i);   /* all different, but no refinement */
  Sphere sphere = { a.s, 0, Real (radius), 0 };
  auto adapt = [&] (int maxlevel) {
    sphere.s = a.s, sphere.width = 2*L0/(1 << maxlevel);
    foreach_leaf (&d, L0, sphere);
    adapt_wavelet (t, &d, {&a}, {1e-2}, maxlevel, 1, {&a}, L0);
  };
  for (int l = 4; l <= depth; l++)
    for (int i = 0; i < 3; i++)
      adapt (l);
  for (int i = 0, dir = 1; i < steps; i++) {           /* it stays in the box */
    if (dir*sphere.x0 > 0.5)
      dir = - dir;
    sphere.x0 += dir*L0/(1 << depth);
    adapt (depth);
  }
  double MB = 1e-6*d.nhalo*sizeof (int);
  printf ("%dD, %s, depth %d: %d leaves, %d cells, %d halo cells (%.0f%%)\n",
          dimension, sizeof (Real) == 4 ? "float" : "double", depth, d.nleaves,
          d.nactive + d.nhalo + d.nghost, d.nhalo,
          100.*d.nhalo/(d.nactive + d.nhalo + d.nghost));
  printf ("  sources: %.1f MB, targets: %.1f MB, one target per family: %.1f "
          "MB\n", MB*TREE_NCHILDREN, MB, MB/TREE_NCHILDREN);
  printf ("  median (best) in ms%4s", "");
  for (int way = 0; way < NWAY; way++)
    printf ("%-27s", names [way]);
  printf ("\n");
  for (int renumbered = 0; renumbered < 2; renumbered++) {
    if (renumbered)
      gpu_renumber (t, &d, {&a});
    at_least (&sources, &maxsources, d.nhalo*TREE_NCHILDREN);
    find_sources<<<BLOCKS (d.nhalo), THREADS>>> (d, sources);
    CUDA (cudaGetLastError ());
    sphere.s = a.s;
    foreach_leaf (&d, L0, sphere);
    gpu_boundary (&d, a.s, a.bc, L0);
    errors += check (&d, a);
    measure (renumbered ? "new" : "aged", &d, a);
  }
  printf (errors ? "  FAILED\n" : "  the same bits: ok\n");
  CUDA (cudaFree (sources));
  tree_field_free (&a);
  gpu_links_free (&d);
  adapt_free ();
  links_free ();
  tree_free (t);
  return errors != 0;
}
