/**
# Loops and reductions on the GPU

This is the part of the grid which solvers written in Basilisk C need. Each
loop of Basilisk has its equivalent, which takes the body of the loop as a
function object:

  foreach()                 foreach_leaf (d, L0, body)
  foreach_level (l)         foreach_level (d, l, L0, body)
  foreach_level_or_leaf (l) foreach_level_or_leaf (d, l, L0, body)
  reduction(max:...)        reduce_max (d, f)
  reduction(+:...)          reduce_sum (d, f)

A body looks like this. It is the only part which depends on the solver: a
modified qcc would write it from the text of the loop.

  struct Add {
    Real * a; const Real * da;                    // what the loop uses
    __device__ void operator() (const Point & p) const {
      a [p.id] += da [p.id];                      // s[] += ds[];
    }
  };

The geometry (Delta) is in Real. foreach_leaf<float> (...), and the same for the
others, gives it in float: the body then takes a PointOf<float>.

To be included by tree-gpu.cu. */

#ifndef _LOOPS_CUDA_H_
#define _LOOPS_CUDA_H_

#include <cmath>
#include "gpu-common-cuda.h"
#include "tree-links.h"

/**
What the body knows about its cell. */

template <typename T> struct PointOf {
  const TreeLinks * t;
  int id, level;
  T Delta;
  /* neighbours along axis d: a[-1] is a [p.left (0)] */
  __device__ int left  (int d) const { return tree_beside (t, id, d, 0); }
  __device__ int right (int d) const { return tree_beside (t, id, d, 1); }
  /* i, j or k, with the ghost cells */
  __device__ int index (int d) const { return tree_x (t, id, d); }
  /* which half of the parent: child.x is 2*half (0) - 1. Nothing is read */
  __device__ int half (int d) const { return tree_half (id, d); }
};

typedef PointOf<Real> Point;

/**
The cells of a loop: one list of ids and then another one. */

struct CellRange {
  const int * first; int nfirst;
  const int * second; int nsecond;
};

template <typename T, class Body>
__global__ void loop (TreeLinks t, CellRange r, T L0, Body body)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < r.nfirst + r.nsecond) {
    int id = i < r.nfirst ? r.first [i] : r.second [i - r.nfirst];
    int l = tree_level (&t, id);
    PointOf<T> p = { &t, id, l, L0/(1 << l) };
    body (p);
  }
}

template <typename T, class Body>
static void launch (const TreeLinks * d, CellRange r, double L0, Body body)
{
  int n = r.nfirst + r.nsecond;
  if (n > 0)
    loop<<<BLOCKS (n), THREADS>>> (*d, r, (T) L0, body);
  CUDA (cudaGetLastError());
}

template <typename T = Real, class Body>
static void foreach_leaf (const TreeLinks * d, double L0, Body body)
{
  launch<T> (d, CellRange { d->leaves, d->nleaves, NULL, 0 }, L0, body);
}

/* the cells of level l: leaves and refined cells, without halo and ghosts */
template <typename T = Real, class Body>
static void foreach_level (const TreeLinks * d, int l, double L0, Body body)
{
  int start = d->activestart [l];
  launch<T> (d, CellRange { d->active + start, d->activestart [l + 1] - start,
                            NULL, 0 }, L0, body);
}

/* the same, and the leaves of the coarser levels: they cover the domain */
template <typename T = Real, class Body>
static void foreach_level_or_leaf (const TreeLinks * d, int l, double L0,
                                   Body body)
{
  int start = d->activestart [l];
  launch<T> (d, CellRange { d->active + start, d->activestart [l + 1] - start,
                            d->leaves, d->leafstart [l] }, L0, body);
}

/**
## Reductions over the leaves

Each thread goes through its share of the leaves, always the same ones, so
that the result does not change from run to run. The threads of a block then
combine their values two by two in shared memory. The CPU combines the values
of the blocks. */

#define REDUCE_BLOCKS 64

/* a != a: NaN must not disappear, or a solver would believe that it converged */
struct Max {
  template <typename T> __host__ __device__ static T combine (T a, T b)
  { return a > b || a != a ? a : b; }
  template <typename T> __device__ static T value (T a)
  { return a < 0 ? -a : a; }
};

struct Sum {
  template <typename T> __host__ __device__ static T combine (T a, T b)
  { return a + b; }
  template <typename T> __device__ static T value (T a) { return a; }
};

template <class Op, typename T>
__global__ void reduce_kernel (const int * leaves, int n, const T * f, T * out)
{
  __shared__ T v [THREADS];
  int me = threadIdx.x;
  T r = 0;
  for (int i = blockIdx.x*THREADS + me; i < n; i += REDUCE_BLOCKS*THREADS)
    r = Op::combine (r, Op::value (f [leaves [i]]));
  v [me] = r;
  for (int half = THREADS/2; half > 0; half /= 2) {
    __syncthreads();          /* all have written before anybody reads */
    if (me < half)
      v [me] = Op::combine (v [me], v [me + half]);
  }
  if (me == 0)
    out [blockIdx.x] = v [0];
}

template <class Op, typename T>
static double reduce (const TreeLinks * d, const T * f)
{
  T * out, h [REDUCE_BLOCKS], r = 0;
  CUDA (cudaMalloc (&out, sizeof (h)));
  reduce_kernel<Op><<<REDUCE_BLOCKS, THREADS>>> (d->leaves, d->nleaves, f, out);
  CUDA (cudaMemcpy (h, out, sizeof (h), cudaMemcpyDeviceToHost));
  CUDA (cudaFree (out));
  for (int i = 0; i < REDUCE_BLOCKS; i++)
    r = Op::combine (r, h [i]);
  return r;
}

/* the maximum of |f|, and the sum of f */
template <typename T>
static double reduce_max (const TreeLinks * d, const T * f)
{
  return reduce<Max> (d, f);
}

template <typename T>
static double reduce_sum (const TreeLinks * d, const T * f)
{
  return reduce<Sum> (d, f);
}

/**
## boundary_level() and restriction()

Fills the cells around and below level l, from the cells of level l and the
leaves which are coarser, as `boundary_level()` in Basilisk. */

static int tree_depth (const TreeLinks * d)
{
  int l = TREE_MAX_DEPTH;
  while (l > 0 && d->activestart [l + 1] == d->activestart [l])
    l--;
  return l;
}

template <typename T, class BC>
static void boundary_level (const TreeLinks * d, T * p, const BC * bc,
                            double L0, int l)
{
  for (int i = l - 1; i >= 0; i--)
    restriction_level (d, p, i);
  ghosts_level (d, p, bc, L0, 0);
  for (int i = 1; i <= l; i++) {
    prolongation_level (d, p, i);
    ghosts_level (d, p, bc, L0, i);
  }
}

template <typename T>
static void restriction_all (const TreeLinks * d, T * p)
{
  for (int l = tree_depth (d) - 1; l >= 0; l--)
    restriction_level (d, p, l);
}

void gpu_boundary_level (const TreeLinks * d, Real * p, const TreeBC * bc,
                         double L0, int l)
{
  boundary_level (d, p, bc, L0, l);
}

void gpu_restriction (const TreeLinks * d, Real * p)
{
  restriction_all (d, p);
}

#endif
