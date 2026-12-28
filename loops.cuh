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

To be included by tree-gpu.cu, which defines CUDA(), BLOCKS() and THREADS. */

#ifndef _LOOPS_CUH_
#define _LOOPS_CUH_

#include <cmath>
#include "tree-links.h"

/**
What the body knows about its cell. */

struct Point {
  const TreeLinks * t;
  int id, level;
  Real Delta;
  /* neighbours along axis d: a[-1] is a [p.left (0)] */
  __device__ int left  (int d) const { return tree_beside (t, id, d, 0); }
  __device__ int right (int d) const { return tree_beside (t, id, d, 1); }
  /* i, j or k, with the ghost cells */
  __device__ int index (int d) const { return tree_x (t, id, d); }
  /* which half of the parent: child.x is 2*half (0) - 1. Nothing is read */
  __device__ int half (int d) const { return tree_half (id, d); }
};

/**
The cells of a loop: one list of ids and then another one. */

struct CellRange {
  const int * first; int nfirst;
  const int * second; int nsecond;
};

template <class Body>
__global__ void loop (TreeLinks t, CellRange r, Real L0, Body body)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < r.nfirst + r.nsecond) {
    int id = i < r.nfirst ? r.first [i] : r.second [i - r.nfirst];
    int l = tree_level (&t, id);
    Point p = { &t, id, l, L0/(1 << l) };
    body (p);
  }
}

template <class Body>
static void launch (const TreeLinks * d, CellRange r, double L0, Body body)
{
  int n = r.nfirst + r.nsecond;
  if (n > 0)
    loop<<<BLOCKS (n), THREADS>>> (*d, r, (Real) L0, body);
  CUDA (cudaGetLastError());
}

template <class Body>
static void foreach_leaf (const TreeLinks * d, double L0, Body body)
{
  launch (d, CellRange { d->leaves, d->nleaves, NULL, 0 }, L0, body);
}

/* the cells of level l: leaves and refined cells, without halo and ghosts */
template <class Body>
static void foreach_level (const TreeLinks * d, int l, double L0, Body body)
{
  int start = d->activestart [l];
  launch (d, CellRange { d->active + start, d->activestart [l + 1] - start,
                         NULL, 0 }, L0, body);
}

/* the same, and the leaves of the coarser levels: they cover the domain */
template <class Body>
static void foreach_level_or_leaf (const TreeLinks * d, int l, double L0,
                                   Body body)
{
  int start = d->activestart [l];
  launch (d, CellRange { d->active + start, d->activestart [l + 1] - start,
                         d->leaves, d->leafstart [l] }, L0, body);
}

/**
## Reductions over the leaves

Each thread goes through its share of the leaves, always the same ones, so
that the result does not change from run to run. The threads of a block then
combine their values two by two in shared memory. The CPU combines the values
of the blocks. */

#define REDUCE_BLOCKS 64

struct Max {
  __host__ __device__ static Real combine (Real a, Real b)
  { return a > b ? a : b; }
  __device__ static Real value (Real a) { return a < 0 ? -a : a; }
};

struct Sum {
  __host__ __device__ static Real combine (Real a, Real b) { return a + b; }
  __device__ static Real value (Real a) { return a; }
};

template <class Op>
__global__ void reduce_kernel (const int * leaves, int n, const Real * f,
                               Real * out)
{
  __shared__ Real v [THREADS];
  int me = threadIdx.x;
  Real r = 0;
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

template <class Op>
static double reduce (const TreeLinks * d, const Real * f)
{
  Real * out, h [REDUCE_BLOCKS], r = 0;
  CUDA (cudaMalloc (&out, sizeof (h)));
  reduce_kernel<Op><<<REDUCE_BLOCKS, THREADS>>> (d->leaves, d->nleaves, f, out);
  CUDA (cudaMemcpy (h, out, sizeof (h), cudaMemcpyDeviceToHost));
  CUDA (cudaFree (out));
  for (int i = 0; i < REDUCE_BLOCKS; i++)
    r = Op::combine (r, h [i]);
  return r;
}

/* the maximum of |f|, and the sum of f */
static double reduce_max (const TreeLinks * d, const Real * f)
{
  return reduce<Max> (d, f);
}

static double reduce_sum (const TreeLinks * d, const Real * f)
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

void gpu_boundary_level (const TreeLinks * d, Real * p, const TreeBC * bc,
                         double L0, int l)
{
  for (int i = l - 1; i >= 0; i--)
    gpu_restriction_level (d, p, i);
  gpu_ghosts_level (d, p, bc, L0, 0);
  for (int i = 1; i <= l; i++) {
    gpu_prolongation_level (d, p, i);
    gpu_ghosts_level (d, p, bc, L0, i);
  }
}

void gpu_restriction (const TreeLinks * d, Real * p)
{
  for (int l = tree_depth (d) - 1; l >= 0; l--)
    gpu_restriction_level (d, p, l);
}

#endif
