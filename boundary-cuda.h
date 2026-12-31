/**
# Restriction, prolongation and boundary conditions on the GPU

Computes all the cells which are not leaves from the leaves, with the
[lists of cells to write](tree-links.h). To be included by tree-gpu.cu.

Each kernel does one level: one thread for each cell to write. A kernel never
reads a cell which it also writes, so the order of the threads does not matter:

* restriction writes level l and reads l + 1,
* prolongation writes level l and reads l - 1,
* boundary writes ghost cells and reads cells inside the domain.

T is the type of the field: Real, or float and double in poisson-mixed-cuda.h. */

#ifndef _BOUNDARY_CUDA_H_
#define _BOUNDARY_CUDA_H_

#include "gpu-common-cuda.h"
#include "tree-links.h"

/**
A refined cell is the average of its children. */

template <typename T>
__global__ void restriction (TreeLinks t, int start, int n, T * p)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int id = t.refined [start + i], first = t.child [id];
    T sum = 0;
    for (int c = 0; c < TREE_NCHILDREN; c++)
      sum += p [first + c];
    p [id] = sum/TREE_NCHILDREN;
  }
}

/**
Bilinear interpolation from the parent (w = 0) and its neighbours. Along each
axis the weight is 3/4 on the side of the parent, 1/4 on the other. */

template <typename T>
__global__ void prolongation (TreeLinks t, int start, int n, T * p)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int id = t.halo [start + i], parent = tree_parent (&t, id), o [dimension];
    for (int d = 0; d < dimension; d++)
      o [d] = tree_half (id, d) ? 1 : -1;       /* which half of the parent */
    T sum = 0;
    for (int w = 0; w < TREE_NCHILDREN; w++) {
      T weight = 1;
      for (int d = 0; d < dimension; d++)
        weight *= w & (1 << d) ? T (0.25) : T (0.75);
      sum += weight*p [tree_offset (&t, parent, o, w)];
    }
    p [id] = sum;
  }
}

/**
The sum of the conditions on the sides which are crossed, minus the source
once for each side after the first one: see tree-links.h. */

template <typename T>
struct BoundaryConditions { struct { T a, b, c; } side [2*dimension]; };

template <typename T>
__global__ void ghosts (TreeLinks t, int start, int n, T * p,
                        BoundaryConditions<T> bc, T Delta)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int e = start + i, crossed = t.ghost_side [e];
    T s = p [t.ghost_source [e]], sum = s;
    for (int b = 0; b < 2*dimension; b++)
      if (crossed & (1 << b))
        sum += bc.side [b].a*s + bc.side [b].b + bc.side [b].c*Delta - s;
    p [t.ghost_target [e]] = sum;
  }
}

/**
Homogeneous conditions of any kind: the ghost value is the value inside times a
factor, which can be different for each ghost cell. */

template <typename T>
__global__ void ghosts_factor (TreeLinks t, int start, int n, T * p,
                               const Real * factor)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int e = start + i, ghost = t.ghost_target [e];
    p [ghost] = (T) factor [ghost]*p [t.ghost_source [e]];
  }
}

/**
## One level

Levels without cells to write are skipped: a launch with zero blocks is an
error. */

template <typename T>
static void restriction_level (const TreeLinks * d, T * p, int l)
{
  int start = d->refinedstart [l], n = d->refinedstart [l + 1] - start;
  if (n > 0)
    restriction<<<BLOCKS (n), THREADS>>> (*d, start, n, p);
  CUDA (cudaGetLastError());
}

template <typename T>
static void prolongation_level (const TreeLinks * d, T * p, int l)
{
  int start = d->halostart [l], n = d->halostart [l + 1] - start;
  if (n > 0)
    prolongation<<<BLOCKS (n), THREADS>>> (*d, start, n, p);
  CUDA (cudaGetLastError());
}

template <typename T>
static void ghosts_level (const TreeLinks * d, T * p, const TreeBC * bc,
                          double L0, int l)
{
  int start = d->ghoststart [l], n = d->ghoststart [l + 1] - start;
  if (n > 0) {
    BoundaryConditions<T> c;
    for (int b = 0; b < 2*dimension; b++)
      c.side [b] = { (T) bc [b].a, (T) bc [b].b, (T) bc [b].c };
    ghosts<<<BLOCKS (n), THREADS>>> (*d, start, n, p, c,
                                     (T) (L0/(1 << l)));
  }
  CUDA (cudaGetLastError());
}

template <typename T>
static void ghosts_level (const TreeLinks * d, T * p, const Real * factor,
                          double, int l)
{
  int start = d->ghoststart [l], n = d->ghoststart [l + 1] - start;
  if (n > 0)
    ghosts_factor<<<BLOCKS (n), THREADS>>> (*d, start, n, p, factor);
  CUDA (cudaGetLastError());
}

/* BC: const TreeBC *, or const Real * for factors */
template <typename T, class BC>
static void boundary_all (const TreeLinks * d, T * p, const BC * bc, double L0)
{
  for (int l = TREE_MAX_DEPTH; l >= 0; l--)
    restriction_level (d, p, l);
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    prolongation_level (d, p, l);
    ghosts_level (d, p, bc, L0, l);
  }
}

/**
## Functions called from C */

void gpu_restriction_level (const TreeLinks * d, Real * p, int l)
{
  restriction_level (d, p, l);
}

void gpu_prolongation_level (const TreeLinks * d, Real * p, int l)
{
  prolongation_level (d, p, l);
}

void gpu_ghosts_level (const TreeLinks * d, Real * p, const TreeBC * bc,
                       double L0, int l)
{
  ghosts_level (d, p, bc, L0, l);
}

void gpu_boundary (const TreeLinks * d, Real * p, const TreeBC * bc, double L0)
{
  boundary_all (d, p, bc, L0);
}

#endif
