/**
# Restriction, prolongation and boundary conditions on the GPU

Computes all the cells which are not leaves from the leaves, with the
[hyperedges](tree-links.h). To be included by tree-gpu.cu.

Each kernel does one level: one thread per hyperedge. A kernel never reads a
cell which it also writes, so the order of the threads does not matter:

* restriction writes level l and reads l + 1,
* prolongation writes level l and reads l - 1,
* boundary writes ghost cells and reads cells inside the domain.

T is the type of the field: Real, or float and double in poisson-mixed.cuh. */

#ifndef _BOUNDARY_CUH_
#define _BOUNDARY_CUH_

#include "gpu-common.cuh"
#include "tree-links.h"

/**
A refined cell is the average of its children. */

template <typename T>
__global__ void restriction (HyperEdges a, int start, int n, T * p)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int e = start + i, first = a.source [0][e];
    T sum = 0;
    for (int c = 0; c < TREE_NCHILDREN; c++)
      sum += p [first + c];
    p [a.target [e]] = sum/TREE_NCHILDREN;
  }
}

/**
Bilinear interpolation from the parent (w = 0) and its neighbours. Along each
axis the weight is 3/4 on the side of the parent, 1/4 on the other. */

template <typename T>
__global__ void prolongation (HyperEdges a, int start, int n, T * p)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int e = start + i;
    T sum = 0;
    for (int w = 0; w < TREE_NCHILDREN; w++) {
      T weight = 1;
      for (int d = 0; d < dimension; d++)
        weight *= w & (1 << d) ? T (0.25) : T (0.75);
      sum += weight*p [a.source [w][e]];
    }
    p [a.target [e]] = sum;
  }
}

/**
The sum of the conditions on the sides which are crossed, minus the source
once for each side after the first one: see tree-links.h. */

template <typename T>
struct BoundaryConditions { struct { T a, b, c; } side [2*dimension]; };

template <typename T>
__global__ void ghosts (HyperEdges a, int start, int n, T * p,
                        BoundaryConditions<T> bc, T Delta)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int e = start + i, crossed = a.side [e];
    T s = p [a.source [0][e]], sum = s;
    for (int b = 0; b < 2*dimension; b++)
      if (crossed & (1 << b))
        sum += bc.side [b].a*s + bc.side [b].b + bc.side [b].c*Delta - s;
    p [a.target [e]] = sum;
  }
}

/**
Homogeneous conditions of any kind: the ghost value is the value inside times a
factor, which can be different for each ghost cell. */

template <typename T>
__global__ void ghosts_factor (HyperEdges a, int start, int n, T * p,
                               const Real * factor)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int e = start + i, ghost = a.target [e];
    p [ghost] = (T) factor [ghost]*p [a.source [0][e]];
  }
}

/**
## One level

Levels without hyperedges are skipped: a launch with zero blocks is an
error. */

template <typename T>
static void restriction_level (const TreeLinks * d, T * p, int l)
{
  const HyperEdges & a = d->edges [TREE_RESTRICTION];
  int n = a.start [l + 1] - a.start [l];
  if (n > 0)
    restriction<<<BLOCKS (n), THREADS>>> (a, a.start [l], n, p);
  CUDA (cudaGetLastError());
}

template <typename T>
static void prolongation_level (const TreeLinks * d, T * p, int l)
{
  const HyperEdges & a = d->edges [TREE_PROLONGATION];
  int n = a.start [l + 1] - a.start [l];
  if (n > 0)
    prolongation<<<BLOCKS (n), THREADS>>> (a, a.start [l], n, p);
  CUDA (cudaGetLastError());
}

template <typename T>
static void ghosts_level (const TreeLinks * d, T * p, const TreeBC * bc,
                          double L0, int l)
{
  const HyperEdges & a = d->edges [TREE_BOUNDARY];
  int n = a.start [l + 1] - a.start [l];
  if (n > 0) {
    BoundaryConditions<T> c;
    for (int b = 0; b < 2*dimension; b++)
      c.side [b] = { (T) bc [b].a, (T) bc [b].b, (T) bc [b].c };
    ghosts<<<BLOCKS (n), THREADS>>> (a, a.start [l], n, p, c,
                                     (T) (L0/(1 << l)));
  }
  CUDA (cudaGetLastError());
}

template <typename T>
static void ghosts_level (const TreeLinks * d, T * p, const Real * factor,
                          double, int l)
{
  const HyperEdges & a = d->edges [TREE_BOUNDARY];
  int n = a.start [l + 1] - a.start [l];
  if (n > 0)
    ghosts_factor<<<BLOCKS (n), THREADS>>> (a, a.start [l], n, p, factor);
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
