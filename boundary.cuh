/**
# Restriction, prolongation and boundary conditions on the GPU

Computes all the cells which are not leaves from the leaves, with the
[hyperedges](tree-links.h). To be included by tree-gpu.cu, which defines
CUDA(), BLOCKS() and THREADS.

Each kernel does one level: one thread per hyperedge. A kernel never reads a
cell which it also writes, so the order of the threads does not matter:

* restriction writes level l and reads l + 1,
* prolongation writes level l and reads l - 1,
* boundary writes ghost cells and reads cells inside the domain. */

#ifndef _BOUNDARY_CUH_
#define _BOUNDARY_CUH_

#include "tree-links.h"

/**
A refined cell is the average of its children. */

__global__ void restriction (HyperEdges a, int start, int n, Real * p)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int e = start + i, first = a.source [0][e];
    Real sum = 0;
    for (int c = 0; c < TREE_NCHILDREN; c++)
      sum += p [first + c];
    p [a.target [e]] = sum/TREE_NCHILDREN;
  }
}

/**
Bilinear interpolation from the parent (w = 0) and its neighbours. Along each
axis the weight is 3/4 on the side of the parent, 1/4 on the other. */

__global__ void prolongation (HyperEdges a, int start, int n, Real * p)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int e = start + i;
    Real sum = 0;
    for (int w = 0; w < TREE_NCHILDREN; w++) {
      Real weight = 1;
      for (int d = 0; d < dimension; d++)
        weight *= w & (1 << d) ? Real (0.25) : Real (0.75);
      sum += weight*p [a.source [w][e]];
    }
    p [a.target [e]] = sum;
  }
}

/**
The sum of the conditions on the sides which are crossed, minus the source
once for each side after the first one: see tree-links.h. */

struct BoundaryConditions { TreeBC side [2*dimension]; };

__global__ void ghosts (HyperEdges a, int start, int n, Real * p,
                        BoundaryConditions bc, Real Delta)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < n) {
    int e = start + i, crossed = a.side [e];
    Real s = p [a.source [0][e]], sum = s;
    for (int b = 0; b < 2*dimension; b++)
      if (crossed & (1 << b))
        sum += bc.side [b].a*s + bc.side [b].b + bc.side [b].c*Delta - s;
    p [a.target [e]] = sum;
  }
}

/**
## Functions called from C

Levels without hyperedges are skipped: a launch with zero blocks is an
error. */

void gpu_restriction_level (const TreeLinks * d, Real * p, int l)
{
  const HyperEdges & a = d->edges [TREE_RESTRICTION];
  int n = a.start [l + 1] - a.start [l];
  if (n > 0)
    restriction<<<BLOCKS (n), THREADS>>> (a, a.start [l], n, p);
  CUDA (cudaGetLastError());
}

void gpu_prolongation_level (const TreeLinks * d, Real * p, int l)
{
  const HyperEdges & a = d->edges [TREE_PROLONGATION];
  int n = a.start [l + 1] - a.start [l];
  if (n > 0)
    prolongation<<<BLOCKS (n), THREADS>>> (a, a.start [l], n, p);
  CUDA (cudaGetLastError());
}

void gpu_ghosts_level (const TreeLinks * d, Real * p, const TreeBC * bc,
                       double L0, int l)
{
  const HyperEdges & a = d->edges [TREE_BOUNDARY];
  int n = a.start [l + 1] - a.start [l];
  if (n > 0) {
    BoundaryConditions c;
    memcpy (c.side, bc, sizeof (c.side));
    ghosts<<<BLOCKS (n), THREADS>>> (a, a.start [l], n, p, c,
                                     (Real) (L0/(1 << l)));
  }
  CUDA (cudaGetLastError());
}

void gpu_boundary (const TreeLinks * d, Real * p, const TreeBC * bc, double L0)
{
  for (int l = TREE_MAX_DEPTH; l >= 0; l--)
    gpu_restriction_level (d, p, l);
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    gpu_prolongation_level (d, p, l);
    gpu_ghosts_level (d, p, bc, L0, l);
  }
}

#endif
