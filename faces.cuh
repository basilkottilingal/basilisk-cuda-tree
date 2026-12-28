/**
# Faces and flux matching on the GPU

A face field has one array per direction. As in Basilisk, `f.x[d][id]` is the
face on the left of cell `id` along axis d, and the face on its right is the
left face of its right neighbour.

Only the faces of leaves are computed. Where a leaf touches a refined cell,
there are 2^(d-1) fine faces in place of the coarse one: gpu_flux_matching()
gives their average to the coarse face. Both sides then see the same flux, and
what leaves one cell enters the other.

To be included by tree-gpu.cu, which defines CUDA(), BLOCKS() and THREADS. */

#ifndef _FACES_CUH_
#define _FACES_CUH_

#include "tree-links.h"

/**
The gradient along axis d. The two cells of a face are on the same level: next
to a coarser leaf, one of them is a halo cell. */

__global__ void face_gradient (TreeLinks t, int d, const Real * p, Real * g,
                               Real L0)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < t.nfaces [d]) {
    int id = t.faces [d][i], left = tree_beside (&t, id, d, 0);
    g [id] = (p [id] - p [left])*((1 << tree_level (&t, id))/L0);
  }
}

/**
The coarse faces, from the fine ones. The fine faces are never matched
themselves, so all the levels are done at the same time. */

__global__ void flux_matching (HyperEdges a, Real * f)
{
  int e = blockIdx.x*blockDim.x + threadIdx.x;
  if (e < a.n) {
    Real sum = 0;
    for (int w = 0; w < TREE_NCHILDREN/2; w++)
      sum += f [a.source [w][e]];
    f [a.target [e]] = sum/(TREE_NCHILDREN/2);
  }
}

/**
What goes out on the right minus what comes in on the left, for each leaf. */

__global__ void divergence (TreeLinks t, FaceField f, Real * out, Real L0)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < t.nleaves) {
    int id = t.leaves [i];
    Real sum = 0;
    for (int d = 0; d < dimension; d++)
      sum += f.x [d][tree_beside (&t, id, d, 1)] - f.x [d][id];
    out [id] = sum*((1 << tree_level (&t, id))/L0);
  }
}

/**
## Functions called from C */

FaceField gpu_face_new (int max)
{
  FaceField f;
  for (int d = 0; d < dimension; d++)
    f.x [d] = gpu_field_new (max);
  return f;
}

void gpu_face_free (FaceField * f)
{
  for (int d = 0; d < dimension; d++) {
    gpu_field_free (f->x [d]);
    f->x [d] = NULL;
  }
}

void gpu_face_gradient (const TreeLinks * d, const Real * p, FaceField g,
                        double L0)
{
  for (int i = 0; i < dimension; i++)
    if (d->nfaces [i] > 0)
      face_gradient<<<BLOCKS (d->nfaces [i]), THREADS>>>
        (*d, i, p, g.x [i], (Real) L0);
  CUDA (cudaGetLastError());
}

void gpu_flux_matching (const TreeLinks * d, FaceField f)
{
  for (int i = 0; i < dimension; i++) {
    const HyperEdges & a = d->edges [TREE_FLUX + i];
    if (a.n > 0)
      flux_matching<<<BLOCKS (a.n), THREADS>>> (a, f.x [i]);
  }
  CUDA (cudaGetLastError());
}

void gpu_divergence (const TreeLinks * d, FaceField f, Real * out, double L0)
{
  divergence<<<BLOCKS (d->nleaves), THREADS>>> (*d, f, out, (Real) L0);
  CUDA (cudaGetLastError());
}

#endif
