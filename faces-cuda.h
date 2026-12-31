/**
# Faces and flux matching on the GPU

A face field has one array per direction. As in Basilisk, `f.x[d][id]` is the
face on the left of cell `id` along axis d, and the face on its right is the
left face of its right neighbour.

Only the faces of leaves are computed. Where a leaf touches a refined cell,
there are 2^(d-1) fine faces in place of the coarse one: gpu_flux_matching()
gives their average to the coarse face. Both sides then see the same flux, and
what leaves one cell enters the other.

T is the type of the field: Real, or double in poisson-mixed-cuda.h.

To be included by tree-gpu.cu. */

#ifndef _FACES_CUDA_H_
#define _FACES_CUDA_H_

#include "gpu-common-cuda.h"
#include "tree-links.h"

/**
The gradient along axis d. The two cells of a face are on the same level: next
to a coarser leaf, one of them is a halo cell. */

template <typename T>
__global__ void face_gradient (TreeLinks t, int d, const T * p, T * g, T L0)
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

template <typename T>
__global__ void flux_matching (TreeLinks t, int d, T * f)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < t.ncoarse [d]) {
    int id = t.coarse [d][i], first = t.child [id];
    T sum = 0;
    for (int c = 0; c < TREE_NCHILDREN; c++)
      if (!tree_half (c, d))                        /* it touches this face */
        sum += f [first + c];
    f [id] = sum/(TREE_NCHILDREN/2);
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
## All the faces

g and f: one array per direction, as FaceField::x. */

template <typename T>
static void face_gradient_all (const TreeLinks * d, const T * p, T * const * g,
                               double L0)
{
  for (int i = 0; i < dimension; i++)
    if (d->nfaces [i] > 0)
      face_gradient<<<BLOCKS (d->nfaces [i]), THREADS>>>
        (*d, i, p, g [i], (T) L0);
  CUDA (cudaGetLastError());
}

template <typename T>
static void flux_matching_all (const TreeLinks * d, T * const * f)
{
  for (int i = 0; i < dimension; i++)
    if (d->ncoarse [i] > 0)
      flux_matching<<<BLOCKS (d->ncoarse [i]), THREADS>>> (*d, i, f [i]);
  CUDA (cudaGetLastError());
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
  face_gradient_all (d, p, g.x, L0);
}

void gpu_flux_matching (const TreeLinks * d, FaceField f)
{
  flux_matching_all (d, f.x);
}

void gpu_divergence (const TreeLinks * d, FaceField f, Real * out, double L0)
{
  divergence<<<BLOCKS (d->nleaves), THREADS>>> (*d, f, out, (Real) L0);
  CUDA (cudaGetLastError());
}

#endif
