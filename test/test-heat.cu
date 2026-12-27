/**
# One step of the heat equation on the GPU

Used by test-heat.c */

#include <cstdio>
#include <cstdlib>
#include "tree-links.h"

#define THREADS 256
#define BLOCKS(n) (((n) + THREADS - 1)/THREADS)

/* T += dt*lap, on the leaves */
__global__ void advance (TreeLinks t, Real * T, const Real * lap, Real dt)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < t.nleaves) {
    int id = t.leaves [i];
    T [id] += dt*lap [id];
  }
}

/**
The Laplacian goes to its own array: if `T` was updated in the same kernel,
some threads would read neighbours which are already at the next step. */

static void check (const char * name)
{
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    fprintf (stderr, "%s: %s\n", name, cudaGetErrorString (e));
    exit (1);
  }
}

extern "C" void gpu_heat_step (const TreeLinks * d, Real * T, Real * lap,
                               const TreeBC * bc, double L0, double dt)
{
  gpu_boundary (d, T, bc, L0);       /* halo and ghost cells, from the leaves */
  gpu_laplacian (d, T, lap, L0);
  advance<<<BLOCKS (d->nleaves), THREADS>>> (*d, T, lap, (Real) dt);
  check ("gpu_heat_step");
}

/**
The same with fluxes on the faces: what leaves a cell enters the next one, also
between two levels, so heat is conserved. */

extern "C" void gpu_heat_flux_step (const TreeLinks * d, Real * T, Real * lap,
                                    FaceField g, const TreeBC * bc, double L0,
                                    double dt)
{
  gpu_boundary (d, T, bc, L0);
  gpu_face_gradient (d, T, g, L0);
  gpu_flux_matching (d, g);
  gpu_divergence (d, g, lap, L0);
  advance<<<BLOCKS (d->nleaves), THREADS>>> (*d, T, lap, (Real) dt);
  check ("gpu_heat_flux_step");
}
