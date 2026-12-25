/**
# The tree on the GPU */

#include <cstdio>
#include <cstdlib>
#include "tree-links.h"

#define THREADS 256
#define BLOCKS(n) (((n) + THREADS - 1)/THREADS)

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) {    \
  fprintf (stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString (e)); \
  exit (1); } } while (0)

template <typename T> static void renew (T ** p, int max)
{
  CUDA (cudaFree (*p));
  CUDA (cudaMalloc (p, max*sizeof (T)));
}

template <typename T> static void upload (T * d, const T * h, int n)
{
  CUDA (cudaMemcpy (d, h, n*sizeof (T), cudaMemcpyHostToDevice));
}

void gpu_links_upload (TreeLinks * d, const TreeLinks * h)
{
  if (h->n > d->max) {
    d->max = h->max;
    for (int i = 0; i < 2*dimension; i++)
      renew (&d->nbr [i], d->max);
    renew (&d->parent, d->max);
    renew (&d->child, d->max);
    renew (&d->leaves, d->max);
    renew (&d->flags, d->max);
    renew (&d->level, d->max);
  }
  d->n = h->n;
  d->nleaves = h->nleaves;
  for (int l = 0; l < TREE_MAX_DEPTH + 2; l++)
    d->start [l] = h->start [l];
  for (int i = 0; i < 2*dimension; i++)
    upload (d->nbr [i], h->nbr [i], h->n);
  upload (d->parent, h->parent, h->n);
  upload (d->child, h->child, h->n);
  upload (d->leaves, h->leaves, h->nleaves);
  upload (d->flags, h->flags, h->n);
  upload (d->level, h->level, h->n);
}

void gpu_links_free (TreeLinks * d)
{
  for (int i = 0; i < 2*dimension; i++)
    CUDA (cudaFree (d->nbr [i]));
  CUDA (cudaFree (d->parent));
  CUDA (cudaFree (d->child));
  CUDA (cudaFree (d->leaves));
  CUDA (cudaFree (d->flags));
  CUDA (cudaFree (d->level));
  *d = TreeLinks {};
}

Real * gpu_field_new (int max)
{
  Real * d;
  CUDA (cudaMalloc (&d, max*sizeof (Real)));
  CUDA (cudaMemset (d, 0, max*sizeof (Real)));
  return d;
}

void gpu_field_upload (Real * d, const Real * h, int n)
{
  upload (d, h, n);
}

void gpu_field_download (Real * h, const Real * d, int n)
{
  CUDA (cudaMemcpy (h, d, n*sizeof (Real), cudaMemcpyDeviceToHost));
}

void gpu_field_free (Real * d)
{
  CUDA (cudaFree (d));
}

void gpu_wait (void)
{
  CUDA (cudaDeviceSynchronize());
}

/* One thread per leaf. Leaves always have all their neighbours. */
__global__ void laplacian (TreeLinks t, const Real * p, Real * out, Real L0)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < t.nleaves) {
    int id = t.leaves [i];
    Real Delta = L0/(1 << t.level [id]), sum = 0;
    for (int d = 0; d < 2*dimension; d++)
      sum += p [t.nbr [d][id]];
    out [id] = (sum - 2*dimension*p [id])/(Delta*Delta);
  }
}

void gpu_laplacian (const TreeLinks * d, const Real * p, Real * out, double L0)
{
  laplacian<<<BLOCKS (d->nleaves), THREADS>>> (*d, p, out, (Real) L0);
  CUDA (cudaGetLastError());
}
