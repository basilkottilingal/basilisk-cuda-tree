/**
# The tree on the GPU */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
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

static void upload_edges (HyperEdges * d, const HyperEdges * h)
{
  if (h->n > d->max) {
    d->max = h->max;
    renew (&d->target, d->max);
    for (int w = 0; w < h->width; w++)
      renew (&d->source [w], d->max);
    if (h->side)
      renew (&d->side, d->max);
  }
  d->n = h->n;
  d->width = h->width;
  d->run = h->run;
  memcpy (d->start, h->start, sizeof (h->start));
  upload (d->target, h->target, h->n);
  for (int w = 0; w < h->width; w++)
    upload (d->source [w], h->source [w], h->n);
  if (h->side)
    upload (d->side, h->side, h->n);
}

static int ngroups (const TreeLinks * t)
{
  return (t->n - t->start [1])/TREE_NCHILDREN;
}

void gpu_links_upload (TreeLinks * d, const TreeLinks * h)
{
  if (h->n > d->max) {
    d->max = h->max;
    for (int i = 0; i < 2*dimension; i++)
      renew (&d->nbr [i], d->max);
    renew (&d->parent, d->max);
    renew (&d->child, d->max);
    for (int i = 0; i < dimension; i++)
      renew (&d->x [i], d->max), renew (&d->faces [i], d->max);
    for (int i = 0; i < TREE_NGROUPS; i++)
      renew (&d->group [i], d->max/TREE_NCHILDREN + 1);
    renew (&d->leaves, d->max);
    renew (&d->active, d->max);
    renew (&d->flags, d->max);
    renew (&d->level, d->max);
  }
  d->n = h->n;
  d->nleaves = h->nleaves;
  d->nactive = h->nactive;
  d->nhalo = h->nhalo;
  for (int l = 0; l < TREE_MAX_DEPTH + 2; l++) {
    d->start [l] = h->start [l];
    d->halostart [l] = h->halostart [l];
    d->leafstart [l] = h->leafstart [l];
    d->activestart [l] = h->activestart [l];
  }
  for (int i = 0; i < 2*dimension; i++)
    upload (d->nbr [i], h->nbr [i], h->n);
  upload (d->parent, h->parent, h->n);
  upload (d->child, h->child, h->n);
  for (int i = 0; i < dimension; i++)
    upload (d->x [i], h->x [i], h->n);
  for (int i = 0; i < dimension; i++) {
    d->nfaces [i] = h->nfaces [i];
    upload (d->faces [i], h->faces [i], h->nfaces [i]);
  }
  for (int i = 0; i < TREE_NGROUPS; i++)
    upload (d->group [i], h->group [i], ngroups (h));
  upload (d->leaves, h->leaves, h->nleaves);
  upload (d->active, h->active, h->nactive);
  for (int i = 0; i < TREE_NEDGES; i++)
    upload_edges (&d->edges [i], &h->edges [i]);
  d->halo = d->edges [TREE_PROLONGATION].target;
  upload (d->flags, h->flags, h->n);
  upload (d->level, h->level, h->n);
}

void gpu_links_free (TreeLinks * d)
{
  for (int i = 0; i < 2*dimension; i++)
    CUDA (cudaFree (d->nbr [i]));
  CUDA (cudaFree (d->parent));
  CUDA (cudaFree (d->child));
  for (int i = 0; i < dimension; i++) {
    CUDA (cudaFree (d->x [i]));
    CUDA (cudaFree (d->faces [i]));
  }
  for (int i = 0; i < TREE_NGROUPS; i++)
    CUDA (cudaFree (d->group [i]));
  for (int i = 0; i < TREE_NEDGES; i++) {
    CUDA (cudaFree (d->edges [i].target));
    for (int w = 0; w < TREE_NCHILDREN; w++)
      CUDA (cudaFree (d->edges [i].source [w]));
    CUDA (cudaFree (d->edges [i].side));
  }
  CUDA (cudaFree (d->leaves));
  CUDA (cudaFree (d->active));
  CUDA (cudaFree (d->flags));
  CUDA (cudaFree (d->level));
  *d = TreeLinks {};
}

template <typename T> static int differ (const T * d, const T * h, int n)
{
  std::vector<T> a (n);
  CUDA (cudaMemcpy (a.data(), d, n*sizeof (T), cudaMemcpyDeviceToHost));
  return memcmp (a.data(), h, n*sizeof (T)) != 0;
}

static int edges_differ (const HyperEdges * d, const HyperEdges * h)
{
  if (d->n != h->n || d->width != h->width || d->run != h->run ||
      memcmp (d->start, h->start, sizeof (h->start)))
    return 1;
  int bad = differ (d->target, h->target, h->n);
  for (int w = 0; w < h->width; w++)
    bad += differ (d->source [w], h->source [w], h->n);
  if (h->side)
    bad += differ (d->side, h->side, h->n);
  return bad;
}

int gpu_links_differ (const TreeLinks * d, const TreeLinks * h)
{
  int bad = d->n != h->n || d->nleaves != h->nleaves || d->nhalo != h->nhalo ||
    memcmp (d->start, h->start, sizeof (h->start)) ||
    memcmp (d->halostart, h->halostart, sizeof (h->halostart)) ||
    memcmp (d->leafstart, h->leafstart, sizeof (h->leafstart)) ||
    memcmp (d->activestart, h->activestart, sizeof (h->activestart)) ||
    d->nactive != h->nactive;
  if (bad)
    return bad;
  for (int i = 0; i < 2*dimension; i++)
    bad += differ (d->nbr [i], h->nbr [i], h->n);
  for (int i = 0; i < dimension; i++)
    bad += differ (d->x [i], h->x [i], h->n);
  for (int i = 0; i < dimension; i++)
    bad += d->nfaces [i] != h->nfaces [i] ||
      differ (d->faces [i], h->faces [i], h->nfaces [i]);
  for (int i = 0; i < TREE_NGROUPS; i++)
    bad += differ (d->group [i], h->group [i], ngroups (h));
  for (int i = 0; i < TREE_NEDGES; i++)
    bad += edges_differ (&d->edges [i], &h->edges [i]);
  bad += differ (d->parent, h->parent, h->n);
  bad += differ (d->child, h->child, h->n);
  bad += differ (d->flags, h->flags, h->n);
  bad += differ (d->level, h->level, h->n);
  bad += differ (d->leaves, h->leaves, h->nleaves);
  bad += differ (d->active, h->active, h->nactive);
  bad += differ (d->halo, h->halo, h->nhalo);
  return bad;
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

void gpu_field_copy (Real * to, const Real * from, int n)
{
  CUDA (cudaMemcpy (to, from, n*sizeof (Real), cudaMemcpyDeviceToDevice));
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

#include "boundary.cuh"
#include "faces.cuh"
#include "loops.cuh"
#include "poisson.cuh"
