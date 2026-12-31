/**
# The tree on the GPU */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "gpu-common-cuda.h"
#include "tree-links.h"

static int ngroups (const TreeLinks * t)
{
  return t->n/TREE_NCHILDREN;
}

/* The lengths of the lists of cells to write, and room for them. They are much
   shorter than d->max: each one has its own size */
static void targets_resize (TreeLinks * d, int nrefined, int nhalo, int nghost,
                            const int * ncoarse)
{
  d->nrefined = nrefined, d->nhalo = nhalo, d->nghost = nghost;
  at_least (&d->refined, &d->maxrefined, nrefined);
  at_least (&d->halo, &d->maxhalo, nhalo);
  if (nghost > d->maxghost) {
    d->maxghost = nghost + nghost/4;
    renew (&d->ghost_target, d->maxghost);
    renew (&d->ghost_source, d->maxghost);
    renew (&d->ghost_side, d->maxghost);
  }
  for (int i = 0; i < dimension; i++) {
    d->ncoarse [i] = ncoarse [i];
    at_least (&d->coarse [i], &d->maxcoarse [i], ncoarse [i]);
  }
}

void gpu_links_upload (TreeLinks * d, const TreeLinks * h)
{
  if (h->n > d->max) {
    d->max = h->max;
    int maxfamily = d->max/TREE_NCHILDREN + 1;
    renew (&d->parent, maxfamily);
    renew (&d->child, d->max);
    for (int i = 0; i < dimension; i++)
      renew (&d->x [i], maxfamily), renew (&d->faces [i], d->max);
    for (int i = 0; i < TREE_NGROUPS; i++)
      renew (&d->group [i], maxfamily);
    renew (&d->leaves, d->max);
    renew (&d->active, d->max);
    renew (&d->flags, d->max);
    renew (&d->level, maxfamily);
  }
  d->n = h->n;
  d->periodic = h->periodic;
  d->nleaves = h->nleaves;
  d->nactive = h->nactive;
  for (int l = 0; l < TREE_MAX_DEPTH + 2; l++) {
    d->start [l] = h->start [l];
    d->refinedstart [l] = h->refinedstart [l];
    d->halostart [l] = h->halostart [l];
    d->ghoststart [l] = h->ghoststart [l];
    d->leafstart [l] = h->leafstart [l];
    d->activestart [l] = h->activestart [l];
  }
  upload (d->parent, h->parent, ngroups (h));
  upload (d->child, h->child, h->n);
  for (int i = 0; i < dimension; i++)
    upload (d->x [i], h->x [i], ngroups (h));
  for (int i = 0; i < dimension; i++) {
    d->nfaces [i] = h->nfaces [i];
    upload (d->faces [i], h->faces [i], h->nfaces [i]);
  }
  for (int i = 0; i < TREE_NGROUPS; i++)
    upload (d->group [i], h->group [i], ngroups (h));
  upload (d->leaves, h->leaves, h->nleaves);
  upload (d->active, h->active, h->nactive);
  targets_resize (d, h->nrefined, h->nhalo, h->nghost, h->ncoarse);
  upload (d->refined, h->refined, h->nrefined);
  upload (d->halo, h->halo, h->nhalo);
  upload (d->ghost_target, h->ghost_target, h->nghost);
  upload (d->ghost_source, h->ghost_source, h->nghost);
  upload (d->ghost_side, h->ghost_side, h->nghost);
  for (int i = 0; i < dimension; i++)
    upload (d->coarse [i], h->coarse [i], h->ncoarse [i]);
  upload (d->flags, h->flags, h->n);
  upload (d->level, h->level, ngroups (h));
}

void gpu_links_free (TreeLinks * d)
{
  CUDA (cudaFree (d->parent));
  CUDA (cudaFree (d->child));
  for (int i = 0; i < dimension; i++) {
    CUDA (cudaFree (d->x [i]));
    CUDA (cudaFree (d->faces [i]));
    CUDA (cudaFree (d->coarse [i]));
  }
  for (int i = 0; i < TREE_NGROUPS; i++)
    CUDA (cudaFree (d->group [i]));
  CUDA (cudaFree (d->refined));
  CUDA (cudaFree (d->halo));
  CUDA (cudaFree (d->ghost_target));
  CUDA (cudaFree (d->ghost_source));
  CUDA (cudaFree (d->ghost_side));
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

/* the lists of cells to write */
static int targets_differ (const TreeLinks * d, const TreeLinks * h)
{
  if (d->nrefined != h->nrefined || d->nhalo != h->nhalo ||
      d->nghost != h->nghost ||
      memcmp (d->ncoarse, h->ncoarse, sizeof (h->ncoarse)) ||
      memcmp (d->refinedstart, h->refinedstart, sizeof (h->refinedstart)) ||
      memcmp (d->halostart, h->halostart, sizeof (h->halostart)) ||
      memcmp (d->ghoststart, h->ghoststart, sizeof (h->ghoststart)))
    return 1;
  int bad = differ (d->refined, h->refined, h->nrefined);
  bad += differ (d->halo, h->halo, h->nhalo);
  bad += differ (d->ghost_target, h->ghost_target, h->nghost);
  bad += differ (d->ghost_source, h->ghost_source, h->nghost);
  bad += differ (d->ghost_side, h->ghost_side, h->nghost);
  for (int i = 0; i < dimension; i++)
    bad += differ (d->coarse [i], h->coarse [i], h->ncoarse [i]);
  return bad;
}

int gpu_links_differ (const TreeLinks * d, const TreeLinks * h)
{
  int bad = d->n != h->n || d->nleaves != h->nleaves ||
    memcmp (d->start, h->start, sizeof (h->start)) ||
    memcmp (d->leafstart, h->leafstart, sizeof (h->leafstart)) ||
    memcmp (d->activestart, h->activestart, sizeof (h->activestart)) ||
    d->nactive != h->nactive;
  if (bad)
    return bad;
  for (int i = 0; i < dimension; i++)
    bad += differ (d->x [i], h->x [i], ngroups (h));
  for (int i = 0; i < dimension; i++)
    bad += d->nfaces [i] != h->nfaces [i] ||
      differ (d->faces [i], h->faces [i], h->nfaces [i]);
  for (int i = 0; i < TREE_NGROUPS; i++)
    bad += differ (d->group [i], h->group [i], ngroups (h));
  bad += targets_differ (d, h);
  bad += differ (d->parent, h->parent, ngroups (h));
  bad += differ (d->child, h->child, h->n);
  bad += differ (d->flags, h->flags, h->n);
  bad += differ (d->level, h->level, ngroups (h));
  bad += differ (d->leaves, h->leaves, h->nleaves);
  bad += differ (d->active, h->active, h->nactive);
  return bad;
}

template <typename T> static T * zeros (int max)
{
  T * d;
  CUDA (cudaMalloc (&d, max*sizeof (T)));
  CUDA (cudaMemset (d, 0, max*sizeof (T)));
  return d;
}

Real * gpu_field_new (int max)
{
  return zeros<Real> (max);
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

double * gpu_double_new (int max)
{
  return zeros<double> (max);
}

void gpu_double_upload (double * d, const double * h, int n)
{
  upload (d, h, n);
}

void gpu_double_download (double * h, const double * d, int n)
{
  CUDA (cudaMemcpy (h, d, n*sizeof (double), cudaMemcpyDeviceToHost));
}

void gpu_double_free (double * d)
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
    Real Delta = L0/(1 << tree_level (&t, id)), sum = 0;
    for (int d = 0; d < dimension; d++)
      for (int side = 0; side <= 1; side++)
        sum += p [tree_beside (&t, id, d, side)];
    out [id] = (sum - 2*dimension*p [id])/(Delta*Delta);
  }
}

void gpu_laplacian (const TreeLinks * d, const Real * p, Real * out, double L0)
{
  laplacian<<<BLOCKS (d->nleaves), THREADS>>> (*d, p, out, (Real) L0);
  CUDA (cudaGetLastError());
}

#include "boundary-cuda.h"
#include "faces-cuda.h"
#include "loops-cuda.h"
#include "poisson-cuda.h"
#include "poisson-mixed-cuda.h"
