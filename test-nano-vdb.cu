/* The lookup in a kernel, on all levels up to TREE_MAX_DEPTH. See test.sh.

   gpu_lookup() is also used by test-tree-gpu.c, which is compiled with qcc:
   NVDB_NO_MAIN then removes the main() below. */
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unordered_map>
#include "nano-vdb.h"

#if dimension != 3
#  error "this test is only written for dimension = 3"
#endif

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) {    \
  fprintf (stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString (e)); \
  exit (1); } } while (0)

/* q: l, i, j, k of each query */
__global__ void lookup_kernel (NanoVDB m, const int4 * q, int * out, int n)
{
  int t = blockIdx.x*blockDim.x + threadIdx.x;
  if (t < n)
    out [t] = nvdb_get (&m, q [t].x, q [t].y, q [t].z, q [t].w);
}

static int * upload (const int * p, size_t n)
{
  int * d;
  CUDA (cudaMalloc (&d, n*sizeof (int)));
  CUDA (cudaMemcpy (d, p, n*sizeof (int), cudaMemcpyHostToDevice));
  return d;
}

/* n queries of 4 ints -> n ids. Returns the time of the kernel in ms. */
extern "C" double gpu_lookup (const NanoVDB * m, const int * q, int * out, int n)
{
  NanoVDB d = *m;                                  /* same struct, GPU arrays */
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    if (m->top [l])
      d.top [l] = upload (m->top [l], nvdb_top_size (l));
  d.middle = upload (m->middle, (size_t) m->nmiddle*NVDB_MIDDLE_SLOTS);
  d.leaf = upload (m->leaf, (size_t) m->nleaf*NVDB_LEAF_SLOTS);
  int * dq = upload (q, 4*(size_t) n), * dout;
  CUDA (cudaMalloc (&dout, n*sizeof (int)));

  cudaEvent_t start, stop;
  CUDA (cudaEventCreate (&start));
  CUDA (cudaEventCreate (&stop));
  float ms = 0.;
  for (int repeat = 0; repeat < 2; repeat++) {     /* the first one warms up */
    CUDA (cudaEventRecord (start));
    lookup_kernel<<<(n + 255)/256, 256>>> (d, (const int4 *) dq, dout, n);
    CUDA (cudaGetLastError());
    CUDA (cudaEventRecord (stop));
    CUDA (cudaEventSynchronize (stop));
    CUDA (cudaEventElapsedTime (&ms, start, stop));
  }
  CUDA (cudaMemcpy (out, dout, n*sizeof (int), cudaMemcpyDeviceToHost));

  CUDA (cudaEventDestroy (start)); CUDA (cudaEventDestroy (stop));
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    if (m->top [l])
      CUDA (cudaFree (d.top [l]));
  CUDA (cudaFree (d.middle)); CUDA (cudaFree (d.leaf));
  CUDA (cudaFree (dq)); CUDA (cudaFree (dout));
  return ms;
}

#ifndef NVDB_NO_MAIN

/* The reference is a hash table: independent from nvdb_get() */
typedef std::unordered_map<unsigned long long, int> Reference;

static unsigned long long key (int l, int i, int j, int k)
{
  return ((((unsigned long long) l << 17 | i) << 17 | j) << 17) | k;
}

static int expected (const Reference & r, int l, int i, int j, int k)
{
  int w = nvdb_width (l);
  if (i < 0 || j < 0 || k < 0 || i >= w || j >= w || k >= w)
    return NVDB_NONE;
  auto c = r.find (key (l, i, j, k));
  return c == r.end() ? NVDB_NONE : c->second;
}

int main()
{
  NanoVDB m;
  Reference ref;
  nvdb_init (&m);
  int id = 0;
  long failures = 0, checks = 0;
  std::vector<int> q, out;
  auto query = [&] (int l, int i, int j, int k) {
    q.push_back (l); q.push_back (i); q.push_back (j); q.push_back (k);
  };

  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    int w = nvdb_width (l);
    auto insert = [&] (int i, int j, int k) {
      if (i < w && j < w && k < w && !ref.count (key (l, i, j, k))) {
        nvdb_insert (&m, l, i, j, k, id);
        ref [key (l, i, j, k)] = id++;
      }
    };
    if (l == 3)                                    /* stays empty */
      continue;
    insert (0, 0, 0);
    insert (w - 1, w - 1, w - 1);
    insert (w - 1, 0, 0);
    for (int c = 0; c < 200; c++) {                /* random clusters */
      int i = rand() % w, j = rand() % w, k = rand() % w;
      for (int n = 0; n < 20; n++)
        insert (i + rand() % 6, j + rand() % 6, k + rand() % 6);
    }
  }

  for (auto & c : ref) {                           /* all cells and neighbours */
    int l = c.first >> 51, i = (c.first >> 34) & 0x1ffff,
      j = (c.first >> 17) & 0x1ffff, k = c.first & 0x1ffff;
    for (int n = 0; n < 27; n++)
      query (l, i + n/9 - 1, j + n/3%3 - 1, k + n%3 - 1);
  }
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    int w = nvdb_width (l);
    for (int n = 0; n < 50000; n++)                /* anywhere, and outside */
      query (l, rand() % (w + 4) - 2, rand() % (w + 4) - 2, rand() % (w + 4) - 2);
  }
  for (int i = 0; i < 100; i++) {                  /* levels which don't exist */
    query (-1, i, i, i);
    query (TREE_MAX_DEPTH + 1, i, i, i);
  }

  int n = q.size()/4;
  out.resize (n);
  gpu_lookup (&m, q.data(), out.data(), n);
  std::vector<int> found (TREE_MAX_DEPTH + 1);
  for (int t = 0; t < n; t++, checks++) {
    int l = q [4*t];
    int e = l < 0 || l > TREE_MAX_DEPTH ? NVDB_NONE :
      expected (ref, l, q [4*t + 1], q [4*t + 2], q [4*t + 3]);
    if (out [t] != e && failures++ < 5)
      printf ("level %d: got %d, expected %d\n", l, out [t], e);
    if (e >= 0)
      found [l]++;
  }
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    printf ("level %2d: %d cells found\n", l, found [l]);
  printf ("GPU: levels 0-%d, %d cells, %ld checks, %ld failures, %.0f MB\n",
          TREE_MAX_DEPTH, id, checks, failures, nvdb_memory (&m)/1e6);
  nvdb_free (&m);
  return failures > 0;
}

#endif
