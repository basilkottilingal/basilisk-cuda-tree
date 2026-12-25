/* The same lookup in a kernel must agree with the CPU.
   gcc -std=c99 -O2 -Ddimension=3 -c nano-vdb.c
   nvcc -arch=sm_86 -O2 -Ddimension=3 test-nano-vdb.cu nano-vdb.o -o test-gpu && ./test-gpu */
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "nano-vdb.h"

#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) {    \
  fprintf (stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString (e)); \
  exit (1); } } while (0)

/* also looks one cell outside each side */
__global__ void get_all (NanoVDB m, int l, int * out)
{
  int w = nvdb_width (l) + 2, p = blockIdx.x*blockDim.x + threadIdx.x;
  if (p < w*w*w)
    out [p] = nvdb_get (&m, l, p/w/w - 1, p/w%w - 1, p%w - 1);
}

static int * upload (const int * p, size_t n)
{
  int * d;
  CUDA (cudaMalloc (&d, n*sizeof (int)));
  CUDA (cudaMemcpy (d, p, n*sizeof (int), cudaMemcpyHostToDevice));
  return d;
}

int main()
{
  NanoVDB m;
  nvdb_init (&m);
  int id = 0;
  for (int l = 0; l <= 7; l++)
    for (int i = 0; i < nvdb_width (l); i++)
      for (int j = 0; j < nvdb_width (l); j++)
        for (int k = 0; k < nvdb_width (l); k++)
          if (l != 3 && rand() % 50 == 0)          /* level 3 stays empty */
            nvdb_insert (&m, l, i, j, k, id++);

  NanoVDB d = m;                                   /* same struct, GPU arrays */
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    if (m.top [l])
      d.top [l] = upload (m.top [l], nvdb_top_size (l));
  d.middle = upload (m.middle, (size_t) m.nmiddle*NVDB_MIDDLE_SLOTS);
  d.leaf = upload (m.leaf, (size_t) m.nleaf*NVDB_LEAF_SLOTS);

  long checks = 0, failures = 0, found = 0;
  for (int l = 0; l <= 7; l++) {
    int w = nvdb_width (l) + 2, n = w*w*w, * dout;
    std::vector<int> out (n);
    CUDA (cudaMalloc (&dout, n*sizeof (int)));
    get_all<<<(n + 255)/256, 256>>> (d, l, dout);
    CUDA (cudaGetLastError());
    CUDA (cudaMemcpy (out.data(), dout, n*sizeof (int), cudaMemcpyDeviceToHost));
    CUDA (cudaFree (dout));
    for (int p = 0; p < n; p++, checks++) {
      failures += out [p] != nvdb_get (&m, l, p/w/w - 1, p/w%w - 1, p%w - 1);
      found += out [p] >= 0;
    }
  }
  printf ("GPU: %ld checks, %ld failures, %ld of %d cells found, %.1f MB\n",
          checks, failures, found, id, nvdb_memory (&m)/1e6);
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) cudaFree (m.top [l] ? d.top [l] : NULL);
  cudaFree (d.middle); cudaFree (d.leaf);
  nvdb_free (&m);
  return failures > 0 || found != id;
}
