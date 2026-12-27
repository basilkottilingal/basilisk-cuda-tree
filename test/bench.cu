/**
# The arithmetic speed of the card, for bench.c

2000 multiply-adds per thread and no memory reads: how much slower `double`
is than `float` when only the arithmetic counts. */

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include "tree-cuda-common.h"

__global__ void arithmetic (Real * out, Real a, Real b)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  Real x = i;
  for (int n = 0; n < 2000; n++)
    x = a*x + b;
  if (x == Real (-1.2345)) /* never: but the compiler must not know */
    out [0] = x;
}

/* in Gflop/s */
extern "C" double gpu_arithmetic (void)
{
  const int blocks = 4096, threads = 256, repeat = 5;
  double best = 1e30;
  Real * out;
  cudaMalloc (&out, sizeof (Real));
  for (int r = 0; r < 5; r++) {
    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();
    for (int k = 0; k < repeat; k++)
      arithmetic<<<blocks, threads>>> (out, Real (0.999), Real (0.5));
    cudaDeviceSynchronize();
    std::chrono::duration<double> e = std::chrono::steady_clock::now() - start;
    best = std::min (best, e.count()/repeat);
  }
  cudaFree (out);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    fprintf (stderr, "gpu_arithmetic: %s\n", cudaGetErrorString (e));
    exit (1);
  }
  return 2.*2000*blocks*threads/best/1e9;
}
