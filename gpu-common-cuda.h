/**
# What all the CUDA files need: errors, blocks of threads, memory

Only for nvcc. What gcc, qcc and NVRTC also need is in tree-cuda-common.h. */

#ifndef _GPU_COMMON_CUDA_H_
#define _GPU_COMMON_CUDA_H_

#include <cstdio>
#include <cstdlib>
#include "tree-cuda-common.h"

/* Calls a function of CUDA, and stops the program if it fails */
#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) {    \
  fprintf (stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString (e)); \
  exit (1); } } while (0)

/**
## Kernels

One thread for each of n cells: kernel<<<BLOCKS (n), THREADS>>> (...) */

#define THREADS TREE_THREADS
#define BLOCKS(n) (((n) + THREADS - 1)/THREADS)

/* The arguments of a kernel were limited to 4096 bytes before CUDA 12.1 */
#define KERNEL_ARGUMENTS(size)                                              \
  static_assert ((size) <= 4096, "too many arguments for old versions of CUDA")

/**
## Arrays on the card

Sizes are numbers of elements, not bytes. The new elements are not set. */

/* an array of size max. The old values are LOST: see extend() */
template <typename T> static void renew (T ** p, int max)
{
  CUDA (cudaFree (*p));
  CUDA (cudaMalloc (p, max*sizeof (T)));
}

/* the same, but only if there is no room for n, and then with 25% to spare */
template <typename T> static void at_least (T ** p, int * max, int n)
{
  if (n > *max) {
    *max = n + n/4;
    renew (p, *max);
  }
}

/* an array of size max, which KEEPS the n first values */
template <typename T> static void extend (T ** p, int n, int max)
{
  T * q;
  CUDA (cudaMalloc (&q, max*sizeof (T)));
  CUDA (cudaMemcpy (q, *p, n*sizeof (T), cudaMemcpyDeviceToDevice));
  CUDA (cudaFree (*p));
  *p = q;
}

/* n values from the CPU (h) to the card (d) */
template <typename T> static void upload (T * d, const T * h, int n)
{
  CUDA (cudaMemcpy (d, h, n*sizeof (T), cudaMemcpyHostToDevice));
}

#endif
