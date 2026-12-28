/**
# Checks tree_neighbor() on the GPU, and times it against tree_beside()

Used by test-tree-links.c */

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <vector>
#include "tree-links.h"

#define THREADS 256
#define BLOCKS(n) (((n) + THREADS - 1)/THREADS)
#define CUDA(call) do { cudaError_t e = (call); if (e != cudaSuccess) {    \
  fprintf (stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString (e)); \
  exit (1); } } while (0)

NVDB_FN int move (const TreeLinks * t, int id, const int * o)
{
#if dimension == 1
  return tree_neighbor (t, id, o [0]);
#elif dimension == 2
  return tree_neighbor (t, id, o [0], o [1]);
#else
  return tree_neighbor (t, id, o [0], o [1], o [2]);
#endif
}

/* the 2*dimension cells which touch the faces, one after the other */
__global__ void find_beside (TreeLinks t, int d, int side, int * out)
{
  int id = blockIdx.x*blockDim.x + threadIdx.x;
  if (id < t.n)
    out [id] = tree_beside (&t, id, d, side);
}

struct Offset { int o [3]; };

__global__ void find (TreeLinks t, Offset a, int * out)
{
  int id = blockIdx.x*blockDim.x + threadIdx.x;
  if (id < t.n)
    out [id] = move (&t, id, a.o);
}

extern "C" int gpu_neighbor_errors (const TreeLinks * d, const TreeLinks * h)
{
  int * out, errors = 0, noffset = 1;
  for (int i = 0; i < dimension; i++)
    noffset *= 5;
  CUDA (cudaMalloc (&out, h->n*sizeof (int)));
  std::vector<int> r (h->n);
  for (int p = 0; p < noffset; p++) {
    Offset a = {{p % 5 - 2, p/5 % 5 - 2, p/25 % 5 - 2}};
    find<<<BLOCKS (h->n), THREADS>>> (*d, a, out);
    CUDA (cudaMemcpy (r.data(), out, h->n*sizeof (int),
                      cudaMemcpyDeviceToHost));
    for (int id = 0; id < h->n; id++)
      errors += r [id] != move (h, id, a.o);
  }
  for (int i = 0; i < 2*dimension; i++) {
    find_beside<<<BLOCKS (h->n), THREADS>>> (*d, i/2, i % 2, out);
    CUDA (cudaMemcpy (r.data(), out, h->n*sizeof (int),
                      cudaMemcpyDeviceToHost));
    int o [3] = {0, 0, 0};
    o [i/2] = 2*(i % 2) - 1;
    for (int id = 0; id < h->n; id++)
      errors += r [id] != tree_beside (h, id, i/2, i % 2) ||
        r [id] != move (h, id, o);
  }
  CUDA (cudaFree (out));
  return errors;
}

/* ways to reach a neighbour: one step after the other, or at once */
struct Hops {
  __device__ static int get (const TreeLinks & t, int id, const int * o) {
    for (int d = 0; d < dimension; d++)
      for (int s = o [d]; s != 0; s += s > 0 ? -1 : 1)
        id = tree_beside (&t, id, d, s > 0);
    return id;
  }
};
struct Groups {
  __device__ static int get (const TreeLinks & t, int id, const int * o) {
    return move (&t, id, o);
  }
};

/* the usual Laplacian */
template <class Way>
__global__ void narrow (TreeLinks t, const Real * p, Real * out, Real L0)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < t.nleaves) {
    int id = t.leaves [i];
    Real Delta = L0/(1 << tree_level (&t, id)), sum = 0;
    for (int d = 0; d < dimension; d++)
      for (int s = -1; s <= 1; s += 2) {
        int o [3] = {0, 0, 0};
        o [d] = s;
        sum += p [Way::get (t, id, o)];
      }
    out [id] = (sum - 2*dimension*p [id])/(Delta*Delta);
  }
}

/* sum over the box of the cells up to R away, diagonals included */
template <class Way, int R>
__global__ void box (TreeLinks t, const Real * p, Real * out, Real)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < t.nleaves) {
    int id = t.leaves [i];
    Real sum = 0;
    for (int x = -R; x <= R; x++)
      for (int y = dimension > 1 ? -R : 0; y <= (dimension > 1 ? R : 0); y++)
        for (int z = dimension > 2 ? -R : 0; z <= (dimension > 2 ? R : 0); z++) {
          int o [3] = {x, y, z};
          sum += p [Way::get (t, id, o)];
        }
    out [id] = sum;
  }
}

typedef void (* Kernel) (TreeLinks, const Real *, Real *, Real);

static double run (Kernel k, const TreeLinks * d, const Real * p, Real * out,
                   double L0)
{
  const int repeat = 200;
  double best = 1e30;
  for (int n = 0; n < 4; n++) { /* the first one also loads the kernel */
    CUDA (cudaDeviceSynchronize());
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++)
      k<<<BLOCKS (d->nleaves), THREADS>>> (*d, p, out, (Real) L0);
    CUDA (cudaDeviceSynchronize());
    std::chrono::duration<double> e = std::chrono::steady_clock::now() - start;
    best = std::min (best, e.count()/repeat);
  }
  return best;
}

/* returns the number of differences between the two ways */
extern "C" int gpu_neighbor_bench (const TreeLinks * d, const Real * p,
                                   const Real * lap, double L0)
{
  Real * out;
  size_t size = d->n*sizeof (Real);
  CUDA (cudaMalloc (&out, size));
  std::vector<Real> a (d->n), b (d->n);
  std::vector<int> leaves (d->nleaves);
  CUDA (cudaMemcpy (leaves.data(), d->leaves, d->nleaves*sizeof (int),
                    cudaMemcpyDeviceToHost));
  struct { const char * name; Kernel hops, groups; } k [] = {
    {"laplacian", narrow<Hops>, narrow<Groups>},
    {"3^d box",   box<Hops, 1>, box<Groups, 1>},
    {"5^d box",   box<Hops, 2>, box<Groups, 2>}
  };
  int errors = 0;
  for (auto & c : k) {
    CUDA (cudaMemset (out, 0, size));
    double hops = run (c.hops, d, p, out, L0);
    CUDA (cudaMemcpy (a.data(), out, size, cudaMemcpyDeviceToHost));
    CUDA (cudaMemset (out, 0, size));
    double groups = run (c.groups, d, p, out, L0);
    CUDA (cudaMemcpy (b.data(), out, size, cudaMemcpyDeviceToHost));
    for (int id : leaves)
      errors += a [id] != b [id];
    if (c.hops == k [0].hops) { /* and the one of tree-gpu.cu */
      CUDA (cudaMemcpy (a.data(), lap, size, cudaMemcpyDeviceToHost));
      for (int id : leaves)
        errors += a [id] != b [id];
    }
    printf ("  %-9s: %.4f ms with tree_beside(), %.4f ms with tree_neighbor()\n",
            c.name, 1e3*hops, 1e3*groups);
  }
  CUDA (cudaFree (out));
  return errors;
}
