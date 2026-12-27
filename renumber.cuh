/**
# Renumbering the cells

Adapting the mesh does not move the values, but new cells take the ids of old
ones, anywhere. Neighbours are then far apart in memory, and the kernels are
slower if the mesh is large. From time to time:

  adapt_wavelet (t, &d, {&T}, {0.01}, 9, 1, {&T, &u}, L0);
  if (i % 20 == 0)
    gpu_renumber (t, &d, {&T, &u});

gives the numbers of a new tree: by level, then along a z-order curve.

*All* the fields must be in the list, even those which are not in the list of
adapt_wavelet(): the values of the others are lost. The addresses of the fields
do not change.

The CPU finds the order, and sends one int for each family. Then the CPU and
the card both move their own arrays, at the same time. The lists come last. */

#ifndef _RENUMBER_CUH_
#define _RENUMBER_CUH_

#include "adapt.cuh"

/* size values for each family, after the first ones which do not move */
template <typename T>
__global__ void move_families (const T * a, T * b, const int * order,
                               int nfamily, int first, int size)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < nfamily*size)
    b [first + i] = a [first + order [i/size]*size + i % size];
}

/* to [f]: the new number of family f */
__global__ void inverse_order (const int * order, int * to, int nfamily)
{
  int f = blockIdx.x*blockDim.x + threadIdx.x;
  if (f < nfamily)
    to [order [f]] = f;
}

/* the ids of an array */
__global__ void renumber_ids (int * a, int n, const int * to, int nroot)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n || a [i] < nroot)                       /* level 0, or none: -1 */
    return;
  int id = a [i] - nroot;
  a [i] = nroot + (to [id >> dimension] << dimension) +
    (id & (TREE_NCHILDREN - 1));
}

/* through tmp and back, so that the address stays the same */
template <typename T>
static void renumber_array (T * a, void * tmp, const int * order, int nfamily,
                            int first, int size)
{
  int n = nfamily*size;
  T * b = (T *) tmp;
  move_families<<<BLOCKS (n), THREADS>>> (a, b, order, nfamily, first, size);
  CUDA (cudaGetLastError ());
  CUDA (cudaMemcpy (a + first, b + first, n*sizeof (T),
                    cudaMemcpyDeviceToDevice));
}

/* in ms, added to what is there. If they are asked for, the CPU and the card
   work one after the other */
struct RenumberTimes { double order, links, fields, cpu, lists; };

/* t and d: as for adapt_wavelet() */
static void gpu_renumber (Tree * t, TreeLinks * d, const TreeFields & list,
                          RenumberTimes * times = NULL)
{
  RenumberTimes unused = {}, * ms = times ? times : &unused;
  if (family_ids (t->pool) != d->n || tree_changes (t, NULL, NULL)) {
    fprintf (stderr, "gpu_renumber: the links on the card are not those of "
             "the tree\n");
    exit (1);
  }
  int nfamily = family_used (t->pool), nroot = t->nroot;
  for (TreeField * f : list)
    tree_field_resize (d, f);
  AdaptTimer timer (times != NULL);

  std::vector<int> host (nfamily);
  tree_order (t, host.data ());
  timer.step (&ms->order);

  d->n = family_first (t->pool, nfamily);
  for (int l = 2; l < TREE_MAX_DEPTH + 2; l++)
    d->start [l] = d->n;                /* as in tree_update() */
  if (nfamily == 0) {                   /* one cell: there is nothing to move */
    tree_renumber (t, NULL);
    gpu_update_lists (d);
    return;
  }

  int * order, * to;
  void * tmp;
  size_t size = sizeof (Real) > sizeof (int) ? sizeof (Real) : sizeof (int);
  CUDA (cudaMalloc (&order, nfamily*sizeof (int)));
  CUDA (cudaMalloc (&to, family_end (t->pool)*sizeof (int)));
  CUDA (cudaMalloc (&tmp, family_first (t->pool, nfamily)*size));
  upload (order, host.data (), nfamily);
  inverse_order<<<BLOCKS (nfamily), THREADS>>> (order, to, nfamily);

  const int nc = TREE_NCHILDREN;
  renumber_array (d->flags, tmp, order, nfamily, nroot, nc);
  renumber_array (d->level, tmp, order, nfamily, nroot, nc);
  renumber_array (d->parent, tmp, order, nfamily, nroot, nc);
  renumber_array (d->child, tmp, order, nfamily, nroot, nc);
  for (int i = 0; i < dimension; i++)
    renumber_array (d->x [i], tmp, order, nfamily, nroot, nc);
  for (int i = 0; i < TREE_NGROUPS; i++)
    renumber_array (d->group [i], tmp, order, nfamily, 0, 1);
  renumber_ids<<<BLOCKS (d->n), THREADS>>> (d->parent, d->n, to, nroot);
  renumber_ids<<<BLOCKS (d->n), THREADS>>> (d->child, d->n, to, nroot);
  for (int i = 0; i < TREE_NGROUPS; i++)
    renumber_ids<<<BLOCKS (nfamily), THREADS>>> (d->group [i], nfamily, to,
                                                 nroot);
  update_neighbors<<<BLOCKS (nfamily), THREADS>>> (*d, nfamily);
  CUDA (cudaGetLastError ());
  timer.step (&ms->links);

  for (TreeField * f : list)
    renumber_array (f->s, tmp, order, nfamily, nroot, nc);
  timer.step (&ms->fields);

  tree_renumber (t, host.data ());      /* meanwhile, on the CPU */
  timer.step (&ms->cpu);

  CUDA (cudaFree (order));
  CUDA (cudaFree (to));
  CUDA (cudaFree (tmp));
  gpu_update_lists (d);
  timer.step (&ms->lists);
}

#endif
