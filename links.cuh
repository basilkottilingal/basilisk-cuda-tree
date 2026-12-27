/**
# Following the changes of the mesh, on the card

The CPU decides which cells exist, and their ids. It sends the families which
have changed, a few bytes for each. The card finds all the rest:

* gpu_update_links(): child, parent, level, x, flags, group and nbr,
* gpu_update_lists(): leaves, active, halo, faces and all the hyperedges.

The result is the same as with tree_update() then gpu_links_upload(), also the
order in the lists.

Only the basic functions of CUDA are used (cudaMalloc, cudaFree, cudaMemcpy,
cudaMemset), and blocks of threads with shared memory. They have not changed
since the first versions.

To be included after tree-gpu.cu: see adapt.cuh. */

#ifndef _LINKS_CUH_
#define _LINKS_CUH_

#include <vector>
#include "tree.h"

/* The arguments of a kernel were limited to 4096 bytes before CUDA 12.1 */
#define KERNEL_ARGUMENTS(size)                                              \
  static_assert ((size) <= 4096, "too many arguments for old versions of CUDA")

/**
## Counting, then writing

Each list has some of the cells, by level and then by id. A thread does not
know where to write its cell: this depends on all the cells before. So it is
done twice:

1. each block of threads counts its cells for each list,
2. the CPU sums these numbers, to give each block its first position in each
   list. There is only one number for 256 cells, so this is fast,
3. the blocks look at their cells again, and write them.

What is put in the lists is described by a function object F:

* F::N: the number of lists, up to 18,
* unsigned which (int i): the lists in which item i goes, one bit for each,
* void put (int list, int position, int i): writes it.

The items are in segments, for example one for each level. A block only has
items of one segment, so the sum also gives the start of each segment in each
list. */

struct Segments {
  int n;                                /* number of segments */
  int start [TREE_MAX_DEPTH + 2];       /* first item of each one */
  int block [TREE_MAX_DEPTH + 2];       /* first block of each one */
  void set (int nsegments, const int * s)
  {
    n = nsegments, block [0] = 0;
    for (int i = 0; i <= n; i++)
      start [i] = s [i];
    for (int i = 0; i < n; i++)
      block [i + 1] = block [i] + BLOCKS (start [i + 1] - start [i]);
  }
  int nblocks (void) const { return block [n]; }
  /* the item of this thread, or -1 */
  __device__ int item (int b, int thread) const
  {
    int s = 0;
    while (b >= block [s + 1])
      s++;
    int i = start [s] + (b - block [s])*THREADS + thread;
    return i < start [s + 1] ? i : -1;
  }
};

/* For each list, how many threads before this one have an item for it, in the
   same block. The counters have 10 bits, enough for 256 threads, and are
   packed by 6: they are all added at once. At each step, the sums include
   twice as many threads. */
#define RANK_WORDS 3
#define MAX_LISTS  (6*RANK_WORDS)

struct Rank {
  unsigned long long w [RANK_WORDS];
  __device__ int of (int list) const
  {
    return (w [list/6] >> 10*(list % 6)) & 1023;
  }
};

__device__ static Rank block_rank (unsigned which, int nlist,
                                   unsigned long long v [][THREADS])
{
  int me = threadIdx.x, nword = (nlist + 5)/6;
  Rank r;
  for (int k = 0; k < RANK_WORDS; k++)
    r.w [k] = 0;
  for (int i = 0; i < nlist; i++)
    if (which >> i & 1)
      r.w [i/6] |= 1ull << 10*(i % 6);
  Rank mine = r;
  for (int step = 1; step < THREADS; step *= 2) {
    for (int k = 0; k < nword; k++)
      v [k][me] = r.w [k];
    __syncthreads();                    /* all have written */
    if (me >= step)
      for (int k = 0; k < nword; k++)
        r.w [k] += v [k][me - step];
    __syncthreads();                    /* all have read */
  }
  for (int k = 0; k < nword; k++)
    r.w [k] -= mine.w [k];              /* without this thread */
  return r;
}

template <class F>
__global__ void count_items (F f, Segments s, int * counts)
{
  __shared__ unsigned long long v [RANK_WORDS][THREADS];
  int b = blockIdx.x, me = threadIdx.x, i = s.item (b, me);
  unsigned which = i < 0 ? 0 : f.which (i);
  Rank r = block_rank (which, F::N, v);
  if (me == THREADS - 1)
    for (int k = 0; k < F::N; k++)
      counts [k*s.block [s.n] + b] = r.of (k) + (which >> k & 1);
}

template <class F>
__global__ void write_items (F f, Segments s, const int * first)
{
  __shared__ unsigned long long v [RANK_WORDS][THREADS];
  int b = blockIdx.x, i = s.item (b, threadIdx.x);
  unsigned which = i < 0 ? 0 : f.which (i);
  Rank r = block_rank (which, F::N, v);
  for (int k = 0; k < F::N; k++)
    if (which >> k & 1)
      f.put (k, first [k*s.block [s.n] + b] + r.of (k), i);
}

/* memory which is kept from one call to the next */
static struct {
  int * order; int maxorder;            /* the cells in use, by level */
  int * counts; int maxcounts;
  TreeChange * changes; int maxchanges;
} _links;

template <typename T> static void at_least (T ** p, int * max, int n)
{
  if (n > *max) {
    *max = n + n/4;
    renew (p, *max);
  }
}

static void links_free (void)
{
  CUDA (cudaFree (_links.order));
  CUDA (cudaFree (_links.counts));
  CUDA (cudaFree (_links.changes));
  memset (&_links, 0, sizeof (_links));
}

/* Steps 1 and 2. starts [k][i] is the start of segment i in list k, and
   starts [k][s.n] the length of this list */
template <class F>
static void count_lists (const F & f, const Segments & s,
                         int starts [][TREE_MAX_DEPTH + 2])
{
  KERNEL_ARGUMENTS (sizeof (F) + sizeof (Segments) + sizeof (int *));
  static_assert (F::N <= MAX_LISTS, "too many lists: see RANK_WORDS");
  int nb = s.nblocks (), n = F::N*nb;
  std::vector<int> c (n + 1);
  at_least (&_links.counts, &_links.maxcounts, n);
  if (nb > 0) {
    count_items<<<nb, THREADS>>> (f, s, _links.counts);
    CUDA (cudaGetLastError ());
    CUDA (cudaMemcpy (c.data (), _links.counts, n*sizeof (int),
                      cudaMemcpyDeviceToHost));
  }
  for (int k = 0; k < F::N; k++)
    for (int i = 0, sum = 0; i <= s.n; i++) {
      starts [k][i] = sum;
      for (int b = s.block [i]; i < s.n && b < s.block [i + 1]; b++) {
        int m = c [k*nb + b];
        c [k*nb + b] = sum, sum += m;
      }
    }
  if (nb > 0)
    upload (_links.counts, c.data (), n);
}

/* step 3, just after count_lists() */
template <class F> static void write_lists (const F & f, const Segments & s)
{
  if (s.nblocks () > 0)
    write_items<<<s.nblocks (), THREADS>>> (f, s, _links.counts);
  CUDA (cudaGetLastError ());
}

/**
## Lists

First the cells in use are sorted by level: this is one list for each level,
one after the other in the same array. */

struct ByLevel {
  enum { N = TREE_MAX_DEPTH + 1 };
  const uint8_t * flags, * level;
  int * order, base [TREE_MAX_DEPTH + 1];
  __device__ unsigned which (int id) const
  { return flags [id] ? 1u << level [id] : 0; }
  __device__ void put (int l, int position, int id) const
  { order [base [l] + position] = id; }
};

/* Then all the others, from the cells sorted by level. The rules are those of
   update_edges() and update_faces() in tree.c */
struct AllLists {
  enum { LEAVES, ACTIVE, RESTRICTION, PROLONGATION, BOUNDARY,
         FACES, FLUX = FACES + dimension, N = FLUX + dimension };
  TreeLinks t;
  const int * order;

  __device__ unsigned which (int i) const
  {
    int id = order [i];
    uint8_t flags = t.flags [id], side;
    bool leaf = flags & TREE_NODE_LEAF, refined = tree_is_refined (flags);
    unsigned w = 0;
    if (leaf)
      w = 1u << LEAVES | 1u << ACTIVE;
    else if (refined)
      w = 1u << ACTIVE | 1u << RESTRICTION;
    else if (flags & TREE_NODE_IS_HALO)
      w = 1u << PROLONGATION;
    else if (tree_mirror (&t, id, &side) >= 0)
      w = 1u << BOUNDARY;

    for (int d = 0; d < dimension; d++) {
      int left = t.nbr [NBR (d, 0)][id];
      if (left >= 0 && ((flags | t.flags [left]) & TREE_NODE_LEAF))
        w |= 1u << ((refined || tree_is_refined (t.flags [left]) ?
                     FLUX : FACES) + d);
    }
    return w;
  }

  __device__ void put (int k, int e, int i) const
  {
    int id = order [i];
    if (k == LEAVES)
      t.leaves [e] = id;
    else if (k == ACTIVE)
      t.active [e] = id;
    else if (k == RESTRICTION) {
      t.edges [TREE_RESTRICTION].target [e] = id;
      t.edges [TREE_RESTRICTION].source [0][e] = t.child [id];
    }
    else if (k == PROLONGATION) {
      const HyperEdges & a = t.edges [TREE_PROLONGATION];
      int o [dimension];
      for (int d = 0; d < dimension; d++)
        o [d] = t.x [d][id] & 1 ? 1 : -1;        /* which half of the parent */
      for (int w = 0; w < TREE_NCHILDREN; w++)
        a.source [w][e] = tree_offset (&t, t.parent [id], o, w);
      a.target [e] = id;
    }
    else if (k == BOUNDARY) {
      const HyperEdges & a = t.edges [TREE_BOUNDARY];
      uint8_t side;
      a.source [0][e] = tree_mirror (&t, id, &side);
      a.side [e] = side;
      a.target [e] = id;
    }
    else if (k < FLUX)
      t.faces [k - FACES][e] = id;
    else {
      int d = k - FLUX, bit = 1 << (dimension - 1 - d);
      const HyperEdges & a = t.edges [TREE_FLUX + d];
      for (int c = 0, w = 0; c < TREE_NCHILDREN; c++)
        if (!(c & bit))
          a.source [w++][e] = t.child [id] + c;
      a.target [e] = id;
    }
  }
};

/* room for the edges of a cache, and where each level starts */
static void edges_resize (HyperEdges * a, const int * start, int width,
                          int run, bool side)
{
  a->n = start [TREE_MAX_DEPTH + 1], a->width = width, a->run = run;
  memcpy (a->start, start, sizeof (a->start));
  if (a->n <= a->max && a->target)
    return;
  a->max = a->n + a->n/4 + 1;
  renew (&a->target, a->max);
  for (int w = 0; w < width; w++)
    renew (&a->source [w], a->max);
  if (side)
    renew (&a->side, a->max);
}

/* Rebuilds the lists of d, from its links and flags */
static void gpu_update_lists (TreeLinks * d)
{
  Segments s;
  int all [2] = { 0, d->n }, starts [MAX_LISTS][TREE_MAX_DEPTH + 2];
  at_least (&_links.order, &_links.maxorder, d->n);
  ByLevel sort;
  sort.flags = d->flags, sort.level = d->level, sort.order = _links.order;
  s.set (1, all);
  count_lists (sort, s, starts);
  int start [TREE_MAX_DEPTH + 2] = {0};
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    sort.base [l] = start [l];
    start [l + 1] = start [l] + starts [l][1];
  }
  write_lists (sort, s);

  AllLists lists;
  lists.t = *d, lists.order = _links.order;
  s.set (TREE_MAX_DEPTH + 1, start);
  count_lists (lists, s, starts);

  const size_t size = sizeof (starts [0]);
  d->nleaves = starts [AllLists::LEAVES][s.n];
  d->nactive = starts [AllLists::ACTIVE][s.n];
  memcpy (d->leafstart, starts [AllLists::LEAVES], size);
  memcpy (d->activestart, starts [AllLists::ACTIVE], size);
  edges_resize (&d->edges [TREE_RESTRICTION], starts [AllLists::RESTRICTION],
                1, TREE_NCHILDREN, false);
  edges_resize (&d->edges [TREE_PROLONGATION], starts [AllLists::PROLONGATION],
                TREE_NCHILDREN, 1, false);
  edges_resize (&d->edges [TREE_BOUNDARY], starts [AllLists::BOUNDARY],
                1, 1, true);
  for (int a = 0; a < dimension; a++) {
    d->nfaces [a] = starts [AllLists::FACES + a][s.n];
    edges_resize (&d->edges [TREE_FLUX + a], starts [AllLists::FLUX + a],
                  TREE_NCHILDREN/2, 1, false);
  }
  d->halo = d->edges [TREE_PROLONGATION].target;
  d->nhalo = d->edges [TREE_PROLONGATION].n;
  memcpy (d->halostart, starts [AllLists::PROLONGATION], size);

  lists.t = *d;                         /* with the new arrays */
  write_lists (lists, s);
}

/**
## Links

The families removed: the cells around them have no neighbour there any more.
Some may never have been on the card, if they came and went since the last
time: their flags are zero there. */

__global__ void remove_families (TreeLinks t, const TreeChange * list, int n)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int f = list [i].family, first = t.start [1] + (f << dimension);
  if (!t.flags [first])
    return;
  t.child [t.parent [first]] = -1;
  for (int dir = 0; dir < TREE_NGROUPS; dir++) {
    int g = t.group [dir][f];
    if (g >= 0)
      t.group [TREE_NGROUPS - 1 - dir][(g - t.start [1]) >> dimension] = -1;
  }
  for (int c = 0; c < TREE_NCHILDREN; c++)
    t.flags [first + c] = 0;
}

/* The others, new or not, one level after the other: the parents must be
   done. A new cell has no children yet, they come with the next level. */
__global__ void add_families (TreeLinks t, const TreeChange * list, int n)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int first = t.start [1] + (list [i].family << dimension);
  int parent = list [i].parent;
  t.child [parent] = first;
  for (int c = 0; c < TREE_NCHILDREN; c++) {
    int id = first + c;
    if (!t.flags [id])
      t.child [id] = -1;
    t.flags [id] = list [i].flags [c];
    t.parent [id] = parent;
    t.level [id] = t.level [parent] + 1;
    for (int d = 0; d < dimension; d++)
      t.x [d][id] = 2*t.x [d][parent] - GHOSTS +
        ((c >> (dimension - 1 - d)) & 1);
  }
}

/* The families around a family are the children of the cells around its
   parent. Each link is written both ways. If both families are new it is
   written twice, with the same value. */
__global__ void link_families (TreeLinks t, const TreeChange * list, int n)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int f = list [i].family, first = t.start [1] + (f << dimension);
  for (int dir = 0; dir < TREE_NGROUPS; dir++) {
    int nb = tree_neighbor_dir (&t, list [i].parent, dir);
    int g = nb < 0 ? -1 : t.child [nb];
    t.group [dir][f] = g;
    if (g >= 0)
      t.group [TREE_NGROUPS - 1 - dir][(g - t.start [1]) >> dimension] = first;
  }
}

/* The neighbours, for all the families, as update_nbr() in tree.c */
__global__ void update_neighbors (TreeLinks t, int nfamily)
{
  int f = blockIdx.x*blockDim.x + threadIdx.x;
  if (f >= nfamily)
    return;
  int first = t.start [1] + (f << dimension);
  if (!t.flags [first])
    return;
  for (int d = 0, step = TREE_NGROUPS/3; d < dimension; d++, step /= 3) {
    int bit = 1 << (dimension - 1 - d);
    for (int side = 0; side <= 1; side++) {
      int g = t.group [TREE_NGROUPS/2 + (side ? step : - step)][f];
      for (int c = 0; c < TREE_NCHILDREN; c++)
        t.nbr [NBR (d, side)][first + c] =
          (c & bit ? 0 : 1) == side ? first + (c ^ bit) : g < 0 ? -1 : g + (c ^ bit);
    }
  }
}

/* a larger array with the same n first values */
template <typename T> static void extend (T ** p, int n, int max)
{
  T * q;
  CUDA (cudaMalloc (&q, max*sizeof (T)));
  CUDA (cudaMemcpy (q, *p, n*sizeof (T), cudaMemcpyDeviceToDevice));
  CUDA (cudaFree (*p));
  *p = q;
}

/* room for the ids below max */
static void links_resize (TreeLinks * d, int max)
{
  int n = d->n, nfamily = (n - d->start [1]) >> dimension;
  int maxfamily = max/TREE_NCHILDREN + 1;
  extend (&d->flags, n, max);
  extend (&d->level, n, max);
  extend (&d->parent, n, max);
  extend (&d->child, n, max);
  for (int i = 0; i < dimension; i++)
    extend (&d->x [i], n, max);
  for (int i = 0; i < TREE_NGROUPS; i++)
    extend (&d->group [i], nfamily, maxfamily);
  /* the rest is written again, but not nbr on level 0 */
  for (int i = 0; i < 2*dimension; i++)
    extend (&d->nbr [i], d->start [1], max);
  for (int i = 0; i < dimension; i++)
    renew (&d->faces [i], max);
  renew (&d->leaves, max);
  renew (&d->active, max);
  d->max = max;
}

/* Gives to the links d on the card the changes of the tree since the last
   tree_commit(). d must have been up to date then. Does not call
   tree_commit(). The lists are not updated. */
static void gpu_update_links (TreeLinks * d, const Tree * t)
{
  KERNEL_ARGUMENTS (sizeof (TreeLinks) + 16);
  int start [TREE_MAX_DEPTH + 2], n = family_ids (t->pool);
  int nfamily = family_end (t->pool);
  std::vector<TreeChange> list (tree_changes (t, NULL, start));
  if (list.empty ())
    return;
  tree_changes (t, list.data (), NULL);

  if (n > d->max)
    links_resize (d, family_first (t->pool, family_max (t->pool)));
  if (n > d->n)                         /* zero: not in use */
    CUDA (cudaMemset (d->flags + d->n, 0, n - d->n));
  d->n = n;
  for (int l = 2; l < TREE_MAX_DEPTH + 2; l++)
    d->start [l] = n;                   /* as in tree_update() */

  at_least (&_links.changes, &_links.maxchanges, (int) list.size ());
  upload (_links.changes, list.data (), (int) list.size ());
  upload (d->flags, t->links.flags, t->nroot);

  int m = start [1];
  if (m > 0)
    remove_families<<<BLOCKS (m), THREADS>>> (*d, _links.changes, m);
  for (int l = 1; l <= TREE_MAX_DEPTH; l++) {
    const TreeChange * c = _links.changes + start [l];
    if ((m = start [l + 1] - start [l]) > 0) {
      add_families<<<BLOCKS (m), THREADS>>> (*d, c, m);
      link_families<<<BLOCKS (m), THREADS>>> (*d, c, m);
    }
  }
  if (nfamily > 0)
    update_neighbors<<<BLOCKS (nfamily), THREADS>>> (*d, nfamily);
  CUDA (cudaGetLastError ());
}

#endif
