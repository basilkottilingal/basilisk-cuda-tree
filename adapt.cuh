/**
# Adapting the mesh

adapt_wavelet() does the same as the one of Basilisk
([tree-common.h](/src/grid/tree-common.h)), with the work shared between the
card and the CPU:

  1. error    card  boundary(), wavelet error, one decision for each cell
  2. copy           the decisions, 2 bits per cell, to the CPU
  3. mesh     CPU   tree_refine() and tree_coarsen(), with the 2:1 balance
  4. links    card  from the list of the families which have changed
  5. lists    card  leaves, halo cells, faces... (links.cuh)
  6. fill     card  the new cells, then boundary()

The fields are only on the card, and do not move: the ids do not change.

The lists of the tree on the CPU are not rebuilt, as nobody needs them here.
Call tree_update() before using them.

This file uses the tree of the CPU, and is not needed by the other kernels.
So it is not in tree-gpu.cu, but is included after it by the program:

  #include "tree-gpu.cu"
  #include "adapt.cuh"

  Tree * t = tree_new (5, 0);
  TreeLinks d = {0};
  gpu_links_upload (&d, &t->links);                // only the first time

  TreeField T = tree_field_new (&d), u = tree_field_new (&d);
  T.bc [0] = tree_dirichlet (1.);                  // right
  ...
  // refines where the error on T is larger than 0.01. T and u are updated
  adapt_wavelet (t, &d, {&T}, {0.01}, 8, 1, {&T, &u}, L0);

In Basilisk C this is adapt_wavelet ({T}, (double[]){0.01}, 8, 1, {T, u}). The
tree, its copy on the card and the size of the domain are global variables
there, and the lists of fields are written by qcc. */

#ifndef _ADAPT_CUH_
#define _ADAPT_CUH_

#include <chrono>
#include <vector>
#include "tree.h"
#include "links.cuh"
#include "loops.cuh"
#include "poisson.cuh"                              /* Bilinear */

/**
## Fields

A field with what is needed to update it: its boundary conditions, and the
size of its array, which must follow the size of the mesh. */

struct TreeField {
  Real * s;                      /* on the card, indexed by id. It moves when
                                    adapt_wavelet() needs more room */
  int max;
  TreeBC bc [2*dimension];       /* right, left, top, bottom, front, back */
};

typedef std::vector<TreeField *> TreeFields;

/* starts at zero, with symmetry conditions */
static TreeField tree_field_new (const TreeLinks * d)
{
  TreeField f;
  f.s = gpu_field_new (d->max);
  f.max = d->max;
  for (int b = 0; b < 2*dimension; b++)
    f.bc [b] = tree_neumann (0);
  return f;
}

static void tree_field_free (TreeField * f)
{
  gpu_field_free (f->s);
  f->s = NULL, f->max = 0;
}

/* Gives a field the size of the mesh, and keeps its values. adapt_wavelet()
   does it for the fields of its list. The others, for example temporary ones,
   need it before they are used again. */
static void tree_field_resize (const TreeLinks * d, TreeField * f)
{
  if (f->max >= d->max)
    return;
  Real * s = gpu_field_new (d->max);
  gpu_field_copy (s, f->s, f->max);
  gpu_field_free (f->s);
  f->s = s, f->max = d->max;
}

/**
## Error and decisions

The error of a child is the difference between its value and what is found by
interpolation from its parent. One thread does all the children of a cell, and
writes their decisions as one word: 2 bits for each child, so 16 at most. No
other thread writes this word. */

enum { ADAPT_KEEP = 0, ADAPT_REFINE = 1, ADAPT_TOO_FINE = 2 };

/* all the children are too fine: ...101010 */
#define ADAPT_ALL_TOO_FINE (0xAAAA >> (16 - 2*TREE_NCHILDREN))

#ifndef ADAPT_MAX_SCALARS
#  define ADAPT_MAX_SCALARS 16
#endif

struct WaveletFields {
  int n;
  const Real * s [ADAPT_MAX_SCALARS];
  Real max [ADAPT_MAX_SCALARS];                     /* largest error allowed */
};

/* One thread for each refined cell. A child is a bit in these sets:
   coarse: it is too coarse for one of the fields,
   just:   it is just fine for one of the fields,
   fine:   it is too fine for all of them. */
__global__ void wavelet (TreeLinks t, WaveletFields w, int maxlevel,
                         int minlevel, uint16_t * decisions)
{
  const HyperEdges & a = t.edges [TREE_RESTRICTION];
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= a.n)
    return;
  int id = a.target [i], first = a.source [0][i], level = tree_level (&t, first);
  unsigned coarse = 0, just = 0, fine = 0;

  for (int c = 0; c < TREE_NCHILDREN; c++) {
    unsigned bit = 1u << c;
    int o [dimension], source [TREE_NCHILDREN];
    for (int d = 0; d < dimension; d++)
      o [d] = (c >> (dimension - 1 - d)) & 1 ? 1 : -1;
    for (int k = 0; k < TREE_NCHILDREN; k++)
      source [k] = tree_offset (&t, id, o, k);

    for (int f = 0; f < w.n; f++) {
      const Real * s = w.s [f];
      Real sum = 0;
      for (int k = 0; k < TREE_NCHILDREN; k++) {
        Real weight = 1;
        for (int d = 0; d < dimension; d++)
          weight *= k & (1 << d) ? Real (0.25) : Real (0.75);
        sum += weight*s [source [k]];
      }
      Real e = s [first + c] - sum;
      if (e < 0)
        e = - e;
      if (e > w.max [f] && level < maxlevel)
        coarse |= bit, fine &= ~bit;
      else if ((e <= w.max [f]/Real (1.5) || level > maxlevel) &&
               !((coarse | just) & bit)) {
        if (level >= minlevel)
          fine |= bit;
      }
      else if (!(coarse & bit))
        just |= bit, fine &= ~bit;
    }

    if (!(t.flags [first + c] & TREE_NODE_LEAF)) {
      coarse &= ~bit;                               /* it is refined already */
      if (level >= maxlevel)
        fine |= bit;
    }
  }

  unsigned word = 0;
  for (int c = 0; c < TREE_NCHILDREN; c++)
    word |= (coarse >> c & 1 ? ADAPT_REFINE :
             fine >> c & 1 ? ADAPT_TOO_FINE : ADAPT_KEEP) << 2*c;
  decisions [first >> dimension] = word;
}

/**
## New cells

They are the leaves which are not in the old mesh: `was` are the old flags,
zero for the ids which were not in use. Ids which are freed are not used again
before tree_commit(), so an id is never two different cells in the old and in
the new mesh. Halo cells which are now leaves already have their value.

The parent of a new cell was a leaf of the old mesh, because of the 2:1
balance. So it had all its neighbours, halo and ghost cells included, and they
were filled by the first step. The new cells thus only read old ones, and can
all be done at the same time, whatever their level. */

struct FillNew {
  Bilinear bilinear;
  const uint8_t * was; int n;
  __device__ void operator() (const Point & p) const
  {
    if (p.id >= n || !was [p.id])
      bilinear (p);
  }
};

/**
## adapt_wavelet() */

/* nf: cells refined, also those refined only for the 2:1 balance (they are not
   counted in Basilisk). nc: cells coarsened */
struct AdaptStats { int nf, nc; };

/* The time spent in each step, in ms. They are added to what is there. */
struct AdaptTimes { double error, copy, mesh, links, lists, fill; };

/* the time since the last call. The card must have finished: a kernel would
   otherwise be counted in the next step */
struct AdaptTimer {
  std::chrono::steady_clock::time_point last;
  bool on;
  AdaptTimer (bool on) : on (on) { if (on) gpu_wait (); last = now (); }
  static std::chrono::steady_clock::time_point now (void)
  { return std::chrono::steady_clock::now (); }
  void step (double * ms)
  {
    if (on) {
      gpu_wait ();
      auto t = now ();
      *ms += std::chrono::duration<double, std::milli> (t - last).count ();
      last = t;
    }
  }
};

/* memory which is kept from one call to the next */
static struct {
  uint16_t * decisions, * host;     /* one per family; host: on the CPU */
  int max;
  uint8_t * was; int maxwas;        /* old flags */
} _adapt;

static void adapt_free (void)
{
  CUDA (cudaFree (_adapt.decisions));
  CUDA (cudaFree (_adapt.was));
  CUDA (cudaFreeHost (_adapt.host));
  memset (&_adapt, 0, sizeof (_adapt));
  links_free ();
}

/* Room for one decision for each family. They all start with "nothing to do".
   Returns the number of families */
static int decisions_new (const Tree * t)
{
  int nfamily = family_end (t->pool);
  if (nfamily > _adapt.max) {
    CUDA (cudaFree (_adapt.decisions));
    CUDA (cudaFreeHost (_adapt.host));
    _adapt.max = family_max (t->pool);
    CUDA (cudaMalloc (&_adapt.decisions, _adapt.max*sizeof (uint16_t)));
    CUDA (cudaMallocHost (&_adapt.host, _adapt.max*sizeof (uint16_t)));
  }
  CUDA (cudaMemset (_adapt.decisions, 0, nfamily*sizeof (uint16_t)));
  return nfamily;
}

static void decisions_download (int nfamily)
{
  CUDA (cudaMemcpy (_adapt.host, _adapt.decisions, nfamily*sizeof (uint16_t),
                    cudaMemcpyDeviceToHost));
}

/* Keeps the flags of the mesh as it is now, on the card */
static void keep_old_flags (const TreeLinks * d)
{
  if (d->n > _adapt.maxwas) {
    CUDA (cudaFree (_adapt.was));
    _adapt.maxwas = d->max;
    CUDA (cudaMalloc (&_adapt.was, _adapt.maxwas));
  }
  CUDA (cudaMemcpy (_adapt.was, d->flags, d->n, cudaMemcpyDeviceToDevice));
}

/**
The cells to change, from the decisions on the CPU. */

struct AdaptLists {
  std::vector<int> refine, coarsen [TREE_MAX_DEPTH + 1];

  /* A cell is coarsened if it is too fine, and if all its children are leaves
     which are too fine: all this in the old mesh */
  void set (const Tree * t, int nfamily)
  {
    const TreeLinks * h = &t->links;
    const uint16_t * decisions = _adapt.host;
    refine.clear ();
    for (int l = 0; l <= TREE_MAX_DEPTH; l++)
      coarsen [l].clear ();
    for (int f = 0; f < nfamily; f++) {
      unsigned word = decisions [f];
      if (!word)
        continue;
      int first = family_first (t->pool, f);
      if (word == ADAPT_ALL_TOO_FINE) {
        int parent = h->parent [f];
        if (parent < t->nroot)
          continue;                 /* level 0 has no error: it is kept */
        bool all = (decisions [parent >> dimension] >>
                    2*(parent & (TREE_NCHILDREN - 1)) & 3) == ADAPT_TOO_FINE;
        for (int c = 0; c < TREE_NCHILDREN; c++)
          all = all && (h->flags [first + c] & TREE_NODE_LEAF);
        if (all)
          coarsen [tree_level (h, parent)].push_back (parent);
      }
      else
        for (int c = 0; c < TREE_NCHILDREN; c++)
          if ((word >> 2*c & 3) == ADAPT_REFINE)
            refine.push_back (first + c);
    }
  }

  /* From fine to coarse, as fine cells prevent coarser ones to be coarsened.
     tree_coarsen() refuses if the 2:1 balance would be lost. Returns the number
     of cells coarsened */
  int do_coarsen (Tree * t) const
  {
    int n = 0;
    for (int l = TREE_MAX_DEPTH; l > 0; l--)
      for (int id : coarsen [l])
        n += tree_coarsen (t, id);
    return n;
  }
};

/**
* `t`, `d`: the tree, and its links on the card, which must be up to date. If
  the mesh is changed by something else than adapt_wavelet(), call
  tree_update(), gpu_links_upload() and tree_commit() before,
* `slist`, `max`: the fields which decide, and the error allowed for each,
* `maxlevel`, `minlevel`: the limits for the level of the leaves,
* `list`: the fields to update on the new mesh. They must include those of
  `slist`. If it is empty, `slist` is used,
* `L0`: the size of the domain,
* `times`: if it is given, the steps are timed. The card and the CPU then wait
  for each other after each step.

On return all the cells of the fields of `list` are filled, as by
boundary(). */

static AdaptStats adapt_wavelet (Tree * t, TreeLinks * d,
                                 const TreeFields & slist,
                                 const std::vector<double> & max,
                                 int maxlevel, int minlevel,
                                 TreeFields list, double L0,
                                 AdaptTimes * times = NULL)
{
  AdaptStats st = {0, 0};
  AdaptTimes unused = {}, * ms = times ? times : &unused;
  if (list.empty ())
    list = slist;
  if (slist.size () > ADAPT_MAX_SCALARS || slist.size () != max.size () ||
      family_ids (t->pool) != d->n || tree_changes (t, NULL, NULL)) {
    fprintf (stderr, "adapt_wavelet: %s\n",
             slist.size () > ADAPT_MAX_SCALARS ? "too many fields" :
             slist.size () != max.size () ? "one error is needed per field" :
             "the links on the card are not those of the tree");
    exit (1);
  }
  if (minlevel < 1)
    minlevel = 1;
  if (maxlevel > TREE_MAX_DEPTH)
    maxlevel = TREE_MAX_DEPTH;
  AdaptTimer timer (times != NULL);

  /* 1. error */
  for (TreeField * f : list)
    gpu_boundary (d, f->s, f->bc, L0);
  int nrefined = d->edges [TREE_RESTRICTION].n;
  if (nrefined == 0)                /* only level 0: no error can be computed */
    return st;
  int nfamily = decisions_new (t);
  WaveletFields w;
  w.n = slist.size ();
  for (int i = 0; i < w.n; i++)
    w.s [i] = slist [i]->s, w.max [i] = max [i];
  wavelet<<<BLOCKS (nrefined), THREADS>>> (*d, w, maxlevel, minlevel,
                                           _adapt.decisions);
  CUDA (cudaGetLastError ());
  timer.step (&ms->error);

  /* 2. copy */
  decisions_download (nfamily);
  timer.step (&ms->copy);

  /* 3. mesh */
  AdaptLists lists;
  lists.set (t, nfamily);
  for (int id : lists.refine)
    tree_refine (t, id);            /* or not, if the balance already did it */
  st.nc = lists.do_coarsen (t);
  timer.step (&ms->mesh);
  if (tree_changes (t, NULL, NULL) == 0)
    return st;                      /* the mesh is the same */

  /* 4. links. The old flags are kept, on the card */
  int n = d->n, nleaves = d->nleaves;
  keep_old_flags (d);
  gpu_update_links (d, t);
  timer.step (&ms->links);

  /* 5. lists */
  gpu_update_lists (d);
  st.nf = (d->nleaves - nleaves)/(TREE_NCHILDREN - 1) + st.nc;
  timer.step (&ms->lists);

  /* 6. fill. Coarsened cells already have the average of their children, from
     the first step */
  for (TreeField * f : list) {
    tree_field_resize (d, f);
    foreach_leaf (d, L0, FillNew { { f->s }, _adapt.was, n });
    gpu_boundary (d, f->s, f->bc, L0);
  }
  tree_commit (t);
  timer.step (&ms->fill);
  return st;
}

#endif
