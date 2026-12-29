#ifndef _TREE_KERNEL_H_
#define _TREE_KERNEL_H_

  /**
  # What the kernels of qcc know about the tree

  Included by the program (qcc), by the driver (nvcc) and by each kernel, which
  is compiled when the program runs (NVRTC). */

  #include "tree-range.h"

  typedef struct {
    Real * data;                     /* value of scalar s: data[s*size + id] */
    long long size;
    double * reduced;                /* one value for each block and reduction */
    int nreductions;
    TreeLinks links;
    TreeRange range;
  } TreeKernel;

  /* foreach_region(): regular points in a box. In double, to find the same leaves
     as locate() */
  typedef struct {
    double start [3], width [3];     /* the box */
    double origin [3], L0;           /* the domain */
    int n [3];
    /* for a first test, in float. Along each axis, with X the position between 0 and 1
       in the domain, X*scale + offset is the number of the point there. If the box
       has no width there is no such number, and offset is the X of all the points */
    float scale [3], offset [3], margin [3];
  } TreeRegion;

  static inline void tree_region_init (TreeRegion * r)
  {
    for (int d = 0; d < 3; d++) {
      double x = r->origin [d] - r->start [d], w = r->width [d];
      double scale = w == 0. ? 0. : r->L0/w*r->n [d];
      double offset = w == 0. ? - x/r->L0 : x/w*r->n [d] - 0.5;
      double size = (scale < 0. ? - scale : scale) + (offset < 0. ? - offset : offset);
      r->scale [d] = scale, r->offset [d] = offset;
      /* more than the rounding of float */
      r->margin [d] = 1e-6*(size + 1.) + (w == 0. ? 0. : 0.01);
    }
  }

  #ifdef TREE_KERNEL_CODE

  /**
  ## Points of foreach_region()

  The kernel runs on the leaves, and each one does the points which are inside it.
  A point is always in one leaf only, also between two leaves: its position does not
  depend on the leaf, and multiplying by 1 << level is exact. */

  /* The position of point i. No fused multiply-add: the CPU does not do it */
  static __forceinline__ double _region_position (const TreeRegion * r, int d,
                                                  int i)
  {
    return __dadd_rn (r->start [d], __dmul_rn (r->width [d]/r->n [d], i + 0.5));
  }

  /* As in locate(). cell: the index of the leaf, without the ghost cells */
  static __forceinline__ bool _region_inside (const TreeRegion * r, int d,
                                              double x, int cell, int level)
  {
    return floor ((x - r->origin [d])/r->L0*(1 << level)) == cell;
  }

  /* first and last: the points which can be in the leaf. False if there are none.
     This rejects most of the leaves, so it is only in float: double is slow on many
     cards. The margin can give too many points: _region_inside() decides */
  static __forceinline__ bool _region_points (const TreeRegion * r, int d,
                                              int cell, int level,
                                              int * first, int * last)
  {
    float size = 1.f/(1 << level), x = cell*size, margin = r->margin [d];
    *first = 0, *last = r->n [d] - 1;
    if (r->scale [d] == 0.f)                        /* all at the same place */
      return r->offset [d] >= x - margin && r->offset [d] <= x + size + margin;
    float a = x*r->scale [d] + r->offset [d], b = a + size*r->scale [d];
    /* a box can also go from right to left */
    float low = ceilf (fminf (a, b) - margin), high = floorf (fmaxf (a, b) + margin);
    if (low > high || low > (float) *last || high < 0.f)
      return false;
    if (low > 0.f)
      *first = (int) low;
    if (high < (float) *last)
      *last = (int) high;
    return true;
  }

  /**
  ## Cells of foreach_boundary()

  The kernel runs on all the ghost cells. Returns the leaf beside this one, on the
  given side (right, left, top...), or -1: for another side, a corner, the second
  layer, or if the cell inside is refined. Each leaf is found once. */

  static __forceinline__ int _boundary_leaf (const TreeLinks * t, int ghost,
                                             int side)
  {
    uint8_t crossed;
    int id = tree_mirror (t, ghost, &crossed);
    return id >= 0 && crossed == 1 << side && (t->flags [id] & TREE_NODE_LEAF) &&
      tree_beside (t, id, side/2, !(side & 1)) == ghost ? id : -1;
  }

  /**
  ## Vertices

  Vertex id is the lower left corner of cell id: a corner of the 2^dimension cells on
  its left. It exists if one of them is a leaf. The kernel of foreach_vertex() runs on
  all the cells, also the halo and ghost cells, and each one only does its own vertex:
  no other thread can write there.

  On level 0, only the root can be a leaf. Along a periodic axis its two corners are
  the same vertex, which belongs to the root, and not to its copies (copies: true to
  find these too). */

  static __forceinline__ bool _tree_vertex (const TreeLinks * t, int id, bool copies)
  {
    if (id < 0 || !t->flags [id])
      return false;
    if (id < TREE_NLEVEL0) {
      if (!(t->flags [TREE_ROOT_ID] & TREE_NODE_LEAF))
        return false;
      for (int d = 0; d < dimension; d++) {
        int i = tree_x (t, id, d) - GHOSTS;
        if (i != 0 && !(t->periodic & (1 << d) ? copies : i == 1))
          return false;
      }
      return true;
    }
    for (int c = 0; c < TREE_NCHILDREN; c++) {
      int o [dimension];
      for (int d = 0; d < dimension; d++)
        o [d] = - (c >> (dimension - 1 - d) & 1);
      int leaf = tree_offset (t, id, o, (1 << dimension) - 1);
      if (leaf >= 0 && (t->flags [leaf] & TREE_NODE_LEAF))
        return true;
    }
    return false;
  }

  /**
  ## Cells

  A cell is found from another one: the only thing which changes is `id`. When
  the offsets are constants, which is nearly always the case, the compiler
  removes the tests, and only one of the three cases is left. */

  static __forceinline__ int _tree_at (const TreeLinks * t, int id,
                                       int i, int j, int k)
  {
    if (i == 0 && j == 0 && k == 0)
      return id;
    if (id < 0)
      return -1;
    if (j == 0 && k == 0 && (i == 1 || i == -1))
      return tree_beside (t, id, 0, i > 0);
  #if dimension > 1
    if (i == 0 && k == 0 && (j == 1 || j == -1))
      return tree_beside (t, id, 1, j > 0);
  #endif
  #if dimension > 2
    if (i == 0 && j == 0 && (k == 1 || k == -1))
      return tree_beside (t, id, 2, k > 0);
    return tree_neighbor (t, id, i, j, k);
  #elif dimension > 1
    return tree_neighbor (t, id, i, j);
  #else
    return tree_neighbor (t, id, i);
  #endif
  }

  /* fine(): offsets from the first child, -2 to 3 */
  static __forceinline__ int _tree_fine (const TreeLinks * t, int id,
                                         int i, int j, int k)
  {
    int first = id < 0 ? -1 : t->child [id];
    if (first < 0)
      return -1;
  #if dimension == 1
    return (i & ~1) == 0 ? first + i : tree_neighbor (t, first, i);
  #elif dimension == 2
    return ((i | j) & ~1) == 0 ? first + 2*i + j :
      tree_neighbor (t, first, i, j);
  #else
    return ((i | j | k) & ~1) == 0 ? first + 4*i + 2*j + k :
      tree_neighbor (t, first, i, j, k);
  #endif
  }

  static __forceinline__ int _tree_coarse (const TreeLinks * t, int id,
                                           int i, int j, int k)
  {
    return id < 0 ? -1 : _tree_at (t, tree_parent (t, id), i, j, k);
  }

  /* 0: inside the domain, along this axis. 1 or 2: this distance on the left of
     it. -1 or -2: on the right */
  static __forceinline__ int _tree_outside (const TreeLinks * t, int i, int level,
                                            int axis)
  {
    int n = 1 << level;
    i -= GHOSTS;
    if (t->periodic & (1 << axis))
      return 0;
    return i < 0 ? - i : i >= n ? n - 1 - i : 0;
  }

  /* `cell` in Basilisk. Here neighbors and pid are only correct as tests:
     neighbors > 0 and pid < 0 */
  typedef struct { int flags, neighbors, pid; } Cell;

  static __forceinline__ Cell _tree_cell (const TreeLinks * t, int id)
  {
    Cell c = { 0, 0, 0 };
    if (id >= 0) {
      int f = t->flags [id];
      c.neighbors = t->child [id] >= 0;
      c.pid = f & TREE_NODE_IS_BOUNDARY ? -1 : 0;
      if (f & TREE_NODE_LEAF)
        c.flags = 3;                                       /* active|leaf */
      else if (f && tree_is_refined (f))
        c.flags = 1;
      /* copies of the root */
      if (id < TREE_NLEVEL0 && c.pid < 0) {
        int out = 0;
        for (int d = 0; d < dimension; d++)
          out |= _tree_outside (t, tree_x (t, id, d), 0, d);
        if (!out) {
          f = t->flags [TREE_ROOT_ID];
          c.pid = 0, c.flags = f & TREE_NODE_LEAF ? 3 : 1;
        }
      }
  #ifdef TREE_VERTEX_FLAG                        /* only if the loop uses is_vertex() */
      if (_tree_vertex (t, id, true))
        c.flags |= 1 << 3;                                 /* vertex */
  #endif
    }
    return c;
  }

  /**
  ## Reductions

  Each block reduces its own values, and the CPU does the rest: one number for
  256 cells. Sums are always in double precision. */

  template <char OP>
  static void _tree_reduce (double v, const TreeKernel * k, int which)
  {
    __shared__ double a [TREE_THREADS];
    int me = threadIdx.x;
    a [me] = v;
    for (int s = TREE_THREADS/2; s > 0; s /= 2) {
      __syncthreads ();
      if (me < s)
        a [me] = OP == '+' ? a [me] + a [me + s] :
          OP == 'm' ? fmin (a [me], a [me + s]) : fmax (a [me], a [me + s]);
    }
    if (me == 0)
      k->reduced [blockIdx.x*k->nreductions + which] = a [0];
    __syncthreads ();
  }

  #endif

#endif
