#ifndef _TREE_KERNEL_H_
#define _TREE_KERNEL_H_

  /**
  # What the kernels of qcc know about the tree

  Included by the program (qcc), by the driver (nvcc) and by each kernel, which
  is compiled when the program runs (NVRTC). */

  #include "tree-range.h"

  #define TREE_THREADS 256           /* threads in a block */

  typedef struct {
    Real * data;                     /* value of scalar s: data[s*size + id] */
    long long size;
    double * reduced;                /* one value for each block and reduction */
    int nreductions;
    TreeLinks links;
    TreeRange range;
  } TreeKernel;

  #ifdef TREE_KERNEL_CODE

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
