#ifndef _NANO_VDB_H_
#define _NANO_VDB_H_

  /**
  # Sparse lookup: (l, i, j, k) -> cell id

  One tree per refinement level l, always walked in three steps:

      top [l]  ->  middle node (16 per axis)  ->  leaf (8 per axis)  ->  id

  Links are node numbers, not pointers, so the arrays can be copied to the
  GPU as they are. "Nothing here" is NVDB_NONE everywhere.

  A node which has no cell any more is given back, and is the next one to be
  used. Without this the table would keep nodes everywhere the mesh has been.

  Indices include the ghost cells: 0 <= i < 2^l + 2*GHOSTS. */

  #include <stddef.h>
  #include "tree-cuda-common.h"

  #ifdef __CUDACC__
  #  define NVDB_FN __host__ __device__ static inline
  #else
  #  define NVDB_FN static inline
  #endif

  #define NVDB_NONE          (-1)
  #define NVDB_LEAF_BITS     3
  #define NVDB_MIDDLE_BITS   4
  #define NVDB_TOP_SHIFT     (NVDB_LEAF_BITS + NVDB_MIDDLE_BITS)
  #define NVDB_LEAF_SLOTS    (1 << (dimension*NVDB_LEAF_BITS))
  #define NVDB_MIDDLE_SLOTS  (1 << (dimension*NVDB_MIDDLE_BITS))

  #if dimension == 1
  #  define NVDB_ARGS  int i
  #  define NVDB_IDX   i
  #elif dimension == 2
  #  define NVDB_ARGS  int i, int j
  #  define NVDB_IDX   i, j
  #else
  #  define NVDB_ARGS  int i, int j, int k
  #  define NVDB_IDX   i, j, k
  #endif

  /* The nodes of one kind: how full they are, and those which are free */
  typedef struct
  {
    int * count;                     /* node in use: its slots in use. Free
                                        node: the next free one + 1, or 0      */
    int free;                        /* the first free node + 1, or 0: none    */
    int nfree;
  } NodeList;

  typedef struct
  {
    int * top [TREE_MAX_DEPTH + 1];  /* middle node numbers; NULL: empty level */
    int * middle;                    /* leaf numbers, NVDB_MIDDLE_SLOTS a node */
    int * leaf;                      /* cell ids, NVDB_LEAF_SLOTS a leaf       */
    int nmiddle, nleaf;              /* all nodes in use are below             */
    int maxmiddle, maxleaf;          /* nodes allocated                        */
    NodeList middles, leaves;        /* only for the CPU                       */

    /*
    .. fields per cell : structure of arrays (SoA), indexed by cell id, so
    .. without gaps. Scalars and general fields are kept separate as scalar
    .. indices fall in [0, NSCALAR_MAX) which is determined by basilisk's
    .. qcc compiler. They all have room for maxcell cells and grow together.
    */
    Real ** scalars;                 /* NULL: not allocated                    */
    int maxscalar;
    struct { size_t size; void * data; } * fields;
    int maxfield;
    int maxcell;
  } NanoVDB;

  /* cells per side of level l, ghosts included */
  NVDB_FN int nvdb_width (int l)
  {
    return (1 << l) + 2*GHOSTS;
  }

  /* entries per side of the top table of level l */
  NVDB_FN int nvdb_side (int l)
  {
    return (nvdb_width (l) + (1 << NVDB_TOP_SHIFT) - 1) >> NVDB_TOP_SHIFT;
  }

  NVDB_FN int nvdb_top_size (int l)
  {
    int n = 1;
    for (int d = 0; d < dimension; d++)
      n *= nvdb_side (l);
    return n;
  }

  NVDB_FN int nvdb_inside (int l, const int * x)
  {
    if (l < 0 || l > TREE_MAX_DEPTH)
      return 0;
    for (int d = 0; d < dimension; d++)
      if (x [d] < 0 || x [d] >= nvdb_width (l))
        return 0;
    return 1;
  }

  /* slots of indices x, x [0] most significant */
  NVDB_FN int nvdb_slot (const int * x, int shift, int bits)
  {
    int n = 0;
    for (int d = 0; d < dimension; d++)
      n = (n << bits) | ((x [d] >> shift) & ((1 << bits) - 1));
    return n;
  }

  NVDB_FN int nvdb_top_slot (int l, const int * x)
  {
    int n = 0;
    for (int d = 0; d < dimension; d++)
      n = n*nvdb_side (l) + (x [d] >> NVDB_TOP_SHIFT);
    return n;
  }

  NVDB_FN int nvdb_middle_slot (const int * x)
  {
    return nvdb_slot (x, NVDB_LEAF_BITS, NVDB_MIDDLE_BITS);
  }

  NVDB_FN int nvdb_leaf_slot (const int * x)
  {
    return nvdb_slot (x, 0, NVDB_LEAF_BITS);
  }

  /* the id of a cell, or NVDB_NONE. Works on the CPU and in kernels. */
  NVDB_FN int nvdb_get (const NanoVDB * m, int l, NVDB_ARGS)
  {
    int x [dimension] = { NVDB_IDX };
    if (!nvdb_inside (l, x) || !m->top [l])
      return NVDB_NONE;
    int n = m->top [l][nvdb_top_slot (l, x)];
    if (n < 0)
      return NVDB_NONE;
    n = m->middle [(size_t) n*NVDB_MIDDLE_SLOTS + nvdb_middle_slot (x)];
    if (n < 0)
      return NVDB_NONE;
    return m->leaf [(size_t) n*NVDB_LEAF_SLOTS + nvdb_leaf_slot (x)];
  }

  /* CPU only, not thread-safe */
  #ifdef __cplusplus
  extern "C" {
  #endif

  void   nvdb_init   (NanoVDB * m);
  void   nvdb_insert (NanoVDB * m, int l, NVDB_ARGS, int id); /* or replace  */
  void   nvdb_remove (NanoVDB * m, int l, NVDB_ARGS); /* and its empty nodes */
  /* id becomes nroot + to [f]*n + c, where id = nroot + f*n + c. The ids below
     nroot stay */
  void   nvdb_renumber (NanoVDB * m, int nroot, int n, const int * to);
  void   nvdb_clear  (NanoVDB * m);  /* forget all cells, keep the memory    */
  void   nvdb_free   (NanoVDB * m);
  size_t nvdb_memory (const NanoVDB * m); /* bytes in use, without the fields */

  /* Fields and scalars. Addresses change when nvdb_insert() needs more room:
     get them again after changing the mesh. The new() functions don't set the
     values. nvdb_new_scalar() returns the existing array if there is one. */
  int    nvdb_new_field     (NanoVDB * m, size_t size);  /* size of an element */
  void * nvdb_get_field     (const NanoVDB * m, int i);  /* or NULL            */
  void   nvdb_remove_field  (NanoVDB * m, int i);
  Real * nvdb_new_scalar    (NanoVDB * m, int iscalar);
  Real * nvdb_get_scalar    (const NanoVDB * m, int iscalar);  /* or NULL      */
  void   nvdb_remove_scalar (NanoVDB * m, int iscalar);

  #ifdef __cplusplus
  }
  #endif

#endif
