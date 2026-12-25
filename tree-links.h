#ifndef _TREE_LINKS_H_
#define _TREE_LINKS_H_

  /**
  # The tree as a graph, for the CPU and the GPU

  Plain C: included by files compiled with gcc, qcc and nvcc. */

  #include <stdint.h>
  #include "grid-common.h"

  /* directions: nbr [NBR (d, 0)] is on the left along axis d, 1 on the right */
  #define NBR(d, side)       (2*(d) + (side))

  typedef enum
  {
    TREE_NODE_LEAF = 1,
    TREE_NODE_IS_PRUNED = 2,      /* its subtree freed: tree_prune ()        */
    TREE_NODE_HAS_CHILDREN = 4,   /* child [id] >= 0. Also true for leaves
                                     with halo children: see LEAF            */
    TREE_NODE_REFINE = 8,         /* needs refining: adapt.h                 */
    TREE_NODE_COARSEN = 16,       /* may be coarsened, with its family       */
    TREE_NODE_IS_INACTIVE = 32,   /* structure only: flags, pid, no data
                                     of this process's (tree-mpi.h)          */
    TREE_NODE_IS_HALO = 64,       /* interpolated from the coarser level     */
    TREE_NODE_IS_BOUNDARY = 128   /* ghost cell, outside the domain          */
  } TREENodeFlags;

  typedef struct {
    int n, max;                      // cells in use, cells allocated
    int start[TREE_MAX_DEPTH + 2];   // first id of each level
    int * nbr[2*dimension];          // neighbour ids, -1 if none
    int * parent, * child;           // child: first of the 2^dimension
    uint8_t * flags;                 // TREENodeFlags
    uint8_t * level;                 // for Delta, as leaves mix levels
    int * leaves, nleaves;           // ids of the leaves
  } TreeLinks;

  /**
  ## GPU functions (tree-gpu.cu)

  `d` has the same type as `h` but holds GPU addresses. It must be zero
  before the first upload. */

  #ifdef __cplusplus
  extern "C" {
  #endif

  void   gpu_links_upload   (TreeLinks * d, const TreeLinks * h);
  void   gpu_links_free     (TreeLinks * d);

  Real * gpu_field_new      (int max);            /* starts at zero */
  void   gpu_field_upload   (Real * d, const Real * h, int n);
  void   gpu_field_download (Real * h, const Real * d, int n);
  void   gpu_field_free     (Real * d);

  /* out = Laplacian of p, on the leaves only. L0: size of the domain */
  void   gpu_laplacian      (const TreeLinks * d, const Real * p, Real * out,
                             double L0);
  void   gpu_wait           (void);

  #ifdef __cplusplus
  }
  #endif

#endif
