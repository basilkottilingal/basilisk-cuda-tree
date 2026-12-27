#ifndef _TREE_H_
#define _TREE_H_

  #include "grid-common.h"
  #include "nano-vdb.h"
  #include "tree-links.h"           /* TreeLinks, TREENodeFlags */

  #define TREE
  #define BALANCE_2_1      1

  #define TREE_NCHILDREN   (1 << dimension)

  #if dimension == 1
    # define IJK           i
    # define IJKargs       i
    # define TREE_ROOT     0, 0
  #elif dimension == 2
    # define IJK           i, j
    # define IJKargs       i, int j
    # define TREE_ROOT     0, 0, 0
  #else
    # define IJK           i, j, k
    # define IJKargs       i, int j, int k
    # define TREE_ROOT     0, 0, 0, 0
  #endif
  #define IJKL             IJK, level
  #define IJKLargs         IJKargs, int level

  typedef struct
  {
    int IJKL;
  } Index;

  #if dimension == 1
    #define tree_is_allocated(i, level)                           \
      (nvdb_get (m, i, level) >= 0)
  #elif dimension == 2
    #define tree_is_allocated(i, j, level)                        \
      (nvdb_get (m, i, j, level) >= 0)
  #else
    #define tree_is_allocated(i, j, k, level)                     \
      (nvdb_get (m, i, j, k, level) >= 0)
  #endif

  #define tree_has_children(n)                                    \
    (((n)->flags & TREE_NODE_HAS_CHILDREN) &&                     \
    !((n)->flags & TREE_NODE_IS_PRUNED))

  /* fixme : may reuse the morton_curve() for other uses.
  .. In basilisk you can use macro2*/  
  void morton_curve (const NanoVDB * m, Index root)
  {
    struct mstack { Index p; int visited; }
      stack [TREE_NCHILDREN * TREE_MAX_DEPTH + 1];
    int depth = 0, visited = 0;
    Index cur = root;
    if (index_is_allocated (cur))
      for (;;)
      {
        while (!visited)
        {
          TREENode * n = index_node (cur);
          if (!tree_has_children (n))
            break;
          stack [depth++] = (struct mstack) {cur, 1};
          for (int c = TREE_NCHILDREN - 1; c > 0; c--)
            stack [depth++] = (struct mstack) {index_child (cur, c), 0};
          cur = index_child (cur, 0);
        }
        do {
          INDEX_UNPACK (cur);
          TREE_NODE_ENV ();
        } while (0);
        if (!depth)
          break;
        depth--;
        cur     = stack [depth].p;
        visited = stack [depth].visited;
      }
  }
  
#endif
