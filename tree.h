#ifndef _TREE_H_
#define _TREE_H_

  /**
  # A cell-based tree, on the CPU

  The same mesh as grid/tree.h of Basilisk: 2:1 balance across faces, edges
  and corners, halo cells and ghost cells. This is another implementation, so
  the two cannot be included in the same file.

      Tree * t = tree_new (3, 0);              // 2^3 cells along each axis
      int T = tree_scalar_new (t);

      int first = tree_refine (t, id);         // the ids of the children are
                                               // first, first + 1, ...
      tree_update (t);                         // after changing the mesh,
      tree_foreach_leaf (t, id)                // before using the lists
        t->data [T][id] = 0.;

      gpu_links_upload (&d, &t->links);        // the kernels use t->links
      tree_commit (t);
      ...
      tree_free (t);

  Ids come from a pool of families (family-pool.h). The id of a cell does not
  change while the cell exists. When a cell is removed its id is given again,
  but only after tree_commit().

  Everything is an array indexed by id. The arrays move when the pool grows:
  do not keep a copy of their addresses when calling tree_refine().

  Values: links.flags is 0 for the ids which are not in use. */

  #include <stdint.h>
  #include "tree-cuda-common.h"
  #include "nano-vdb.h"
  #include "tree-links.h"           /* TreeLinks, tree_neighbor() */
  #include "family-pool.h"

  #ifndef TREE_MAX_SCALARS
  #  define TREE_MAX_SCALARS 128
  #endif

  typedef struct _Tree Tree;

  /* sets the scalar s in the children of cell id, which was just refined */
  typedef void (* TreeRefine)  (Tree * t, int id, int s);
  /* sets the scalar s in cell id, before its children are removed */
  typedef void (* TreeCoarsen) (Tree * t, int id, int s);

  struct _Tree {
    FamilyPool * pool;
    NanoVDB lookup;                  /* (level, i, j, k) -> id               */
    TreeLinks links;                 /* links, flags, indices and lists      */
    uint8_t * nrefined;              /* how many of the 3^d cells around this
                                        one (included) are refined. A cell has
                                        children if and only if this is > 0  */
    uint8_t * changed;               /* per family: see tree_changes()       */
    int nroot;                       /* TREE_NLEVEL0: the ids of level 0     */
    int root;                        /* TREE_ROOT_ID                            */
    int cell [TREE_NLEVEL0];         /* level 0: the cell itself, or the one of
                                        which it is a copy: see tree-links.h */
    int periodic;                    /* bit d is set: periodic along axis d  */
    int dirty;                       /* the lists must be rebuilt            */
    int * order, maxorder;           /* for tree_update()                    */

    Real * data [TREE_MAX_SCALARS];  /* data [s][id]. NULL: s is not used    */
    TreeRefine  refine  [TREE_MAX_SCALARS];
    TreeCoarsen coarsen [TREE_MAX_SCALARS];
    int maxscalar;                   /* all are below this one               */
  };

  /**
  ## Indices

  They include the ghost cells: GHOSTS <= i < GHOSTS + 2^level inside the
  domain. The last axis is the fastest one in the order of the children. */

  typedef struct
  {
    int IJKL;
  } Index;

  static inline Index index_child (Index p, int c)
  {
    Index q = p;
    q.level = p.level + 1;
    q.i = 2*p.i - GHOSTS + ((c >> (dimension - 1)) & 1);
    #if dimension > 1
    q.j = 2*p.j - GHOSTS + ((c >> (dimension - 2)) & 1);
    #endif
    #if dimension > 2
    q.k = 2*p.k - GHOSTS + (c & 1);
    #endif
    return q;
  }

  static inline Index index_parent (Index p)
  {
    p.level--;
    p.i = (p.i + GHOSTS) >> 1;
    #if dimension > 1
    p.j = (p.j + GHOSTS) >> 1;
    #endif
    #if dimension > 2
    p.k = (p.k + GHOSTS) >> 1;
    #endif
    return p;
  }

  static inline Index tree_index (const Tree * t, int id)
  {
    Index p;
    p.level = tree_level (&t->links, id);
    p.i = tree_x (&t->links, id, 0);
    #if dimension > 1
    p.j = tree_x (&t->links, id, 1);
    #endif
    #if dimension > 2
    p.k = tree_x (&t->links, id, 2);
    #endif
    return p;
  }

  /* the id of a cell, or -1 */
  static inline int tree_get (const Tree * t, Index p)
  {
    #if dimension == 1
    return nvdb_get (&t->lookup, p.level, p.i);
    #elif dimension == 2
    return nvdb_get (&t->lookup, p.level, p.i, p.j);
    #else
    return nvdb_get (&t->lookup, p.level, p.i, p.j, p.k);
    #endif
  }

  /* the neighbour in direction dir: 0 <= dir < TREE_NGROUPS, the last axis is
     the fastest one, and TREE_NGROUPS/2 is the cell itself */
  TREE_FN int tree_neighbor_dir (const TreeLinks * h, int id, int dir)
  {
    #if dimension == 1
    return tree_neighbor (h, id, dir - 1);
    #elif dimension == 2
    return tree_neighbor (h, id, dir/3 - 1, dir % 3 - 1);
    #else
    return tree_neighbor (h, id, dir/9 - 1, dir/3 % 3 - 1, dir % 3 - 1);
    #endif
  }

  #ifdef __cplusplus
  extern "C" {
  #endif

  /**
  ## Mesh */

  Tree * tree_new     (int level, int periodic);  /* periodic: see Tree */
  void   tree_free    (Tree * t);

  /* BGHOSTS of the library. The program must not have more: its last layer would
     not be in the lists, and never get a value */
  int    tree_bghosts (void);

  /* Refines a leaf, and first the coarser cells around it if the balance
     requires it. Returns the first child, or -1 if this is not possible: not a
     leaf, or level TREE_MAX_DEPTH. The coarse values must be known around
     the cell, halo and ghost cells included: see tree_boundary(). */
  int    tree_refine  (Tree * t, int id);

  /* Removes the children of a cell, which becomes a leaf. Returns 0 if this
     is not possible: the cell is not refined, or there are cells which are
     too fine in it or around it. */
  int    tree_coarsen (Tree * t, int id);

  /* The same, but only the mesh: nothing is checked, not even the balance, and
     the values are not set. For those who do this themselves: tree-grid.h.
     The families given or taken are the children of the 3^d cells around id. */
  int    tree_split   (Tree * t, int id);
  void   tree_merge   (Tree * t, int id);

  /* Rebuilds the lists, if the mesh has changed. The links, and thus
     tree_neighbor(), are always up to date. */
  void   tree_update  (Tree * t);

  /* The ids which were freed can be given again. To be called when nobody
     uses the old mesh any more, for example once the card has the new one.
     tree_changes() gives the changes until then. */
  void   tree_commit  (Tree * t);

  /* What the card needs to follow the changes of the mesh since the last
     tree_commit(): all the families which are new, removed, or whose flags are
     different. The rest can be found from this.

     In the list, start [0] to start [1] - 1 are the families removed, and
     start [l] to start [l + 1] - 1 those of level l. start has TREE_MAX_DEPTH
     + 2 values. Returns the number of families. list and start can be NULL */
  typedef struct {
    int family;
    int parent;                      /* id, or -1: the family is removed */
    uint8_t flags [TREE_NCHILDREN];
  } TreeChange;

  int    tree_changes (const Tree * t, TreeChange * list, int * start);

  /**
  Adapting mixes the ids: new families take the place of old ones, anywhere.
  Neighbours are then far apart in memory, which is slow for large meshes.

  tree_order() gives the best order: by level, then along a z-order curve
  within each level. Family order [f] should have the number f. Returns the
  number of families. tree_renumber() gives them these numbers, without holes,
  and moves the scalars of the tree. order can be NULL: it then calls
  tree_order(). All the ids change, except those of level 0.

  Call tree_commit() before, and tree_update() after. If the mesh is also on the
  card, use gpu_renumber() instead (renumber-cuda.h). */
  int    tree_order    (const Tree * t, int * order);
  void   tree_renumber (Tree * t, const int * order);

  /* Checks the whole tree, after tree_update(). Returns the number of errors.
     Slow: for tests */
  long   tree_errors   (const Tree * t);

  /**
  ## Scalars

  The values of a new scalar are not set. When cells are created they start at
  zero, then tree_refine() sets those of the new leaves: by default with a
  bilinear interpolation. tree_coarsen() uses the average. */

  int    tree_scalar_new  (Tree * t);             /* or -1: too many of them */
  void   tree_scalar_free (Tree * t, int s);

  void   tree_refine_bilinear  (Tree * t, int id, int s);
  void   tree_refine_injection (Tree * t, int id, int s);
  void   tree_coarsen_average  (Tree * t, int id, int s);

  /* Fills all the cells from the leaves, as gpu_boundary() does on the card.
     On a uniform mesh boundary() of Basilisk only fills the finest level. */
  void   tree_boundary (Tree * t, int s, const TreeBC * bc, double L0);

  /* The cell after id, parents before their children, or -1 */
  int    tree_next (const Tree * t, int id);

  #ifdef __cplusplus
  }
  #endif

  /**
  ## Iterators

  `id` is declared by the iterator. Do not change the mesh in the loop. All but
  the last three use the lists: call tree_update() first. */

  #define tree_foreach_range(list, from, to, id)                            \
    for (int id##_e = (from), id; id##_e < (to) &&                          \
           (id = (list) [id##_e], 1); id##_e++)

  #define tree_foreach_leaf(t, id)                                          \
    tree_foreach_range ((t)->links.leaves, 0, (t)->links.nleaves, id)

  /* leaves and refined cells of level l */
  #define tree_foreach_level(t, l, id)                                      \
    tree_foreach_range ((t)->links.active, (t)->links.activestart [l],      \
                        (t)->links.activestart [(l) + 1], id)

  /* the same, and the leaves of the coarser levels */
  #define tree_foreach_level_or_leaf(t, l, id)                              \
    for (int id##_e = 0, id;                                                \
         id##_e < (t)->links.leafstart [l] +                                \
           (t)->links.activestart [(l) + 1] - (t)->links.activestart [l] && \
           (id = id##_e < (t)->links.leafstart [l] ?                        \
            (t)->links.leaves [id##_e] :                                    \
            (t)->links.active [(t)->links.activestart [l] + id##_e -        \
                               (t)->links.leafstart [l]], 1); id##_e++)

  #define tree_foreach_halo(t, l, id)                                       \
    tree_foreach_range ((t)->links.halo, (t)->links.halostart [l],          \
                        (t)->links.halostart [(l) + 1], id)

  /* the face on the left of cell id, along axis d */
  #define tree_foreach_face(t, d, id)                                       \
    tree_foreach_range ((t)->links.faces [d], 0, (t)->links.nfaces [d], id)

  /* the 2^d children of cell p */
  #define tree_foreach_child(t, p, id)                                      \
    for (int id = (t)->links.child [p], id##_c = 0;                         \
         id >= 0 && id##_c < TREE_NCHILDREN; id##_c++, id++)

  /* the cells which exist among the 3^d ones around p, p included */
  #define tree_foreach_neighbor(t, p, id)                                   \
    for (int id##_d = 0, id; id##_d < TREE_NGROUPS; id##_d++)               \
      if ((id = tree_neighbor_dir (&(t)->links, p, id##_d)) >= 0)

  /* leaves and refined cells, parents before their children, along a Morton
     curve */
  #define tree_foreach_cell(t, id)                                          \
    for (int id = (t)->root; id >= 0; id = tree_next (t, id))

#endif
