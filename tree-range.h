#ifndef _TREE_RANGE_H_
#define _TREE_RANGE_H_

  /**
  # The cells of a loop

  Each loop of Basilisk goes through a part of the lists of TreeLinks: one or
  more pieces, one after the other. It is the same on the CPU and on the card,
  where the lists have the same order. */

  #include "tree-links.h"

  typedef enum {
    TREE_LEAVES,          /* foreach()                                       */
    TREE_FACES,           /* foreach_face(): one piece for each axis         */
    TREE_LEVEL,           /* foreach_level(): leaves and refined cells       */
    TREE_LEVEL_OR_LEAF,   /* foreach_level_or_leaf(): and the coarser leaves */
    TREE_COARSE_LEVEL,    /* foreach_coarse_level(): the refined cells       */
    TREE_HALO,            /* foreach_halo (prolongation): leaves which have
                             halo children                                   */
    TREE_GHOSTS,          /* foreach_boundary_level(): ghost cells           */
    TREE_REFINED,         /* foreach_refined_level(), foreach_to_coarsen():  */
    TREE_TO_COARSEN,      /* only in adapt_wavelet(), see tree-card.h        */
    TREE_VERTICES,        /* foreach_vertex(): not a list. On the card, see
                             _tree_vertex() in tree-kernel.h                 */
    TREE_POINT            /* a single cell                                   */
  } TreeLoop;

  #define TREE_NPIECES 3

  typedef struct {
    const int * list [TREE_NPIECES];    /* NULL: only the cell `id` */
    int n [TREE_NPIECES];
    int halo;                           /* the parents of these halo cells */
    int id;
  } TreeRange;

  TREE_FN int tree_range_size (const TreeRange * r)
  {
    return r->n [0] + r->n [1] + r->n [2];
  }

  /* The id of cell i of the range, and its piece: the axis for TREE_FACES */
  TREE_FN int tree_range_id (const TreeLinks * t, const TreeRange * r, int i,
                             int * piece)
  {
    int p = 0;
    while (p < TREE_NPIECES - 1 && i >= r->n [p])
      i -= r->n [p++];
    *piece = p;
    if (!r->list [p])
      return r->id;
    /* halo cells come by families, which are complete */
    return r->halo ? tree_parent (t, r->list [p][i << dimension]) :
      r->list [p][i];
  }

  static inline TreeRange tree_range (const TreeLinks * t, TreeLoop loop, int l)
  {
    TreeRange r = {{0}};
    if (loop == TREE_LEAVES)
      r.list [0] = t->leaves, r.n [0] = t->nleaves;
    else if (loop == TREE_FACES)
      for (int d = 0; d < dimension; d++)
        r.list [d] = t->faces [d], r.n [d] = t->nfaces [d];
    else if (l < 0 || l > TREE_MAX_DEPTH)
      ;
    else if (loop == TREE_LEVEL || loop == TREE_LEVEL_OR_LEAF) {
      r.list [0] = t->active + t->activestart [l];
      r.n [0] = t->activestart [l + 1] - t->activestart [l];
      if (loop == TREE_LEVEL_OR_LEAF)
        r.list [1] = t->leaves, r.n [1] = t->leafstart [l];
    }
    else if (loop == TREE_COARSE_LEVEL) {
      r.list [0] = t->refined + t->refinedstart [l];
      r.n [0] = t->refinedstart [l + 1] - t->refinedstart [l];
    }
    else if (loop == TREE_GHOSTS) {
      r.list [0] = t->ghost_target + t->ghoststart [l];
      r.n [0] = t->ghoststart [l + 1] - t->ghoststart [l];
    }
    else if (loop == TREE_HALO && l < TREE_MAX_DEPTH) {
      r.list [0] = t->halo + t->halostart [l + 1];
      r.n [0] = (t->halostart [l + 2] - t->halostart [l + 1]) >> dimension;
      r.halo = 1;
    }
    return r;
  }

#endif
