#ifndef _TREE_LINKS_H_
#define _TREE_LINKS_H_

  /**
  # The tree as a graph, for the CPU and the GPU

  Plain C: included by files compiled with gcc, qcc and nvcc. */

  #include <stdint.h>
  #include "tree-cuda-common.h"

  /**
  ## Hyperedges

  A hyperedge is one cell to write (the target) and all the cells it is
  computed from (the sources). There is one cache of hyperedges for each kind
  of operation, sorted by the level of the target. Those of level l are
  start[l] <= e < start[l+1], and can all be done at the same time.

  Edge e reads the cells source[w][e] + r, for 0 <= w < width, 0 <= r < run.

  kind         | target               | width | run | sources
  -------------|----------------------|-------|-----|--------------------------
  RESTRICTION  | refined cell         | 1     | 2^d | its children
  PROLONGATION | halo cell            | 2^d   | 1   | parent and its neighbours
  BOUNDARY     | ghost cell           | 1     | 1   | cell inside the domain
  FLUX + d     | coarse face, axis d  | 2^d/2 | 1   | its fine faces

  For FLUX, target and sources are faces: see `faces` in TreeLinks.

  Prolongation: source w is the parent, moved by one cell towards the target
  along x if w & 1, y if w & 2, z if w & 4. The weight of bilinear
  interpolation is thus 3^(d - number of bits of w)/4^d: 27, 9, 9, 3, ...

  Boundary: bit b of side[e] is set if boundary b of Basilisk (right, left,
  top, bottom, front, back) is crossed: one for faces, two or three for edges
  and corners. If f_b(s) is the condition on side b, the ghost value is

      sum of f_b(s) - (number of sides - 1)*s

  Order, as in Basilisk: restriction from fine to coarse, then for each level
  from coarse to fine, prolongation and after it boundary. */

  typedef enum
  {
    TREE_RESTRICTION, TREE_PROLONGATION, TREE_BOUNDARY,
    TREE_FLUX,                             /* one for each axis: TREE_FLUX + d */
    TREE_NEDGES = TREE_FLUX + dimension
  } TreeEdgeKind;

  typedef struct {
    int n, max;                      // edges in use, edges allocated
    int width, run;
    int start[TREE_MAX_DEPTH + 2];   // first edge of each level
    int * target;
    int * source[TREE_NCHILDREN];    // only the first `width` are used
    uint8_t * side;                  // for TREE_BOUNDARY, NULL for the others
  } HyperEdges;

  /**
  ## Level 0

  It has the root cell, two layers of ghost cells, and one more layer on the
  right which is never used (flags 0). The indices thus go from 0 to 5 along
  each axis, instead of 4, and make 3^dimension groups of siblings, as on the
  other levels: tree_neighbor() does not need to know the level.

      index:   0 1 | 2 3 | 4 5         r: root, g: ghost cells
               g g | r g | g -         -: not used

  Along the axes which are periodic the ghost cells are copies of the root:
  they have the same child, and boundary() gives them the same value. On the
  other levels the groups on the two sides are simply neighbours. */

  #define TREE_NLEVEL0  (TREE_NGROUPS << dimension)          /* ids of level 0 */
  #define TREE_ROOT_ID  ((TREE_NGROUPS/2) << dimension)      /* id of the root */

  typedef struct {
    int n, max;                      // cells in use, cells allocated
    int periodic;                    // bit d: periodic along axis d
    int start[TREE_MAX_DEPTH + 2];   // first id of each level
    int * child;                     // first of the 2^dimension, or -1
    uint8_t * flags;                 // TREENodeFlags

    /* one value for each family of 2^dimension siblings, at id >> dimension */
    int * group[TREE_NGROUPS];       // see tree_neighbor()
    int * parent;                    // see tree_parent()
    uint8_t * level;                 // see tree_level()
    uint16_t * x[dimension];         // i, j, k of the first one: see tree_x()

    int * leaves, nleaves;           // ids of the leaves, by level
    int leafstart[TREE_MAX_DEPTH + 2]; // first entry in leaves of each level
    int * active, nactive;           // leaves and refined cells, by level
    int activestart[TREE_MAX_DEPTH + 2];
    int * faces[dimension];          // faces of the leaves: the face on the
    int nfaces[dimension];           // left of cell id, along each axis
    HyperEdges edges[TREE_NEDGES];   // one cache for each TreeEdgeKind
    int * halo, nhalo;               // ids of the halo cells, by level: the
                                     // targets of TREE_PROLONGATION
    int halostart[TREE_MAX_DEPTH + 2]; // first entry in halo of each level
  } TreeLinks;

  /* A cell with children in use, not only halo ones */
  TREE_FN int tree_is_refined (uint8_t flags)
  {
    return !(flags & (TREE_NODE_LEAF | TREE_NODE_IS_HALO |
                      TREE_NODE_IS_BOUNDARY));
  }

  /**
  ## What the siblings share

  The level, the parent and the indices are stored once per family. The first
  index of a family is always even, 2*i - GHOSTS, so the last bit of the index
  of a cell is known without reading it: tree_half(). */

  TREE_FN int tree_level (const TreeLinks * t, int id)
  {
    return t->level[id >> dimension];
  }

  /* -1 on level 0 */
  TREE_FN int tree_parent (const TreeLinks * t, int id)
  {
    return t->parent[id >> dimension];
  }

  /* Which half of its parent the cell is in, along axis d: 0 on the left, 1 on
     the right. In Basilisk child.x is -1 or 1 */
  TREE_FN int tree_half (int id, int d)
  {
    return (id >> (dimension - 1 - d)) & 1;
  }

  /* i, j or k, ghost cells included: x = (i - GHOSTS + 0.5)*Delta + X0 */
  TREE_FN int tree_x (const TreeLinks * t, int id, int d)
  {
    return t->x[d][id >> dimension] + tree_half (id, d);
  }

  /* A face field: x[d][id] is the face on the left of cell id along axis d */
  typedef struct { Real * x[dimension]; } FaceField;

  /**
  ## Neighbours up to two cells away, diagonals included

  The id of the cell at (dx, dy, dz) from cell id, on the same level, or -1.
  Each offset is between -2 and 2. From a ghost cell of level 0 it can also be
  one of the cells which are not used: their flags are 0.

  The 2^d siblings have consecutive ids and are two cells wide, so such a
  step ends in the same group of siblings, or in one which touches it.
  group[][g] are the first ids of the 3^d groups around group g. */

  TREE_FN int tree_neighbor (const TreeLinks * t, int id, TREE_DARGS)
  {
    const int o[] = { TREE_DIDX };
    int c = id & (TREE_NCHILDREN - 1), dir = 0, sibling = 0;
    for (int d = 0; d < dimension; d++) {
      int a = ((c >> (dimension - 1 - d)) & 1) + o[d];    /* from -2 to 3 */
      dir = 3*dir + (a >> 1) + 1;                 /* group on the left: 0 */
      sibling = 2*sibling + (a & 1);
    }
    int first = t->group[dir][id >> dimension];
    return first < 0 ? -1 : first + sibling;
  }

  /* The next cell along axis d: on its left (side 0) or on its right (side 1).
     The same as tree_neighbor(), but faster when nothing else is needed: half of
     these cells are siblings, and then nothing is read. */
  TREE_FN int tree_beside (const TreeLinks * t, int id, int d, int side)
  {
    int e = dimension - 1 - d, bit = 1 << e, step = e == 0 ? 1 : e == 1 ? 3 : 9;
    if (((id >> e) & 1) != side)                    /* 0: it is on the left */
      return id ^ bit;
    int first = t->group[TREE_NGROUPS/2 + (side ? step : - step)]
      [id >> dimension];
    return first < 0 ? -1 : first + ((id ^ bit) & (TREE_NCHILDREN - 1));
  }

  /* The cell at offset o from cell id, only along the axes which are in `axes`:
       bit d for axis d */
  TREE_FN int tree_offset (const TreeLinks * h, int id, const int * o, int axes)
  {
  #define TREE_O(d) (axes & (1 << (d)) ? o [d] : 0)
  #if dimension == 1
    return tree_neighbor (h, id, TREE_O (0));
  #elif dimension == 2
    return tree_neighbor (h, id, TREE_O (0), TREE_O (1));
  #else
    return tree_neighbor (h, id, TREE_O (0), TREE_O (1), TREE_O (2));
  #endif
  #undef TREE_O
  }

  /* The cell inside the domain which gives its value to the ghost cell id, and
     the sides crossed, or -1 if it is too far. As in box_boundary_level() of
     Basilisk, but without mask(). On level 0 it is always the root, also for
     its copies: they cross no side. */
  TREE_FN int tree_mirror (const TreeLinks * h, int id, uint8_t * side)
  {
    int o [dimension], axes = 0, distance = 0, n = 1 << tree_level (h, id);
    *side = 0;
    for (int d = 0; d < dimension; d++) {
      int i = tree_x (h, id, d) - GHOSTS, out = 0;
      o [d] = 0;
      if (tree_level (h, id) == 0 && (h->periodic & (1 << d)))
        continue;
      if (i < 0)
        out = - i, o [d] = 1, *side |= 1 << (2*d + 1);           /* left  */
      else if (i >= n)
        out = i - n + 1, o [d] = - 1, *side |= 1 << 2*d;         /* right */
      if (out)
        axes |= 1 << d;
      if (out > distance)
        distance = out;
    }
    if (distance > BGHOSTS)
      return -1;
    if (tree_level (h, id) == 0)
      return TREE_ROOT_ID;
    for (int d = 0; d < dimension; d++)
      o [d] *= distance;
    int source = tree_offset (h, id, o, axes);
    if (source < 0 || (h->flags [source] & TREE_NODE_IS_BOUNDARY))
      return -1;
    return source;
  }

  /**
  ## Boundary conditions

  The ghost value on one side of the box is a*s + b + c*Delta, where s is the
  cell inside. a, b and c are the same all along the side. The sides are
  ordered as in Basilisk: right, left, top, bottom, front, back. Always in
  double, for poisson-mixed.cuh: each kernel rounds them to its own type. */

  typedef struct { double a, b, c; } TreeBC;

  static inline TreeBC tree_dirichlet (double value)
  {
    TreeBC bc = { -1, 2*value, 0 };
    return bc;
  }

  /* gradient towards the outside, as neumann() in Basilisk. 0: symmetry */
  static inline TreeBC tree_neumann (double gradient)
  {
    TreeBC bc = { 1, 0, gradient };
    return bc;
  }

  /**
  ## GPU functions (tree-gpu.cu)

  `d` has the same type as `h` but holds GPU addresses. It must be zero
  before the first upload. */

  #ifdef __cplusplus
  extern "C" {
  #endif

  void   gpu_links_upload   (TreeLinks * d, const TreeLinks * h);
  void   gpu_links_free     (TreeLinks * d);
  int    gpu_links_differ   (const TreeLinks * d, const TreeLinks * h);
                                 /* number of arrays which differ, for tests */

  Real * gpu_field_new      (int max);            /* starts at zero */
  void   gpu_field_upload   (Real * d, const Real * h, int n);
  void   gpu_field_download (Real * h, const Real * d, int n);
  void   gpu_field_copy     (Real * to, const Real * from, int n); /* on the
                                                                  card */
  void   gpu_field_free     (Real * d);

  /* The same, in double also with SINGLE_PRECISION: for gpu_poisson_mixed() */
  double * gpu_double_new      (int max);
  void     gpu_double_upload   (double * d, const double * h, int n);
  void     gpu_double_download (double * h, const double * d, int n);
  void     gpu_double_free     (double * d);

  /* out = Laplacian of p, on the leaves only. L0: size of the domain */
  void   gpu_laplacian      (const TreeLinks * d, const Real * p, Real * out,
                             double L0);

  /* Fills all the cells from the leaves, as boundary() in Basilisk: refined
     and halo cells, and ghost cells (boundary.cuh). bc: 2*dimension sides */
  void   gpu_boundary       (const TreeLinks * d, Real * p, const TreeBC * bc,
                             double L0);

  /* the same, one operation and one level at a time */
  void   gpu_restriction_level  (const TreeLinks * d, Real * p, int l);
  void   gpu_prolongation_level (const TreeLinks * d, Real * p, int l);
  void   gpu_ghosts_level       (const TreeLinks * d, Real * p,
                                 const TreeBC * bc, double L0, int l);

  /* Face fields (faces.cuh). For a conservative scheme: compute a flux on the
     faces, then gpu_flux_matching(), then gpu_divergence(). */
  FaceField gpu_face_new    (int max);            /* starts at zero */
  void   gpu_face_free      (FaceField * f);
  void   gpu_face_gradient  (const TreeLinks * d, const Real * p, FaceField g,
                             double L0);
  void   gpu_flux_matching  (const TreeLinks * d, FaceField f);
  void   gpu_divergence     (const TreeLinks * d, FaceField f, Real * out,
                             double L0);          /* on the leaves only */

  /* boundary_level() and restriction() of Basilisk (loops.cuh) */
  void   gpu_boundary_level (const TreeLinks * d, Real * p, const TreeBC * bc,
                             double L0, int l);
  void   gpu_restriction    (const TreeLinks * d, Real * p);

  /* A sample multigrid solver (poisson.cuh), for
     div (grad a) + lambda*a = b. a: initial guess, then the solution */
  typedef struct {
    int i;                /* number of iterations */
    double resb, resa;    /* maximum residual before and after */
    double sum;           /* sum of b */
    int nrelax;           /* number of relaxations */
  } TreeMgStats;

  TreeMgStats gpu_poisson   (const TreeLinks * d, Real * a, const Real * b,
                             const TreeBC * bc, double lambda,
                             double tolerance, int nrelax, double L0);

  /* The same in mixed precision (poisson-mixed.cuh): a, b and the residual in
     double, the correction in float, with or without SINGLE_PRECISION */
  TreeMgStats gpu_poisson_mixed (const TreeLinks * d, double * a,
                                 const double * b, const TreeBC * bc,
                                 double lambda, double tolerance, int nrelax,
                                 double L0);

  /* The general case: div (alpha*grad a) + lambda*a = b. Zero is the default for
     all, but for the numbers of iterations and alphac.
     alpha: one array per direction, on the faces, or NULL for the constant alphac
     lambda: on the cells, or NULL for the constant lambdac
     Both must be given on all the levels.
     bc: as above. Or NULL, and then factor, for homogeneous conditions: a ghost
     cell is factor [id] times the cell inside */
  typedef struct {
    const Real * alpha [dimension]; double alphac [dimension];
    const Real * lambda; double lambdac;
    const TreeBC * bc;
    const Real * factor;
    int minlevel, nitermin, nitermax;
  } TreePoisson;

  TreeMgStats gpu_poisson_mixed_general (const TreeLinks * d, double * a,
                                         const double * b,
                                         const TreePoisson * p,
                                         double tolerance, int nrelax,
                                         double L0);

  void   gpu_wait           (void);

  #ifdef __cplusplus
  }
  #endif

#endif
