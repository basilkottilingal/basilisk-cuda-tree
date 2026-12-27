#ifndef _TREE_LINKS_H_
#define _TREE_LINKS_H_

  /**
  # The tree as a graph, for the CPU and the GPU

  Plain C: included by files compiled with gcc, qcc and nvcc. */

  #include <stdint.h>
  #include "grid-common.h"
  #include "nano-vdb.h"           /* NVDB_FN: CPU and GPU function */

  #define TREE_NCHILDREN   (1 << dimension)

  #if dimension == 1
  #  define TREE_NGROUPS   3     /* 3^dimension */
  #  define TREE_DARGS     int dx
  #  define TREE_DIDX      dx
  #elif dimension == 2
  #  define TREE_NGROUPS   9
  #  define TREE_DARGS     int dx, int dy
  #  define TREE_DIDX      dx, dy
  #else
  #  define TREE_NGROUPS   27
  #  define TREE_DARGS     int dx, int dy, int dz
  #  define TREE_DIDX      dx, dy, dz
  #endif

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

  typedef struct {
    int n, max;                      // cells in use, cells allocated
    int start[TREE_MAX_DEPTH + 2];   // first id of each level
    int * nbr[2*dimension];          // neighbour ids, -1 if none
    int * group[TREE_NGROUPS];       // see tree_neighbor(). Per 2^d siblings
    int * parent, * child;           // child: first of the 2^dimension
    uint8_t * flags;                 // TREENodeFlags
    uint8_t * level;                 // for Delta, as leaves mix levels
    uint16_t * x[dimension];         // i, j, k, ghost cells included:
                                     // x = (i - GHOST + 0.5)*Delta + X0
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
  NVDB_FN int tree_is_refined (uint8_t flags)
  {
    return !(flags & (TREE_NODE_LEAF | TREE_NODE_IS_HALO |
                      TREE_NODE_IS_BOUNDARY));
  }

  /* A face field: x[d][id] is the face on the left of cell id along axis d */
  typedef struct { Real * x[dimension]; } FaceField;

  /**
  ## Neighbours up to two cells away, diagonals included

  The id of the cell at (dx, dy, dz) from cell id, on the same level, or -1.
  Each offset is between -2 and 2.

  The 2^d siblings have consecutive ids and are two cells wide, so such a
  step ends in the same group of siblings, or in one which touches it.
  group[][g] are the first ids of the 3^d groups around group g. */

  NVDB_FN int tree_neighbor (const TreeLinks * t, int id, TREE_DARGS)
  {
    const int o[] = { TREE_DIDX };
    int g = id - t->start[1];
    if (g < 0) {        /* level 0 is not made of groups: walk along each axis */
      for (int d = 0; d < dimension; d++)
        for (int s = o[d]; s != 0 && id >= 0; s += s > 0 ? -1 : 1)
          id = t->nbr[NBR (d, s > 0)][id];
      return id;
    }
    int c = g & (TREE_NCHILDREN - 1), dir = 0, sibling = 0;
    for (int d = 0; d < dimension; d++) {
      int a = ((c >> (dimension - 1 - d)) & 1) + o[d];    /* from -2 to 3 */
      dir = 3*dir + (a >> 1) + 1;                 /* group on the left: 0 */
      sibling = 2*sibling + (a & 1);
    }
    int first = t->group[dir][g >> dimension];
    return first < 0 ? -1 : first + sibling;
  }

  /**
  ## Boundary conditions

  The ghost value on one side of the box is a*s + b + c*Delta, where s is the
  cell inside. a, b and c are the same all along the side. The sides are
  ordered as in Basilisk: right, left, top, bottom, front, back. */

  typedef struct { Real a, b, c; } TreeBC;

  static inline TreeBC tree_dirichlet (Real value)
  {
    TreeBC bc = { -1, 2*value, 0 };
    return bc;
  }

  /* gradient towards the outside, as neumann() in Basilisk. 0: symmetry */
  static inline TreeBC tree_neumann (Real gradient)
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

  void   gpu_wait           (void);

  #ifdef __cplusplus
  }
  #endif

#endif
