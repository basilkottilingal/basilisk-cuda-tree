#ifndef _TREE_CUDA_COMMON_H_
#define _TREE_CUDA_COMMON_H_

  #ifdef TREE
  /*#  error "unexpected : Basilisk's tree.h might be already included"*/
  #else
  #  define TREE 1
  #endif

  #ifdef SINGLE_PRECISION
  #  define Real float
  #else
  #  define Real double
  #endif 

  #ifdef _MPI
  #  error "gpu tree + MPI not available"
  #endif

  #ifndef dimension
  #  error "dimension must be defined as 1, 2 or 3"
  #elif (dimension < 1) || (dimension > 3)
  #  error "dimension must be 1, 2 or 3"
  #endif

  #ifdef TREE_MAX_DEPTH
  #  if TREE_MAX_DEPTH > 15
  #     error "implementation limit : max depth allowed = 15"
  #  endif
  #else
  #  define TREE_MAX_DEPTH 15
  #endif

  #ifdef GHOSTS
  #  if GHOSTS > 2
  #    error "GHOSTS > 2 : not yet supported"
  #  endif
  #else
  #  define GHOSTS 2
  #endif

  #if GHOSTS == 1
  #  undef  GHOSTS
  #  define GHOSTS 2
  #elif GHOSTS == 3    /* not expected in the current scenario */
  #  undef  GHOSTS
  #  define GHOSTS 4
  #elif GHOSTS > 4
  #  error "GHOSTS limit"
  #endif

  /* The layers of ghost cells which get a value. All of them by default: a missing
     one gives wrong results, e.g. with heights.h, and the second one costs nearly
     nothing on the card. A program which only needs one can be compiled with
     -DBGHOSTS=1. The library should keep both: see tree_bghosts().
     Do not write a number here: qcc looks for lines such as "define BGHOSTS 2" in
     all the files, and the last one wins */
  #ifndef BGHOSTS
  #  define BGHOSTS GHOSTS
  #elif BGHOSTS > GHOSTS
  #  error "BGHOSTS should be <= GHOSTS"
  #endif

  /* basilisk uses 2:1 balanced AMR grid, (also called as 0-balanced in
  .. some papers. Sundar et al. (2008) define it like this: a tree is k-balanced
  .. if no leaf at level l shares an m-dimensional face, for k ≤ m < dimension,
  .. with a leaf at a level greater than l + 1. Ambiguity : some papers like
  .. p4est define it in a different way)
  */
  #define TWO_ONE 1

  #define TREE_NCHILDREN   (1 << dimension)

  /* A small function for the CPU, and also for the card with nvcc and NVRTC */
  #ifdef __CUDACC__
  #  define TREE_FN __host__ __device__ static inline
  #else
  #  define TREE_FN static inline
  #endif

  #define TREE_THREADS     256       /* threads in a block, in all the kernels */

  /* Loops of the CPU which can use several threads, with gcc -fopenmp */
  #ifdef _OPENMP
  #  define OMP_LOOP _Pragma ("omp parallel for schedule(dynamic,1)")
  #else
  #  define OMP_LOOP
  #endif


  #if dimension == 1
  #  define TREE_NGROUPS   3     /* 3^dimension */
  #  define TREE_DARGS     int dx
  #  define TREE_DIDX      dx
  #  define IJK            i
  #  define IJKargs        i
  #  define TREE_ROOT      0, 0
  #elif dimension == 2
  #  define TREE_NGROUPS   9
  #  define TREE_DARGS     int dx, int dy
  #  define TREE_DIDX      dx, dy
  #  define IJK            i, j
  #  define IJKargs        i, int j
  #  define TREE_ROOT      0, 0, 0
  #else
  #  define TREE_NGROUPS   27
  #  define TREE_DARGS     int dx, int dy, int dz
  #  define TREE_DIDX      dx, dy, dz
  #  define IJK            i, j, k
  #  define IJKargs        i, int j, int k
  #  define TREE_ROOT      0, 0, 0, 0
  #endif

  #define IJKL             IJK, level
  #define IJKLargs         IJKargs, int level

  typedef enum
  {
    TREE_NODE_LEAF          = 1,
    TREE_NODE_HAS_CHILDREN  = 2,  /* child [id] >= 0. Also true for leaves
                                     with halo children: see LEAF            */
    TREE_NODE_REFINE        = 4,  /* needs refining: adapt.h                 */
    TREE_NODE_COARSEN       = 8,  /* may be coarsened, with its family       */
    TREE_NODE_IS_INACTIVE   = 16, /* used only in MPI (future)               */
    TREE_NODE_IS_HALO       = 32, /* interpolated from the coarser level     */
    TREE_NODE_IS_BOUNDARY   = 64  /* ghost cell, outside the domain          */
  } TREENodeFlags;

#endif
