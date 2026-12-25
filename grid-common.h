#ifndef _GRID_COMMON_H_
#define _GRID_COMMON_H_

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
  #endif
  #else
  #  define TREE_MAX_DEPTH 15
  #endif

  #ifdef GHOST
  #  if GHOST > 2
  #    error "GHOST > 2 : not yet supported"
  #  endif
  #else
  #  define GHOST 2
  #endif

#endif
