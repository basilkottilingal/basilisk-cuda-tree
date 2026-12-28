/**
# Quadtree on graphics cards, with our own tree, in single precision

See compile.sh, which finds the headers and the libraries. */

#define dimension 2
#define GRIDNAME "Quadtree (cuda)"
#define _CUDA 1
#define _GPU 1
/* qcc reads this line, and writes constants as 1.f */
#define SINGLE_PRECISION 1
#include "../../tree-grid.h"
#include "grid/stencils.h"
#include "../../tree-grid-gpu.h"
#include "../../tree-grid-bc.h"
#include "../../tree-grid-kernels.h"
#include "../../tree-grid-adapt.h"

void cuda_quadtree_methods() {
  own_tree_methods();
}
