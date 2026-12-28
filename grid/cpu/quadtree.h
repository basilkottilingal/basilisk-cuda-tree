/* Our own tree, on the CPU only: for the tests */
#define dimension 2
#define GRIDNAME "Quadtree (own)"
#include "../../tree-grid.h"
#include "../../tree-grid-bc.h"

void cpu_quadtree_methods() {
  own_tree_methods();
}
