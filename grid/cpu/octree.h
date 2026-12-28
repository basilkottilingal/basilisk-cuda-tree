/* Our own tree, on the CPU only: for the tests */
#define dimension 3
#define GRIDNAME "Octree (own)"
#include "../../tree-grid.h"
#include "../../tree-grid-bc.h"

void cpu_octree_methods() {
  own_tree_methods();
}
