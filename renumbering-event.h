/**
# Renumbers the cells from time to time

~~~c
#include "navier-stokes/centered.h"
#include "renumbering-event.h"
~~~

**Strongly recommended for large meshes which are often adapted.** For a vortex ring
adapted at each step, the steps are 12% faster with 3.5 million cells, and 4% with
0.36 million (RTX A3000, renumbering included). It is of no use for small meshes.

When the mesh changes, new cells take the ids of deleted ones, anywhere in the
arrays. After some time, neighbours in space are far apart in memory. This event
gives the ids again by level, and along a z-order curve in each level:

* *Less memory to fetch.* A kernel reads the neighbours of each cell. The card does
  not fetch single values, but blocks of 32 bytes or more. If the neighbours are in the
  same blocks, few are needed, and they are often in the cache already.
* *Smaller edge cut.* Fewer links (neighbours, parents, halos, ghosts) go from one
  block of consecutive ids, thus from one block of threads, to another one.

The values of the fields do not change, only their place. Ids which the program
has kept have no meaning any more.

It is done every RENUMBERING_STEPS steps, and only if the mesh has changed. 15 to 20
is good if the mesh is adapted at each step, see "Renumbering" in OCTREE_PLAN.md.
To choose another number, define it before the #include. It does nothing on the other
grids. */

#ifndef RENUMBERING_STEPS
# define RENUMBERING_STEPS 15
#endif

#if TREE_CARD
event cuda_id_renumbering (i += RENUMBERING_STEPS)
{
  gpu_renumber();
}
#endif
