# basilisk-cuda-tree

An attempt to run the tree of [Basilisk](http://basilisk.fr) in CUDA: adaptive quadtree and octree grids on NVIDIA cards.

Your program does not change: you choose the grid when you compile. `foreach()` loops, `boundary()` and `adapt_wavelet()` then run on the graphics card. Only the tree itself is refined and coarsened by the CPU.

It is tested against Basilisk (see [Tests](#tests)), but it is young: compare a short run with `-grid=octree` before you trust a long one.

Written with the help of Claude Opus 5.6 (Anthropic), in Claude Code.

**Speed**, vortex ring with `navier-stokes/centered.h`, adapted at each step, ms per step:

| Leaves | Card, single | Card, double | Basilisk, 8 threads |
|---|---|---|---|
| 58 000 | 21 | 27 | 45 |
| 192 000 | 32 | 43 | 404 |

The gain comes with the size of the mesh. With a few thousand leaves, stay on the CPU.

**Depth:** the same flow in 3D ran at **level 12** on a card with 6 GB, with 14 million cells in double precision. A uniform grid of level 12 would have 69 billion cells. See [Memory limits](#memory-limits).

## Quick start

You need Basilisk, CUDA (`nvcc`), and `gcc`. `BASILISK` must be set, as Basilisk's own [installation](http://basilisk.fr/src/INSTALL) asks for:

```sh
export BASILISK=/path/to/basilisk/src      # if it is not in your ~/.bashrc yet
```

Clone this repository, anywhere:

```sh
git clone https://github.com/basilkottilingal/basilisk-cuda-tree.git basilisk-cuda-tree
cd basilisk-cuda-tree
```

Compile and run, for example the vortex ring (maximum level 7, until t = 0.1):

```sh
./compile.sh -grid=cuda/double/octree test/grid/ring.c -o ring
./ring 7 0.1
```

`CUDA_ARCH` is `sm_86` by default. For another card, change it like this:

```sh
make clean
CUDA_ARCH=sm_89 ./compile.sh -grid=cuda/double/octree test/grid/ring.c -o ring
```
or using the makefile

```sh
make clean
make test/grid/ring GRID=cuda/double/octree CUDA_ARCH=sm_89
```
You can find the target architecture in your PC using
```sh
nvidia-smi --query-gpu=compute_cap --format=csv
```

On an RTX 40 card, it prints:
```
compute_cap
8.9
```
To get the value for CUDA_ARCH, remove the dot and write sm_ before it.

### Grids available

| `-grid=` | Runs on | Precision |
|---|---|---|
| `cuda/double/quadtree`, `cuda/double/octree` | card | double |
| `cuda/quadtree`, `cuda/octree` | card | single |
| `cpu/quadtree`, `cpu/octree` | CPU, to find errors | double |

- The library of the grid is made the first time. The kernels are compiled when the program first runs, then kept: **the first run starts slowly**, about 20 seconds for this example.
- For another card than the 30 series, set its architecture, e.g. `CUDA_ARCH=sm_89` for the 40 series.
- All the other options go to `qcc`. See [Compiling](#compiling).

## Recommendations

**1. Start in double precision.** In single precision `poisson()` can stall above its tolerance on fine meshes.

**2. Poisson in mixed precision:** 1.5 to 2.1 times faster than in double, with the same accuracy. Before the solvers:

```c
#define POISSON_MIXED 1
#include "poisson-mixed.h"
#include "navier-stokes/centered.h"
```

**3. Renumber the cells** from time to time, for large meshes (above about 0.3 million cells) which are often adapted. After the solver:

```c
#include "renumbering-event.h"
```

**4. Surface tension:** compute the curvature on the card too. Before `tension.h`:

```c
#include "two-phase.h"
#include "curvature-card.h"
#include "tension.h"
```

**5. Look for loops which stayed on the CPU.** The results are right, but the fields are copied each time. There is a warning when the program runs. `-DPRINTNKERNELS=1` prints a summary of the kernels and copies at the end, and `-DPRINTKERNELERROR=1` the kernels which do not compile.

## Methods

| Method | In short |
|------------------|------------------------------------------------------|
| **NanoVDB-like lookup** | A sparse table on the CPU, from (level, i, j, k) to the cell. Written for this project: the library NanoVDB is not needed |
| **Family ids** | A cell is a number. The 2^d children of a cell are a *family*, with consecutive numbers. They do not change until you renumber |
| **Links, not lookups, on the card** | The card has the neighbours of each family, and finds a neighbour cell with one read |
| **Per family or per cell** | What siblings share is stored once: neighbours, parent, level, indices. Only the fields, the flags and the first child are per cell |
| **Lists by level** | Leaves, refined cells, halo cells, ghost cells and faces. A kernel runs over one of them |
| **Adaptation** | The card finds what to refine, the CPU changes the tree and sends only the changes, the card rebuilds its lists |
| **Kernels from `qcc`** | `qcc` already writes the kernels of Basilisk's GPU grids. The driver compiles them for this tree |

[More about the methods](#methods-in-detail).

## Limits

- **2D and 3D only.** Maximum level 15. One card.
- **Not available:** MPI, `mask()`, layers, `dimensions()` (domains which are not a square or a cube).
- **Not tested:** embedded boundaries, axisymmetric solvers, and most of the output functions. `dump()` and `restore()` are tested.

### Memory limits

The memory of the card is shared by the cells and the scalars: **with more cells, fewer scalars fit**. In 3D, one cell takes about

    61 bytes for the tree + 8 bytes for each scalar      (4 in single precision)

A cell is here any cell of the tree, also the refined, halo and ghost cells: 1.5 to 1.9 for each leaf in the runs below. Largest meshes which were run on a card with **6 GB**:

| Program, 3D | Precision | Scalars | Level | Leaves | Cells |
|---|---|---|---|---|---|
| Poisson solver | double | 2 (+3) | 11 | 23 M | 43 M |
| Vortex ring | single | 23 | 12 | 12 M | 18 M |
| Vortex ring | double | 23 | 12 | 7.5 M | 14 M |

M: million. (+3): while solving. The vortex ring uses the Navier-Stokes solver.

What it means for the number of scalars, in double precision (calculated, with 5.3 GB for the tree and the scalars):

| Cells | Scalars which fit at most |
|---|---|
| 5 million | 120 |
| 10 million | 58 |
| 20 million | 25 |
| 40 million | 8 |

Count the temporary fields too: a two-phase flow with surface tension in 3D has 25 scalars, and 37 with the temporary ones.

- **In practice less fits,** as the room for the cells doubles when it is full. The arrays are then twice on the card for a moment. Without more, the vortex ring in double stops above 8.4 million cells. For more, [reserve the room](#large-meshes) at the start, as in the runs above.
- **If the card is full, the program stops.** Write snapshots with `dump()`.
- **For comparison,** a uniform grid on the card stores all the cells of the finest level. The vortex ring at level 9 would need about 14 GB in single precision: on this card, level 8 is the last one. The tree only pays for the cells which it uses, so here the number of cells is the limit, and not the level.

## Drawbacks

- **Small meshes are slow on a card.** Each level needs its own kernels, and the coarse levels have few cells.
- **The CPU still changes the tree:** 70 to 75% of the time of `adapt_wavelet()` on large meshes.
- **No bit-for-bit agreement.** The card rounds differently, and relaxation is red/black, as in Basilisk's GPU grids. Turbulent or breaking flows will differ after some time, as do two runs on different computers.
- **2D gains less than 3D.**

## Working around Basilisk

`src/` can stay as it is, but these are known problems of Basilisk (version of December 2026):

| Problem | What to do |
|------------------------------------|------------------------------------|
| Fields made by `automatic()` are never freed: the memory grows, e.g. with `fraction()` in 3D | Apply [this patch](basilisk-bugs/9-automatic.patch) to `qcc`. Used for our tests |
| `curvature()` and `position()` cannot be kernels | `curvature-card.h`, see above |
| `f.tracers` can explode when an almost empty cell is refined, on all grids | Try [this patch](basilisk-bugs/10-tracer.patch) of `vof.h`, a possible fix. Watch the total amount of the tracer |
| `draw.h` and `embed.h` do not compile for GPU grids, also Basilisk's own | Apply [this patch](basilisk-bugs/11-draw.patch) for `draw.h`, and [this one](basilisk-bugs/12-embed.patch) for `embed.h`. Some loops of `embed.h` still run on the CPU |
| Arrays with two dimensions are wrong in kernels: the loop runs on the CPU | Use an array with one dimension |
| A `#include "grid/..."` in the program wins over `-grid=` | Remove this line |

All the problems found, with a small program and a patch for each, and how to apply them: [https://github.com/basilkottilingal/basilisk-cuda-tree/tree/main/basilisk-bugs](https://github.com/basilkottilingal/basilisk-cuda-tree/tree/main/basilisk-bugs/README.md).

## Tests

`test/test.sh` runs 172 tests, on the CPU and on the card. Most of them compare each cell with Basilisk's own tree. Largest differences in double precision:

| Test | Difference |
|---|---|
| Refine, coarsen, `adapt_wavelet()`, `poisson()` | 1e-13 |
| Navier-Stokes with a tracer, 12 steps, adapted each time | 1e-14 |
| Two-phase drop with surface tension, 3D, 3 steps | 2e-14 |

```sh
./test/test.sh              # everything, 10 to 30 minutes
./test/test.sh nogpu        # without a card
./test/test.sh "grid 3D"    # only the tests with this name
```

## Hardware used

Everything was developed and measured on **one laptop**. Other cards and other versions of CUDA have not been tried.

| | |
|---|---|
| Card | NVIDIA RTX A3000 Laptop, 6 GB (`sm_86`), driver 595 |
| CPU | Intel Core i9-11950H, 8 cores |
| Software | CUDA 13.5, gcc 13.3, Linux |

This card is slow in double precision (1/64 of single, for the arithmetic alone).

---

# In detail

## Compiling

`compile.sh` calls `qcc` with the right options. The `Makefile` does the same, from the folder of the program:

```sh
make -f /path/to/basilisk-cuda-tree/Makefile ring GRID=cuda/double/octree FLAGS="-DPRINTNKERNELS=1"
```

| Option | Where | Meaning |
|---|---|---|
| `BASILISK` | environment | The folder `src/` of Basilisk |
| `CUDA_ARCH` | same, or `make` | Type of card. Default: `sm_86` |
| `TREE_LIB` | same, or `make` | Folder of the libraries: `lib/` |
| `-DPRINTNKERNELS=1` | `qcc` | Summary of kernels and copies |
| `-DPRINTKERNELERROR=1` | `qcc` | Kernels which do not compile |
| `-DPRINTKERNEL=1` | `qcc` | All the kernels |
| `-DRENUMBERING_STEPS=20` | `qcc` | Renumber every 20 steps, not 15 |

After a change of `CUDA_ARCH`, remove the old libraries first: `make clean`.

**To compare with Basilisk on the CPU,** use the same relaxation: compile the CPU program with `-DGAUSS_SEIDEL=1`. With interfaces, also run the card with `TREE_FMAD=0` in the environment: it then rounds as the CPU does. A normal run needs neither.

## Methods in detail

### From indices to a cell: a sparse table

Basilisk finds a cell from its level and indices. `nano-vdb.c` does this with one tree for each level, with three steps, as in NanoVDB:

    top of the level  ->  middle node (16 per axis)  ->  leaf (8 per axis)  ->  id

Only the CPU uses it, when it changes the tree. Empty nodes are used again.

### Family ids

    id = (family << d) + child number

- The children of a cell are always created together, so a family is complete. `child [id]` is the number of its first cell.
- A sibling is found by changing bits of the id, without reading memory.
- A new family takes the place of a removed one, so **the fields do not move when the mesh changes**. After many adaptations, cells which are close in space can be far apart in memory: this is why renumbering helps.

### What is stored for a family, and what for a cell

| For each family | For each cell |
|---|---|
| First cells of the 3^d families around it | First child |
| Parent | Flags: leaf, halo, ghost |
| Level | The fields |
| Indices of the first cell | |

The family itself is one of the 3^d. In 3D the neighbours take 27 numbers for 8 cells: 13.5 bytes per cell. The 6 neighbours of each cell would take 24, without the diagonal ones. The position of the cell in its family says which of the 27 to read.

### Halo and ghost cells

They are normal cells with a value, as in Basilisk, so a stencil never has to look for a missing neighbour. `boundary()` fills them level by level:

| List | Cells to write | Read from |
|---|---|---|
| `refined` | Refined cells | Their children |
| `halo` | Halo cells | The parent, and its neighbours |
| `ghost_target` | Ghost cells | `ghost_source`, a cell inside |
| `coarse [d]` | Coarse faces beside finer cells | The fine faces |

`ghost_side` says which walls are crossed.

Only the ghost cells keep the number of the cell they read. The others find it with the links. Storing all of them was tried: 23% more memory in 3D, and no faster there. In 2D it was up to 9% faster for Poisson.

Both layers of ghost cells are filled, as `heights.h` needs two.

### `adapt_wavelet()`

1. **Card:** the error of each cell, with the `prolongation` of each field.
2. **CPU:** refines and coarsens the tree, and keeps the 2:1 balance.
3. **Card:** updates the links from the list of changes, rebuilds its lists, and fills the new cells with your `refine` and `restriction`.

No field is copied to the CPU. Time for 1.2 million cells, for one field and the default operators: 10 ms, against 145 ms for Basilisk on the CPU.

### Poisson in mixed precision

The residual is computed in double, the multigrid correction in single. The number of iterations is the same as in double. In 3D, tolerance 1e-9:

| Leaves | Coefficient | `poisson()` | `poisson_mixed()` |
|---|---|---|---|
| 0.64 million | constant | 64 ms | 32 ms |
| 0.64 million | field | 64 ms | 41 ms |
| 4.9 million | constant | 373 ms | 179 ms |
| 4.9 million | field | 370 ms | 241 ms |

- `project()` uses it too. The viscosity has its own solver, which does not change.
- It calls `poisson()` for the cases which it cannot do, such as embedded boundaries or your own `prolongation` of the solution.
- A flow whose projections only need 1 or 2 iterations gains nothing: the vortex ring is one.

### Renumbering

The event gives the ids again, by level and along a z-order curve, every 15 steps. Vortex ring in double, adapted at each step, renumbering included: 4% faster with 0.36 million cells, 12% with 3.5 million. Ids which your program has kept have no meaning afterwards.

### Large meshes

When there is no room for a new cell, the number of places doubles: 4.2, 8.4, then 16.8 million. To choose it yourself, reserve it before the mesh grows. For 14 million cells in 3D:

```c
event init (i = 0)
{
  family_reserve (_tree->pool, 14000000/8); // 8 cells for each family, 4 in 2D
  ...
}
```

This only works with the grids of this project. The vortex ring at level 12, with a thin core (0.03, in a box of size 8), adapted at each step:

| Precision | Reserved | Leaves | Cells | Memory | One step |
|---|---|---|---|---|---|
| double | no | 4.4 M | 7.3 M | 3.2 GB | 0.68 s |
| double | 14 M | 6.1 M | 11.0 M | 5.1 GB | 1.1 s |
| double | 14 M | 7.5 M | 14.0 M | 5.2 GB | 1.3 s |
| single | 24 M | 11.7 M | 18.1 M | 5.0 GB | 0.9 s |

M: million. The memory is the highest value seen on the card during the run. `test/memory-limit.sh` runs these cases again, and those of [Memory limits](#memory-limits), one after the other in about 6 minutes. It can also try another size:

```sh
./test/memory-limit.sh                         # all of them
./test/memory-limit.sh double 12 0.0045 14     # level, error, millions of cells reserved
```

These runs show that such a mesh fits and what it costs. They are short (12 steps), and their results were not compared with another code. With 16 million places in double, the program stopped once the mesh needed more than that.

### Curvature

`curvature.h` cannot run on the card as `qcc` writes it. `curvature-card.h` gives the same results with other loops. With 127 000 leaves in 3D, a curvature takes 0.3 ms instead of 18, and a whole step of a falling drop 119 ms instead of 163.

## What runs on the CPU

The driver copies the fields when needed, so the results stay right, but it costs time. These loops stay on the CPU:

- loops with `printf()` or with functions which are not in the program, and loops marked `serial`,
- loops which write in an array, or use a structure of your program,
- `foreach_cell()` and the other loops which walk through the tree,
- the whole adaptation, if a field has its own `coarsen` function, as in `distance.h`.

`foreach_region()`, `foreach_boundary()` and `foreach_vertex()` run on the card.

A sum over the cells needs `reduction()`: without it the loop is wrong on the card, as with OpenMP.

## Which programs work

All the 218 programs of Basilisk's `src/test/` were compiled for this grid. **None was run,** so this says nothing about their results.

| | Programs |
|---|---|
| Compile as they are | 66 |
| Need a small change | 68 |
| Do not work: 1D, MPI, layers, `mask()`, `dimensions()`... | 84 |

## Files

| Files | Content |
|----------------------------|--------------------------------------------|
| `compile.sh`, `Makefile` | To compile a program |
| `grid/` | The names for `-grid=` |
| `poisson-mixed.h`, `renumbering-event.h`, `curvature-card.h` | To include in your program |
| `nano-vdb.*`, `family-pool.*`, `tree.*` | The tree on the CPU |
| `tree-links.h`, `tree-range.h` | The links and lists, for the CPU and the card |
| `tree-grid*.h`, `tree-kernel.h`, `tree-card*` | The grid for Basilisk, and the driver of the card |
| `tree-gpu.cu`, `*-cuda.h` | Kernels written by hand: boundaries, faces, Poisson, adaptation, renumbering |
| `test/` | Tests and benchmarks |
| `basilisk-bugs/` | Problems found in Basilisk, with patches |

## Tests and benchmarks
- `test/*` are not updated in the sandbox regularly. You can find them at [https://github.com/basilkottilingal/basilisk-cuda-tree/tree/main/test](https://github.com/basilkottilingal/basilisk-cuda-tree/tree/main/test)
- `test/test.sh` compiles in a temporary folder. Nothing is written in `src/`. The programs run one at a time, as two at once can block the card.
- `test/bench.sh` compares the card with Basilisk on the CPU, and adds the results to `test/bench.txt`. Leave the computer alone meanwhile.
- `test/long-drops.c` is a long two-phase simulation, about 10 minutes, to look for leaks and drifts. It is not part of `test.sh`.
- `test/memory-limit.sh` finds how many cells fit on the card, with `test/deep-ring.c`: see [Large meshes](#large-meshes).
- **Comparing with Basilisk needs care.** Avoid symmetric flows: where a value is zero by symmetry, rounding decides. After 12 steps of the 3D drop, Basilisk also differs from itself if the first velocity is changed by 1e-15.
