# Small programs for the bugs found in Basilisk's `src/`

Checked on 2026-12-28, and numbers 7 to 10 on 2026-12-29, 11 and 12 on 2026-12-30.

**Each bug has a patch**, `NUMBER-NAME.patch`. For the tests of this project, only number 9 was applied in `src/`. To apply one, and build `qcc` again (needed for 2, 3, 6, 7, 9, 11 and 12):

    patch -d $BASILISK -p2 < 1-display.patch
    make -C $BASILISK/ast && make -C $BASILISK qcc

In a copy of `src/`, first delete `qcc`, `include.o` and `postproc.o`, and set `BASILISK` to the copy: the path of the old folder is written in them.

All of them can be applied together, in any order. On 2026-12-30, numbers 1 to 10 were tested on a copy of `src/`, with the small programs below and the tests of this project: 170 of 172 pass. The two others, "drop 2D, curvature" and "drop 3D, curvature", fail because of number 4: it changes the path of the solver a little, and the last bit then decides. For all the 253 programs of `src/test/` and `src/examples/`, `qcc` writes the same C code with the new patches 1, 2, 3, 5 and 6, but for the corrected lines.

Run the commands from this folder, with `BASILISK` set to the `src/` folder. Only `5-kernel.c`, and the programs of 11 and 12 if you link them, use the graphics card. They leave programs and `_*.c` files here, which can be deleted.

**1. `display ("")`**: "global-buffer-overflow" in `display_internal()`

    qcc -g -disable-dimensions -fsanitize=address -grid=quadtree 1-display.c -o 1 -lm && ASAN_OPTIONS=detect_leaks=0 ./1

`1-display.patch` corrects `common.h`: a name with fewer than 3 characters cannot end with `.gv`.

**2. `s.refine()`**: `qcc` itself stops with a segmentation fault

    qcc -disable-dimensions -grid=quadtree 2-refine.c -o 2 -lm

`refine (` is also a macro, in `grid/tree-common.h`, and `qcc` reads it as such after the dot too. `2-refine.patch` makes the name of a member an ordinary name. It changes `ast/basilisk.yacc` and, in the same way, `ast/basilisk.c`, which is made from it: `bison` is not needed. With the patch the program compiles and runs.

**3. Two dimensions**: prints `{23,0}`, it should be `{2,3,0}`

    qcc -disable-dimensions -source -grid=gpu/multigrid 3-array-2d.c; grep -o '"w"[^}]*data[^}]*}' _3-array-2d.c

`3-array-2d.patch` adds the comma in `ast/references.c`. This is not enough: the GPU grids stop at an `assert` with more than one dimension. So it also counts the values of all the dimensions there. Tested with `-grid=cuda/multigrid`: the kernels then run on the card, with the right values. With OpenGL such a loop still runs on the CPU, as before, but with a clear message. The changes for OpenGL, HIP, OpenCL and Metal were not run.

**4. `viscosity.h`**: "Arithmetic exception" in `relax_viscosity()`. It runs without `GAUSS_SEIDEL`

    qcc -g -disable-dimensions -DTRASH=1 -DGAUSS_SEIDEL=1 -grid=quadtree 4-viscosity.c -o 4 -lm && ./4

`4-viscosity.patch` is a possible fix, tested on a copy with this program only.

**5. Lifetime of the dimensions**: shows the call. `(int[]){3,0}` is lost when the function around it returns, but `register_function()` in `grid/cartesian-common.h` only keeps its address

    qcc -disable-dimensions -source -grid=gpu/multigrid 5-array-lifetime.c; grep 'register_function.*"myrefine"' _5-array-lifetime.c | grep -o '{.name="w".*'

This only shows the code. `5-kernel.c` shows the error, with `-grid=cuda/multigrid`: the kernel does not compile ("it has type float"), as `w` has lost its dimension, and the loop runs on the CPU. With `-fsanitize=address`: "stack-use-after-return". What happens depends on what is left in the memory: another program stopped at an `assert`. It needs `grid/cuda/libbuda.a` and a driver as new as CUDA. On this computer the driver is older: a copy of `cuda.c` was used, which makes a cubin for the card instead of PTX.

`5-array-lifetime.patch` copies the dimensions in `register_function()`, and frees them at the end. With it, the kernel runs on the card, and the sanitizer finds nothing.

**6. `#error`**: prints the error, then "exit 0"

    qcc -grid=quadtree 6-error.c -o 6 -lm; echo "exit $?"

With `6-error.patch`, `qcc` stops when the preprocessor fails, also for a missing header. With `-source` it only prints the error, as before: the C file can be for another computer, which has the header.

**7. `foreach_face()` with some of the axes, or in another order, in 3D**: the first command prints "32 of 240 faces not set", the second one "redefinition of 'Delta_y'"

    qcc -disable-dimensions -grid=octree 7-face-axes.c -o 7 -lm && ./7
    sed 's/#if ERROR/#if 1/' 7-face-axes.c > 7b.c; qcc -disable-dimensions -grid=octree 7b.c -o 7b -lm

`qcc` reads the axes before the C preprocessor removes the other case, so `-DERROR=1` is not used here. `7-face-axes.patch` is a possible fix of `ast/translate.c`, tested on a copy of `src/`.

**8. `locate()` on a tree**: prints "2 of 256 points missed", it should be 0

    qcc -disable-dimensions -grid=quadtree 8-locate.c -o 8 -lm && ./8

`8-locate.patch` is a possible fix of `grid/tree.h`, tested on a copy of `src/`: no point is missed any more.

**9. `automatic()` fields**: the number of fields grows at each call, from 2 to 6 and from 7 to 11 in the last two lines. With the patch it stays at 2

    qcc -disable-dimensions -grid=quadtree 9-automatic.c -o 9 -lm && ./9

The same in a solver of Basilisk, `two-phase-levelset.h` in 3D: 27, 33, 39, 45, 51, 57 fields in the first steps. With the patch it stays at 24

    qcc -disable-dimensions -grid=octree 9-levelset.c -o 9b -lm && ./9b

With `fraction()` in 3D: 8, 11, 14, 17 fields. With the patch it stays at 8. The second command writes the C code, `_9-fraction.c`: at the end of `fractions()`, `p` is freed but `as` is not

    qcc -disable-dimensions -grid=octree 9-fraction.c -o 9c -lm && ./9c
    qcc -source -disable-dimensions -grid=octree 9-fraction.c

`9-automatic.patch` fixes `ast/translate.c`. Once it is applied, these programs print the numbers "with the patch", and `_9-fraction.c` no longer shows the bug. To see it again, use the original version of Basilisk, or take the patch away: `patch -d $BASILISK -R -p2 < 9-automatic.patch`, and build `qcc` again.

**10. A tracer transported with `f`** (`f.tracers`) explodes when an almost empty cell is refined: in 2D the amount goes from 0.455 to 2e+09 and 2e+29, in 3D from 0.49 to 1e+14

    qcc -disable-dimensions -grid=quadtree 10-tracer.c -o 10 -lm && ./10
    qcc -disable-dimensions -grid=octree 10-tracer.c -o 10b -lm && ./10b

`10-tracer.patch` is a possible fix of `vof.h`, tested on a copy of `src/`: the amount no longer changes with this program. In `../test/long-drops.c` it changes by at most 0.4%, against a factor of 7e10 without the patch. To test it on another copy, build all of `qcc` again there, also `include.o`: the path of `src/` is written in it.

**11. `draw.h` does not compile with the GPU grids**: "too few arguments for macro 'foreach_stencil'". `-c` only compiles, so this needs no graphics card

    qcc -disable-dimensions -grid=cuda/multigrid -c 11-draw.c -o /dev/null

On these grids `foreach_stencil()` has three more arguments, which `foreach_visible_stencil()` does not give. Behind this there is a second problem: only a loop with a `_stencil` version copies its fields from the card. `foreach_visible_plane()` and `foreach_leaf()` have none, so in 3D `squares()` draws zeros.

`11-draw.patch` corrects `draw.h` and `ast/translate.c`. Eight kinds of drawings in 2D and seven in 3D were compared with the CPU. With the grids of this project, all the pictures are the same. With `cuda/multigrid`, some colours differ by rounding, and `isoline()` has wrong lines at the top and right edges: the last vertices are wrong there, also without `draw.h`. This is not solved, and looks like [a bug which is already reported](http://basilisk.fr/sandbox/bugs/gpu_vertex_scalar_bc_zero.c).

**12. `embed.h` does not compile with the GPU grids**: "'val' undeclared", in `embed_force()`

    qcc -disable-dimensions -grid=cuda/multigrid -c 12-embed.c -o /dev/null
    qcc -disable-dimensions -grid=cuda/multigrid -c 12-names.c -o /dev/null

The cause is in `qcc`. It looks for the variables which a kernel uses, also in the functions it calls, but there it still sees the local variables and parameters of the caller. `embed_force()` has a variable `val`, and calls `dirichlet_gradient()`, where `s[]` is written `val(s,0,0)`. `12-names.c` shows it without `embed.h`.

`12-embed.patch` corrects `ast/references.c`: `embed.h` does not change. The forces of `12-embed.c` are then the same as on the CPU, but the loop itself runs on the CPU ("unknown function 'constant'").

With 11 and 12, 31 more programs of `src/test/` and `src/examples/` can be translated for `cuda/multigrid`, and none less. All the 172 tests of this project pass with these two patches. OpenGL, HIP, OpenCL and Metal were not run.
