#!/bin/bash
# Builds and runs all the tests, on the CPU, then on the graphics card. Several are
# compiled at once, but their programs run one at a time, also with bench.sh.
# Everything is built in a temporary folder, with a copy of ../ and of this
# folder: nothing is written here or in src/.
#
# usage: ./test.sh [-v] [gpu|nogpu] [name]
#   -v      show the output of all the tests, not only of those which fail
#   gpu     only run the tests which need a graphics card
#   nogpu   skip them
#   name    only run the tests whose name contains this, e.g. links

[ -x "$BASILISK/qcc" ] || {
  echo "test.sh: warning: qcc was not found in BASILISK='$BASILISK'." \
    "Set it first: export BASILISK=/path/to/basilisk/src" >&2; exit 1; }
export BASILISK=$(realpath "$BASILISK")
cd "$(dirname "$0")" || exit 1
export ASAN_OPTIONS=detect_leaks=0   # Basilisk does not free everything at exit
SAN="-g -O1 -fsanitize=address,undefined"
B=$(mktemp -d) || exit 1
trap 'rm -rf "$B"' EXIT

verbose=0 cpu=1 gpu=1 only=
for arg in "$@"; do
  case $arg in
    -v)    verbose=1 ;;
    gpu)   cpu=0 ;;
    nogpu) gpu=0 ;;
    -*)    sed -n '2,13s/^# \?//p' "${0##*/}"; exit 1 ;;
    *)     only=$arg ;;
  esac
done

# Each test runs in its own copy of this folder

# never two programs at once, on the card or on the CPU: the same lock as in
# bench.sh. Only the compilers run at the same time
LOCK=${XDG_RUNTIME_DIR:-/tmp}/gpu-tree.lock
alone() { flock $LOCK "$@"; }

# our library fills all the layers of ghost cells, Basilisk only one by default: ask
# it for the same, to compare them
LAYERS=-DBGHOSTS=2

# the lookup table against dense arrays: dimension
lookup() {
  gcc -std=c99 -Wall -Wextra $SAN -Ddimension=$1 \
    test-nano-vdb.c nano-vdb.c -o t && alone ./t
}

# the pool of families, and leaks: dimension
families() {
  gcc -std=c99 -Wall -Wextra $SAN -Ddimension=$1 \
    test-family-pool.c family-pool.c -o t && ASAN_OPTIONS=detect_leaks=1 alone ./t
}

# the cell ids against Basilisk's tree: dimension grid level periodic
tree() {
  gcc -std=c99 $SAN -Ddimension=$1 -c nano-vdb.c -o nano-vdb.o &&
  $BASILISK/qcc -Wall $SAN -disable-dimensions -grid=$2 \
    test-tree-ids.c nano-vdb.o -o t -lm && alone ./t $3 $4
}

# our tree against Basilisk's: dimension grid level rounds periodic...
# compiled once, then all the periodic cases one after the other. The pool starts
# very small, so that the arrays move often
owntree() {
  local O="gcc -std=c99 -Wall -Wextra $SAN -DFAMILY_POOL_MIN=4 -Ddimension=$1 -c"
  $O nano-vdb.c && $O family-pool.c && $O tree.c && $O our-tree.c &&
  $BASILISK/qcc -Wall $SAN -disable-dimensions $LAYERS -grid=$2 test-tree.c \
    nano-vdb.o family-pool.o tree.o our-tree.o -o t -lm || return 1
  local level=$3 rounds=$4 p bad=0; shift 4
  for p in "$@"; do
    echo "periodic $p:"; alone ./t $level $p $rounds 2>&1 || bad=1
  done
  return $bad
}

# the same, then the kernels on its links: dimension grid level periodic rounds
owntreegpu() {
  local O="gcc -std=c99 -O2 -Ddimension=$1 -c"
  $O nano-vdb.c && $O family-pool.c && $O tree.c && $O our-tree.c &&
  nvcc -arch=sm_86 -O2 -Ddimension=$1 -c tree-gpu.cu -o gpu.o &&
  $BASILISK/qcc -O2 -Wall -DTEST_GPU=1 -disable-dimensions $LAYERS -grid=$2 \
    test-tree.c nano-vdb.o family-pool.o tree.o our-tree.o gpu.o -o t \
    -L$(dirname $(which nvcc))/../lib64 \
    -lcudart_static -lstdc++ -ldl -lrt -lpthread -lm && alone ./t $3 $4 $5
}

# the lookup table in a kernel against the CPU
kernel() {
  gcc -std=c99 -O2 -Ddimension=3 -c nano-vdb.c -o nano-vdb.o &&
  nvcc -arch=sm_86 -O2 -Ddimension=3 test-nano-vdb.cu nano-vdb.o -o t && alone ./t
}

# a Basilisk mesh, looked up in a kernel: level
treegpu() {
  gcc -std=c99 -O2 -Ddimension=3 -c nano-vdb.c -o nano-vdb.o &&
  nvcc -arch=sm_86 -O2 -Ddimension=3 -DNVDB_NO_MAIN -c test-nano-vdb.cu -o gpu.o &&
  $BASILISK/qcc -O2 -Wall -disable-dimensions -grid=octree \
    test-tree-gpu.c nano-vdb.o gpu.o -o t -L$(dirname $(which nvcc))/../lib64 \
    -lcudart_static -lstdc++ -ldl -lrt -lpthread -lm && alone ./t $1
}

# links and copies of fields: dimension grid level periodic
links() {
  gcc -std=c99 $SAN -Ddimension=$1 -c nano-vdb.c -o nano-vdb.o &&
  $BASILISK/qcc -Wall $SAN -disable-dimensions $LAYERS -grid=$2 \
    test-tree-links.c nano-vdb.o -o t -lm && alone ./t $3 $4
}

# the same, and a Laplacian and boundary() on the GPU: precision dimension grid level periodic
# tolerance
laplacian() {
  local P=; [ $1 = float ] && P=-DSINGLE_PRECISION
  gcc -std=c99 -O2 $P -Ddimension=$2 -c nano-vdb.c -o nano-vdb.o &&
  nvcc -arch=sm_86 -O2 $P -Ddimension=$2 -c tree-gpu.cu -o gpu.o &&
  nvcc -arch=sm_86 -O2 $P -Ddimension=$2 -c test-neighbor.cu -o neighbor.o &&
  $BASILISK/qcc -O2 -Wall $P -DTEST_GPU=1 -disable-dimensions $LAYERS -grid=$3 \
    test-tree-links.c nano-vdb.o gpu.o neighbor.o -o t -L$(dirname $(which nvcc))/../lib64 \
    -lcudart_static -lstdc++ -ldl -lrt -lpthread -lm && alone ./t $4 $5 $6
}

# the heat equation on the GPU: precision dimension grid level case steps flux
heat() {
  local P=; [ $1 = float ] && P=-DSINGLE_PRECISION
  gcc -std=c99 -O2 $P -Ddimension=$2 -c nano-vdb.c -o nano-vdb.o &&
  nvcc -arch=sm_86 -O2 $P -Ddimension=$2 -c tree-gpu.cu -o gpu.o &&
  nvcc -arch=sm_86 -O2 $P -Ddimension=$2 -c test-heat.cu -o heat.o &&
  $BASILISK/qcc -O2 -Wall $P -disable-dimensions -grid=$3 \
    test-heat.c nano-vdb.o gpu.o heat.o -o t -L$(dirname $(which nvcc))/../lib64 \
    -lcudart_static -lstdc++ -ldl -lrt -lpthread -lm && alone ./t $4 $5 $6 $7
}

# the Poisson solver on the GPU: precision dimension grid level case
poisson() {
  local P=; [ $1 = float ] && P=-DSINGLE_PRECISION
  gcc -std=c99 -O2 $P -Ddimension=$2 -c nano-vdb.c -o nano-vdb.o &&
  nvcc -arch=sm_86 -O2 $P -Ddimension=$2 -c tree-gpu.cu -o gpu.o &&
  $BASILISK/qcc -O2 -Wall $P -disable-dimensions -grid=$3 \
    test-poisson.c nano-vdb.o gpu.o -o t -L$(dirname $(which nvcc))/../lib64 \
    -lcudart_static -lstdc++ -ldl -lrt -lpthread -lm && alone ./t $4 $5
}

# adapt_wavelet() on the GPU against Basilisk's: dimension grid level periodic
# rounds. The pool starts small, so that the arrays grow
adapt() {
  local P="-DFAMILY_POOL_MIN=16 -Ddimension=$1"
  gcc -std=c99 -O2 -fopenmp $P -c nano-vdb.c family-pool.c tree.c our-tree.c &&
  nvcc -arch=sm_86 -O2 $P -c test-adapt.cu -o gpu.o &&
  $BASILISK/qcc -O2 -Wall -disable-dimensions $LAYERS -grid=$2 test-adapt.c \
    nano-vdb.o family-pool.o tree.o our-tree.o gpu.o -o t \
    -L$(dirname $(which nvcc))/../lib64 -lgomp \
    -lcudart_static -lstdc++ -ldl -lrt -lpthread -lm && alone ./t $3 $4 $5
}

# the layers of ghost cells, for each value of BGHOSTS in the library and in the
# program. The library must not have fewer than the program: grid
layers() {
  local l case flags expect result bad=0
  cp grid/layers.c .
  sed 's/#include "utils.h"/&\n#include "fractions.h"\n#include "heights.h"/' \
    layers.c > heights.c
  for l in "" 1; do
    mkdir -p lib$l && ( cd lib$l && gcc -std=c99 -O1 -Ddimension=2 -I../cuda \
      ${l:+-DBGHOSTS=$l} -c ../cuda/{tree,family-pool,nano-vdb}.c ) || return 1
    # the program, and what it must print
    for case in "layers.c:2 2" "-DBGHOSTS=1 layers.c:1 1" "heights.c:2 2" \
		"-DBGHOSTS=1 heights.c:2 2"; do
      flags=${case%:*} expect=${case#*:}
      [ "$l$expect" = "12 2" ] && expect="needs 2 layers"
      $BASILISK/qcc -O1 -disable-dimensions -I./cuda -grid=$1 $flags \
        lib$l/*.o -o layers -lm > layers.log 2>&1 || { cat layers.log; return 1; }
      result=$(alone ./layers 2>&1)
      echo "library ${l:-default}, $flags: $result"
      [[ "$result" == *"$expect"* ]] || { echo "  expected: $expect"; bad=1; }
    done
  done
  return $bad
}

# A Basilisk program with our tree as its grid, against Basilisk's own tree:
# program grid dimension tolerance flags. The grid is ours, e.g. cuda/octree. On
# the card the solvers use red/black relaxation: GAUSS_SEIDEL does it on the CPU
grid() {
  local f=$1 g=$2 d=$3 tol=$4 rb= san=; shift 4
  case $g in
    # run() of Basilisk calls display (""), which reads before the string: known,
    # and it would stop here
    cpu/*) san=$SAN; export ASAN_OPTIONS=$ASAN_OPTIONS:intercept_strcmp=0 ;;
    *)     rb=-DGAUSS_SEIDEL=1 ;;
  esac
  cp grid/$f.c . &&
  $BASILISK/qcc -O2 -disable-dimensions $rb "$@" -I./cuda -grid=$(basename $g) $f.c -o ref -lm &&
  TREE_LIB=$B/lib ./cuda/compile.sh $san -DPRINTNKERNELS=1 "$@" -grid=$g $f.c -o own &&
  alone ./ref > ref.txt || return 1
  # TREE_FMAD=0: round as the CPU does. With an interface, the last bit can decide
  TREE_FMAD=0 alone ./own > own.txt 2> own.err || { head -50 own.err; return 1; }
  # all on the card, but for the test of what a kernel cannot do. For the drop, some
  # loops of curvature.h cannot be kernels: with curvature-card.h, all of them are
  if [ $f = drop ] || [ $f = heights ]; then
    grep "done on CPU\|kernels launched" own.err
    ! grep "done on CPU" own.err | grep -qv "/curvature.h" || return 1
    [[ "$*" != *CURVATURE_CARD* ]] || ! grep -q "done on CPU" own.err || return 1
  elif [ $f = discharge ]; then      # one of its loops uses a struct
    grep "done on CPU\|kernels launched" own.err
    ! grep "done on CPU" own.err | grep -qv "discharge.h:32" || return 1
  else
    cat own.err
    [[ "$*" == *CPU_REFINE* ]] || [[ "$*" == *ARRAY* ]] || ! grep -q "error\|done on CPU" own.err || return 1
  fi
  python3 grid/compare.py $d ref.txt own.txt $tol
}

# Snapshots: written by Basilisk's grid and by ours, each read by both. All the results
# must be the same. program (dump or drop) grid dimension tolerance flags
snapshot() {
  local f=$1 g=$2 d=$3 tol=$4 rb=-DGAUSS_SEIDEL=1 from by write= read= bad=0; shift 4
  export TREE_FMAD=0
  [ $f = dump ] && write=write read=read
  [[ $g = cpu/* ]] && rb=
  cp grid/$f.c . &&
  $BASILISK/qcc -O2 -disable-dimensions $rb "$@" -I./cuda -grid=$(basename $g) $f.c -o ref -lm &&
  TREE_LIB=$B/lib ./cuda/compile.sh -DPRINTNKERNELS=1 "$@" -grid=$g $f.c -o own || return 1
  for from in ref own; do
    alone ./$from $write $from.dump > $from-write.txt 2> err || { head -50 err; return 1; }
    [ -s $from.dump ] || { echo "$from: no snapshot"; return 1; }
    for by in ref own; do
      rm -f copy
      alone ./$by $read $from.dump copy > $by-$from.txt 2> err || { head -50 err; return 1; }
      [ -s $by-$from.txt ] || { echo "$by: no result"; return 1; }
      echo "written by $from, read by $by: $(grep -c . $by-$from.txt) lines"
      ! grep "error\|done on CPU" err || bad=1
      # in single precision, the values of the other file are rounded
      [ $f = drop ] || [[ $by$from$g = ownrefcuda/[qo]* ]] || cmp $from.dump copy || bad=1
      python3 grid/compare.py $d ref-ref.txt $by-$from.txt $tol || bad=1
    done
  done
  [ $f = drop ] || python3 grid/compare.py $d ref-write.txt own-write.txt $tol || bad=1
  return $bad
}

# curvature-card.h against curvature.h, in the same program: grid options...
curvature() {
  local g=$1; shift
  cp grid/curvature.c . &&
  TREE_LIB=$B/lib ./cuda/compile.sh -DPRINTNKERNELS=1 "$@" -grid=$g curvature.c -o own &&
  { alone ./own > own.txt 2> own.err; local s=$?; grep "cells:\|difference\|not needed\|done on CPU" own.err; } &&
  [ $s = 0 ] && grep -q "^same" own.txt || return 1
  # the loops of curvature.h stay on the CPU, those of curvature-card.h must not
  ! grep "done on CPU" own.err | grep -q "curvature-card.h"
}

# How many tests are compiled at once: half of the cores, and 1 GB of free memory for each.
# When memory runs out, the graphics driver can hang until the next restart.
cores=$(($(nproc)/2))
free=$(awk '/^MemAvailable/ {print int ($2/1000000)}' /proc/meminfo)
jobs=$((cores < free ? cores : free))
[ $jobs -ge 1 ] || jobs=1

names=()
run() { # name function arguments
  [[ $1 == *"$only"* ]] || return
  local dir=$B/${#names[@]}
  names+=("$1"); shift
  while [ $(jobs -rp | wc -l) -ge $jobs ]; do wait -n; done
  mkdir -p $dir/cuda && cp ../*.h ../*.c ../*.cu ../*.cuh *.c *.h *.cu $dir
  cp -r grid $dir && cp -rp ../*.h ../*.c ../*.cu ../*.cuh ../compile.sh ../Makefile ../grid $dir/cuda
  ( cd $dir; "$@" > log 2>&1; echo $? > status ) &
}

if [ $cpu = 1 ]; then
run "lookup 1D"               lookup 1
run "lookup 2D"               lookup 2
run "lookup 3D"               lookup 3
run "families 1D"             families 1
run "families 2D"             families 2
run "families 3D"             families 3
run "tree 2D"                 tree 2 quadtree 7 0
run "tree 2D, periodic x"     tree 2 quadtree 7 1
run "tree 2D, periodic all"   tree 2 quadtree 7 3
run "tree 3D"                 tree 3 octree 6 0
run "tree 3D, periodic x"     tree 3 octree 6 1
run "tree 3D, periodic all"   tree 3 octree 6 3
run "links 2D"                links 2 quadtree 7 0
run "links 2D, periodic all"  links 2 quadtree 7 3
run "links 3D"                links 3 octree 6 0
run "links 3D, periodic x"    links 3 octree 6 1
run "links 3D, periodic all"  links 3 octree 6 3
run "own tree 1D"             owntree 1 bitree 9 200 0 1
run "own tree 2D"             owntree 2 quadtree 7 90 0 1 3
run "own tree 3D"             owntree 3 octree 5 25 0 1 3
run "grid 2D"                 grid adapt cpu/quadtree 2 1e-8 -DJACOBI=1
run "grid 2D, walls"          grid adapt cpu/quadtree 2 1e-8 -DJACOBI=1 -DWALLS=1
run "grid 2D, walls, x"       grid adapt cpu/quadtree 2 1e-8 -DJACOBI=1 -DWALLS=1 -DPERIODIC_X=1
run "layers of ghost cells"   layers cpu/quadtree
run "refine 2D"               grid refine cpu/quadtree 2 1e-8
run "refine 3D, walls"        grid refine cpu/octree 3 1e-8 -DWALLS=1
# the default relaxation of Basilisk on the CPU depends on the order of the cells, and
# ours is different after adapting. Red/black does not
RB=-DGAUSS_SEIDEL=1
run "region 2D, CPU"          grid region cpu/quadtree 2 1e-11
run "boundary 3D, CPU"        grid boundary cpu/octree 3 1e-11
run "curvature 2D, CPU"       curvature cpu/quadtree
run "curvature 3D, CPU"       curvature cpu/octree
run "vertex 3D, CPU"          grid vertex cpu/octree 3 1e-11
run "heights 2D"              grid heights cpu/quadtree 2 1e-9 -DORDER_FREE=1
run "heights 2D, walls"       grid heights cpu/quadtree 2 1e-9 -DORDER_FREE=1 -DWALLS=1
run "heights 3D, walls"       grid heights cpu/octree 3 1e-9 -DORDER_FREE=1 -DWALLS=1
run "drop 2D, walls"          grid drop cpu/quadtree 2 1e-8 -DORDER_FREE=1 -DWALLS=1 $RB
run "dump 2D"                  snapshot dump cpu/quadtree 2 1e-9 -DBGHOSTS=2
run "dump 3D, walls"           snapshot dump cpu/octree 3 1e-9 -DBGHOSTS=2 -DWALLS=1
run "drop 2D, reduced"        grid drop cpu/quadtree 2 1e-8 -DORDER_FREE=1 -DWALLS=1 -DREDUCED=1 $RB
run "drop 3D, walls"          grid drop cpu/octree 3 1e-8 -DORDER_FREE=1 -DWALLS=1 -DSTEPS=2 $RB
run "grid 3D"                 grid adapt cpu/octree 3 1e-8 -DJACOBI=1
run "grid 3D, walls"          grid adapt cpu/octree 3 1e-8 -DJACOBI=1 -DWALLS=1
run "grid 3D, walls, x"       grid adapt cpu/octree 3 1e-8 -DJACOBI=1 -DWALLS=1 -DPERIODIC_X=1
fi
if [ $gpu = 1 ]; then
  wait
  run "lookup 3D, GPU"        kernel
  run "tree 3D depth 15, GPU" treegpu 15
  run "own tree 2D, GPU"         owntreegpu 2 quadtree 7 0 90
  run "own tree 3D, GPU"         owntreegpu 3 octree 6 0 30
  run "own tree 3D, GPU, periodic" owntreegpu 3 octree 6 3 30
  run "adapt 2D"                 adapt 2 quadtree 8 0 20
  run "adapt 2D, periodic all"   adapt 2 quadtree 8 3 20
  run "adapt 3D"                 adapt 3 octree 6 0 12
  run "adapt 3D, periodic all"   adapt 3 octree 6 3 12
  run "laplacian 2D, GPU"        laplacian double 2 quadtree 9 0 1e-4
  run "laplacian 3D, GPU"        laplacian double 3 octree 7 3 1e-3
  run "laplacian 3D, GPU, float" laplacian float  3 octree 7 0 1e-3
  run "laplacian 3D, GPU, walls" laplacian double 3 octree 6 0 1e-2
  run "laplacian 3D, GPU, x"     laplacian double 3 octree 6 1 1e-2
  run "heat 2D"                  heat double 2 quadtree 7 0 200
  run "heat 2D, walls"           heat double 2 quadtree 7 2 200
  run "heat 3D"                  heat double 3 octree 6 0 100
  run "heat 3D, periodic all"    heat double 3 octree 6 1 100
  run "heat 3D, walls"           heat double 3 octree 6 2 100
  run "heat 3D, float"           heat float  3 octree 6 0 100
  run "heat 2D, flux"            heat double 2 quadtree 7 0 200 1
  run "heat 2D, flux, walls"     heat double 2 quadtree 7 2 200 1
  run "heat 3D, flux"            heat double 3 octree 6 0 100 1
  run "heat 3D, flux, periodic"  heat double 3 octree 6 1 100 1
  run "heat 3D, flux, walls"     heat double 3 octree 6 2 100 1
  run "heat 3D, flux, float"     heat float  3 octree 6 0 100 1
  run "poisson 2D"               poisson double 2 quadtree 8 0
  run "poisson 2D, walls"        poisson double 2 quadtree 8 2
  run "poisson 3D"               poisson double 3 octree 6 0
  run "poisson 3D, periodic all" poisson double 3 octree 6 1
  run "poisson 3D, walls"        poisson double 3 octree 6 2
  run "poisson 3D, lambda"       poisson double 3 octree 6 3
  run "poisson 3D, uniform"      poisson double 3 octree 6 4
  run "poisson 3D, float"        poisson float  3 octree 6 0
  run "poisson 3D, float, walls" poisson float  3 octree 6 2
  run "poisson 2D, float, lambda" poisson float 2 quadtree 8 3
  run "grid 2D, GPU"             grid adapt cuda/double/quadtree 2 1e-8 -DJACOBI=1
  run "grid 2D, GPU, walls"      grid adapt cuda/double/quadtree 2 1e-8 -DJACOBI=1 -DWALLS=1
  run "grid 2D, GPU, walls, x"   grid adapt cuda/double/quadtree 2 1e-8 -DJACOBI=1 -DWALLS=1 -DPERIODIC_X=1
  run "grid 3D, GPU"             grid adapt cuda/double/octree 3 1e-8 -DJACOBI=1
  run "grid 3D, GPU, walls"      grid adapt cuda/double/octree 3 1e-8 -DJACOBI=1 -DWALLS=1
  run "grid 3D, GPU, walls, x"   grid adapt cuda/double/octree 3 1e-8 -DJACOBI=1 -DWALLS=1 -DPERIODIC_X=1
  run "refine 2D, GPU"           grid refine cuda/double/quadtree 2 1e-8
  run "refine 2D, GPU, walls"    grid refine cuda/double/quadtree 2 1e-8 -DWALLS=1
  run "refine 2D, GPU, coarsen"  grid refine cuda/double/quadtree 2 1e-8 -DCOARSEN=1
  run "refine 2D, GPU and CPU"   grid refine cuda/double/quadtree 2 1e-8 -DCPU_REFINE=1
  run "refine 3D, GPU"           grid refine cuda/double/octree 3 1e-8
  run "refine 3D, GPU, walls"    grid refine cuda/double/octree 3 1e-8 -DWALLS=1
  # foreach_region(): points in a box. With an array, it must stay on the CPU
  run "region 2D"                grid region cuda/double/quadtree 2 1e-11
  run "region 2D, periodic"      grid region cuda/double/quadtree 2 1e-11 -DPERIODIC=1
  run "region 2D, other size"    grid region cuda/double/quadtree 2 1e-11 -DSIZE=2.7
  run "region 2D, array"         grid region cuda/double/quadtree 2 1e-11 -DARRAY=1
  run "region 3D"                grid region cuda/double/octree 3 1e-11
  run "region 3D, periodic"      grid region cuda/double/octree 3 1e-11 -DPERIODIC=1
  run "region 3D, other size"    grid region cuda/double/octree 3 1e-11 -DSIZE=2.7
  run "region 3D, float"         grid region cuda/octree 3 1e-3
  # foreach_boundary(): the leaves along one side
  run "boundary 2D"              grid boundary cuda/double/quadtree 2 1e-11
  run "boundary 2D, periodic x"  grid boundary cuda/double/quadtree 2 1e-11 -DPERIODIC_X=1
  run "boundary 3D"              grid boundary cuda/double/octree 3 1e-11
  run "boundary 3D, periodic x"  grid boundary cuda/double/octree 3 1e-11 -DPERIODIC_X=1
  run "boundary 3D, float"       grid boundary cuda/octree 3 1e-3
  # foreach_vertex(), foreach_edge() and fraction()
  run "vertex 2D"                grid vertex cuda/double/quadtree 2 1e-11
  run "vertex 2D, periodic x"    grid vertex cuda/double/quadtree 2 1e-11 -DPERIODIC_X=1
  run "vertex 3D"                grid vertex cuda/double/octree 3 1e-11
  run "vertex 3D, periodic x"    grid vertex cuda/double/octree 3 1e-11 -DPERIODIC_X=1
  run "vertex 3D, float"         grid vertex cuda/octree 3 1e-3
  run "discharge 2D"             grid discharge cuda/double/quadtree 2 1e-11
  run "heights 2D, GPU"          grid heights cuda/double/quadtree 2 1e-9 -DORDER_FREE=1
  run "heights 2D, GPU, walls"   grid heights cuda/double/quadtree 2 1e-9 -DORDER_FREE=1 -DWALLS=1
  run "heights 3D, GPU"          grid heights cuda/double/octree 3 1e-9 -DORDER_FREE=1
  run "heights 3D, GPU, walls"   grid heights cuda/double/octree 3 1e-9 -DORDER_FREE=1 -DWALLS=1
  # few steps in 3D: later Basilisk differs from itself, when changed by 1e-15
  # line_area() with a normal nearly along an axis: also in double.
  # In 2D, f stored as a float is enough for a difference of 4e-5
  run "area 2D, float"           grid area cuda/quadtree 2 1e-4
  run "area 3D, float"           grid area cuda/octree 3 1e-5
  # casts of pointers, which qcc does not write correctly, and interface_area()
  run "casts 2D"                 grid casts cuda/double/quadtree 2 1e-11
  run "casts 3D"                 grid casts cuda/double/octree 3 1e-11
  run "casts 3D, float"          grid casts cuda/octree 3 1e-5
  # constants which are not floats: these kernels calculate in double
  run "constants 2D, float"      grid constants cuda/quadtree 2 1e-5
  run "constants 3D, float"      grid constants cuda/octree 3 1e-5
  run "constants 3D"             grid constants cuda/double/octree 3 1e-11
  run "drop 3D, float"           grid drop cuda/octree 3 3e-2 -DORDER_FREE=1 -DSTEPS=3 -DCURVATURE_CARD=1 -DTOL=1e-4 -DFIXED_MESH=1
  # curvature-card.h: all the methods, then a solver
  run "curvature 2D"             curvature cuda/double/quadtree
  run "curvature 2D, axi"        curvature cuda/double/quadtree -DAXIS=1
  run "curvature 3D"             curvature cuda/double/octree
  run "curvature 2D, float"      curvature cuda/quadtree
  run "curvature 3D, float"      curvature cuda/octree
  run "drop 2D, curvature"       grid drop cuda/double/quadtree 2 1e-8 -DORDER_FREE=1 -DWALLS=1 -DREDUCED=1 -DCURVATURE_CARD=1
  run "drop 3D, curvature"       grid drop cuda/double/octree 3 1e-8 -DORDER_FREE=1 -DSTEPS=3 -DCURVATURE_CARD=1
  run "dump 2D, GPU"             snapshot dump cuda/double/quadtree 2 1e-9 -DBGHOSTS=2
  run "dump 2D, GPU, walls"      snapshot dump cuda/double/quadtree 2 1e-9 -DBGHOSTS=2 -DWALLS=1
  run "dump 3D, GPU"             snapshot dump cuda/double/octree 3 1e-9 -DBGHOSTS=2
  run "dump 3D, GPU, walls"      snapshot dump cuda/double/octree 3 1e-9 -DBGHOSTS=2 -DWALLS=1
  # which fields are copied
  run "dump 2D, copies"          grid dump-copies cuda/double/quadtree 2 1e-12
  run "dump 3D, copies"          grid dump-copies cuda/double/octree 3 1e-12
  run "dump 3D, float"           snapshot dump cuda/octree 3 1e-5 -DBGHOSTS=2 -DWALLS=1
  # a restart, in cases where the last bit decides nothing: with more steps, Basilisk
  # alone also differs, when its snapshot is changed by 4e-16
  run "restart 2D, GPU"          snapshot drop cuda/double/quadtree 2 1e-8 -DRESTART=1 -DORDER_FREE=1 -DSTEPS=8 -DCURVATURE_CARD=1
  run "restart 2D, GPU, walls"   snapshot drop cuda/double/quadtree 2 1e-8 -DRESTART=1 -DORDER_FREE=1 -DSTEPS=4 -DWALLS=1 -DCURVATURE_CARD=1
  run "restart 3D, GPU"          snapshot drop cuda/double/octree 3 1e-8 -DRESTART=1 -DORDER_FREE=1 -DSTEPS=2 -DCURVATURE_CARD=1
  run "drop 2D, GPU"             grid drop cuda/double/quadtree 2 1e-8 -DORDER_FREE=1
  run "drop 2D, GPU, walls"      grid drop cuda/double/quadtree 2 1e-8 -DORDER_FREE=1 -DWALLS=1
  run "drop 2D, GPU, reduced"    grid drop cuda/double/quadtree 2 1e-8 -DORDER_FREE=1 -DWALLS=1 -DREDUCED=1
  run "drop 3D, GPU"             grid drop cuda/double/octree 3 1e-8 -DORDER_FREE=1 -DSTEPS=3
  run "drop 3D, GPU, walls"      grid drop cuda/double/octree 3 1e-8 -DORDER_FREE=1 -DWALLS=1 -DSTEPS=3
  run "flow 2D"                  grid flow cuda/double/quadtree 2 1e-10
  run "flow 2D, walls"           grid flow cuda/double/quadtree 2 1e-10 -DWALLS=1
  run "flow 3D"                  grid flow cuda/double/octree 3 1e-10
  run "flow 3D, walls"           grid flow cuda/double/octree 3 1e-10 -DWALLS=1
  run "flow 3D, jacobi"          grid flow cuda/double/octree 3 1e-10 -DJACOBI=1
  run "flow 2D, walls, renumber" grid flow cuda/double/quadtree 2 1e-10 -DWALLS=1 -DRENUMBER=1
  run "flow 3D, renumber"        grid flow cuda/double/octree 3 1e-10 -DRENUMBER=1
  run "drop 2D, walls, renumber" grid drop cuda/double/quadtree 2 1e-8 -DORDER_FREE=1 -DWALLS=1 -DRENUMBER=1
  run "flow 3D, float"           grid flow cuda/octree 3 1e-2 -DTOLERANCE_FLOAT=1
  # poisson_mixed() against poisson() of Basilisk
  run "mixed 2D"                 grid poisson cuda/double/quadtree 2 1e-9 -DCASE=0
  run "mixed 2D, alpha"          grid poisson cuda/double/quadtree 2 1e-9 -DCASE=1
  run "mixed 2D, alpha, walls"   grid poisson cuda/double/quadtree 2 1e-9 -DCASE=1 -DWALLS=1
  run "mixed 2D, lambda, walls"  grid poisson cuda/double/quadtree 2 1e-9 -DCASE=2 -DWALLS=1
  run "mixed 3D, walls"          grid poisson cuda/double/octree 3 1e-9 -DCASE=0 -DWALLS=1
  run "mixed 3D, alpha"          grid poisson cuda/double/octree 3 1e-9 -DCASE=1
  run "mixed 3D, alpha, walls"   grid poisson cuda/double/octree 3 1e-9 -DCASE=1 -DWALLS=1
  run "mixed 3D, lambda"         grid poisson cuda/double/octree 3 1e-9 -DCASE=2
  run "mixed 3D, constants"      grid poisson cuda/double/octree 3 1e-9 -DCASE=3 -DWALLS=1
  run "mixed 2D, changed"        grid poisson cuda/double/quadtree 2 1e-7 -DCASE=4
  run "mixed 2D, restriction"    grid poisson cuda/double/quadtree 2 1e-9 -DCASE=5
  run "mixed 3D, restriction"    grid poisson cuda/double/octree 3 1e-9 -DCASE=5
  run "mixed 2D, float, changed" grid poisson cuda/quadtree 2 1e-4 -DCASE=4
  run "mixed 2D, float"          grid poisson cuda/quadtree 2 1e-3 -DCASE=1 -DWALLS=1
  run "mixed 3D, float"          grid poisson cuda/octree 3 1e-4 -DCASE=2 -DWALLS=1
  # and in the Navier-Stokes solver. The solutions are as close as the tolerance
  run "mixed flow 2D, walls"     grid flow cuda/double/quadtree 2 1e-6 -DPOISSON_MIXED=1 -DWALLS=1
  run "mixed flow 3D"            grid flow cuda/double/octree 3 1e-6 -DPOISSON_MIXED=1
  run "mixed drop 2D, walls"     grid drop cuda/double/quadtree 2 1e-7 -DORDER_FREE=1 -DWALLS=1 -DPOISSON_MIXED=1 -DTOL=1e-12 -DSTEPS=3
  run "mixed drop 3D"            grid drop cuda/double/octree 3 1e-7 -DORDER_FREE=1 -DPOISSON_MIXED=1 -DTOL=1e-12 -DSTEPS=1
fi
wait

[ ${#names[@]} = 0 ] && { echo "no test is called '$only'"; exit 1; }
failed=0
for n in "${!names[@]}"; do
  if [ "$(cat $B/$n/status 2>/dev/null)" = 0 ]; then
    printf 'ok      %-24s %s\n' "${names[$n]}" "$(tail -1 $B/$n/log)"
    [ $verbose = 1 ] && sed 's/^/          /' $B/$n/log
  else
    printf 'FAILED  %s\n' "${names[$n]}"
    sed 's/^/          /' $B/$n/log
    failed=$((failed + 1))
  fi
done
[ $failed = 0 ] && echo "all ${#names[@]} tests passed" ||
  echo "$failed of ${#names[@]} tests failed"
exit $((failed > 0))
