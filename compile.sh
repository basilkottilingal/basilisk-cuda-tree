#!/bin/bash
# Compiles a Basilisk program with our own tree. The program does not change, only
# the grid:
#
#   compile.sh -grid=cuda/octree ring.c -o ring
#
#   -grid=cuda/octree, cuda/quadtree                  graphics card, single precision
#   -grid=cuda/double/octree, cuda/double/quadtree    graphics card, double precision
#   -grid=cpu/octree, cpu/quadtree                    our tree without the card
#
# All the other options are for qcc. Useful ones:
#   -DPRINTNKERNELS=1       at the end, how many kernels and how much was copied
#   -DPRINTKERNELERROR=1    show the kernels which do not compile
#   -DJACOBI=1              same relaxation on the card and on the CPU, to compare
#
# The libraries are kept in lib/ (or in $TREE_LIB), and are made again when a
# source file has changed. CUDA_ARCH: default sm_86.

here=$(cd "$(dirname "$0")" && pwd)
: ${BASILISK:=$(realpath "$here/../../src")}
export BASILISK
usage() { sed -n '2,20s/^# \?//p' "$0"; exit 1; }

grid= source= out= flags=() libs=()
while [ $# -gt 0 ]; do
  case $1 in
    -grid=*) grid=${1#-grid=} ;;
    -o)      out=$2; shift ;;
    -I)      flags+=("-I$(realpath "$2")"); shift ;;
    -I*)     flags+=("-I$(realpath "${1#-I}")") ;;
    -L*|-l*|-Wl,*) libs+=("$1") ;;
    -*)      flags+=("$1") ;;
    *.c)     [ -z "$source" ] || usage; source=$1 ;;
    *)       libs+=("$(realpath "$1")") ;;          # .o, .a
  esac
  shift
done
[ -f "$source" ] || usage
case $grid in
  *quadtree) dim=2 ;;
  *octree)   dim=3 ;;
  *)         usage ;;
esac
[ -f "$here/grid/$grid.h" ] || usage
real= name=$dim-double card=
case $grid in
  cuda/double/*) card=1 ;;
  cuda/*)        card=1 real=-DSINGLE_PRECISION name=$dim-float ;;
esac
out=$(realpath -m "${out:-${source%.c}}")

# The libraries: only one compile.sh at a time makes them
lib=${TREE_LIB:-$here/lib}/$name
mkdir -p "$lib" && echo '*' > "$(dirname "$lib")/.gitignore" || exit 1
exec 9> "$lib/lock"; flock 9
old() { # object: is it older than one of the sources?
  [ ! -f "$lib/$1" ] || [ -n "$(find "$here" -maxdepth 1 \
    \( -name '*.h' -o -name '*.c' -o -name '*.cu' -o -name '*.cuh' -o -name compile.sh \) \
    -newer "$lib/$1")" ]
}
# heights.h and embed.h ask for two layers of ghost cells: the libraries have both,
# and the program only fills those it needs (BGHOSTS)
real="$real -DBGHOSTS=2"
objects=() pids=()
cd "$here"
for f in tree family-pool nano-vdb; do
  objects+=("$lib/$f.o")
  old $f.o && { gcc -std=c99 -O2 $real -Ddimension=$dim -c $f.c -o "$lib/$f.o" & pids+=($!); }
done
if [ "$card" ]; then
  cuda=$(dirname "$(dirname "$(realpath "$(which nvcc)")")")
  objects+=("$lib/card.o" "$lib/headers.o")
  old headers.o && { gcc -c tree-card-headers.c -o "$lib/headers.o" & pids+=($!); }
  old card.o && { nvcc -arch=${CUDA_ARCH:-sm_86} -O2 $real -Ddimension=$dim \
    -c tree-card.cu -o "$lib/card.o" & pids+=($!); }
  libs+=("-L$cuda/lib64" "-Wl,-rpath,$cuda/lib64" -lnvrtc -lcudart_static -lcuda
	  -lstdc++ -ldl -lrt -lpthread)
fi
for p in "${pids[@]}"; do
  wait $p || { rm -f "$lib"/*.o; echo "compile.sh: the libraries do not compile"; exit 1; }
done
flock -u 9

# qcc only works from the folder of the program, and does not see the options which
# are after it
cd - > /dev/null; cd "$(dirname "$source")"
exec "$BASILISK/qcc" -O2 -disable-dimensions "${flags[@]}" -I"$here" \
  -grid=$grid "$(basename "$source")" "${objects[@]}" -o "$out" "${libs[@]}" -lm
