#!/usr/bin/env bash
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
# The library of the grid is made by the Makefile, in lib/ (or in $TREE_LIB), and made
# again when a source file has changed. CUDA_ARCH: default sm_86.
#
# BASILISK must be the folder src/ of Basilisk, as its INSTALL file asks for:
#   export BASILISK=/path/to/basilisk/src

here=$(cd "$(dirname "$0")" && pwd)
usage() { sed -n '2,/^$/s/^# \?//p' "$0"; exit 1; }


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
[ -n "$grid" ] && [ -f "$here/grid/$grid.h" ] || usage
out=$(realpath -m "${out:-${source%.c}}")

if [ ! -x "$BASILISK/qcc" ]; then
  echo "compile.sh: warning: qcc was not found in BASILISK='$BASILISK'." \
    "Set it first: export BASILISK=/path/to/basilisk/src" >&2
  exit 1
fi
export BASILISK=$(realpath "$BASILISK")

# The library, and those of CUDA. Only one compile.sh at a time makes it
lib=$(realpath -m "${TREE_LIB:-$here/lib}")
mkdir -p "$lib" || exit 1
exec 9> "$lib/lock"; flock 9
link=$(env -u MAKEFLAGS make -s -j5 -f "$here/Makefile" link GRID=$grid TREE_LIB="$lib") ||
  { echo "compile.sh: the library could not be made" >&2; exit 1; }
flock -u 9

# qcc only works from the folder of the program, and does not see the options which
# are after it
cd "$(dirname "$source")"
exec "$BASILISK/qcc" -O2 -disable-dimensions "${flags[@]}" -I"$here" \
  -grid=$grid "$(basename "$source")" -o "$out" "${libs[@]}" $link -lm
