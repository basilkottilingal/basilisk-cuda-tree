#!/bin/bash
# Builds and runs all the tests, in parallel. Everything is built in a
# temporary folder: nothing is written here or in src/.
#
# usage: ./test.sh [-v] [nogpu]
#   -v      show the output of all the tests, not only of those which fail
#   nogpu   skip the tests which need a graphics card

cd "$(dirname "$0")" || exit 1
export BASILISK=$(realpath ../../src)
export ASAN_OPTIONS=detect_leaks=0   # Basilisk does not free everything at exit
SAN="-g -O1 -fsanitize=address,undefined"
B=$(mktemp -d) || exit 1
trap 'rm -rf "$B"' EXIT

verbose=0 gpu=1
for arg in "$@"; do
  case $arg in
    -v)    verbose=1 ;;
    nogpu) gpu=0 ;;
    *)     sed -n '2,7s/^# \?//p' "$0"; exit 1 ;;
  esac
done

# Each test runs in its own copy of this folder

# the lookup table against dense arrays: dimension
lookup() {
  gcc -std=c99 -Wall -Wextra $SAN -Ddimension=$1 \
    test-nano-vdb.c nano-vdb.c -o t && ./t
}

# the cell ids against Basilisk's tree: dimension grid level periodic
tree() {
  gcc -std=c99 $SAN -Ddimension=$1 -c nano-vdb.c -o nano-vdb.o &&
  $BASILISK/qcc -Wall $SAN -disable-dimensions -grid=$2 \
    test-tree-ids.c nano-vdb.o -o t -lm && ./t $3 $4
}

# the lookup table in a kernel against the CPU
kernel() {
  gcc -std=c99 -O2 -Ddimension=3 -c nano-vdb.c -o nano-vdb.o &&
  nvcc -arch=sm_86 -O2 -Ddimension=3 test-nano-vdb.cu nano-vdb.o -o t && ./t
}

# a Basilisk mesh, looked up in a kernel: level
treegpu() {
  gcc -std=c99 -O2 -Ddimension=3 -c nano-vdb.c -o nano-vdb.o &&
  nvcc -arch=sm_86 -O2 -Ddimension=3 -DNVDB_NO_MAIN -c test-nano-vdb.cu -o gpu.o &&
  $BASILISK/qcc -O2 -Wall -disable-dimensions -grid=octree \
    test-tree-gpu.c nano-vdb.o gpu.o -o t -L$(dirname $(which nvcc))/../lib64 \
    -lcudart_static -lstdc++ -ldl -lrt -lpthread -lm && ./t $1
}

names=()
run() { # name function arguments
  local dir=$B/${#names[@]}
  names+=("$1"); shift
  mkdir $dir && cp *.h *.c *.cu $dir
  ( cd $dir; "$@" > log 2>&1; echo $? > status ) &
}

run "lookup 1D"               lookup 1
run "lookup 2D"               lookup 2
run "lookup 3D"               lookup 3
run "tree 2D"                 tree 2 quadtree 7 0
run "tree 2D, periodic x"     tree 2 quadtree 7 1
run "tree 2D, periodic all"   tree 2 quadtree 7 3
run "tree 3D"                 tree 3 octree 6 0
run "tree 3D, periodic x"     tree 3 octree 6 1
run "tree 3D, periodic all"   tree 3 octree 6 3
if [ $gpu = 1 ]; then
  run "lookup 3D, GPU"        kernel
  run "tree 3D depth 15, GPU" treegpu 15
fi
wait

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
