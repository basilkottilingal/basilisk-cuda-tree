#!/bin/bash
# Compares the speed of the GPU, in single and double precision, with that of
# Basilisk on the CPU in double precision, on 3D adapted meshes. The last
# operations change the mesh: they run on one core of the CPU, see bench.c.
#
# usage: ./bench.sh [-n] [LEVEL...]      from 4 to 8, default: 6 7 8
#   -n      do not save the results in bench.txt
#   THREADS=8 ./bench.sh   number of CPU threads (default: number of cores)
#
# The programs run one after the other. For good timings leave the computer
# alone meanwhile. Nothing is written in src/.

cd "$(dirname "$0")" || exit 1
export BASILISK=$(realpath ../../../src)
save=1 levels=()
for arg in "$@"; do
  case $arg in
    -n)       save=0 ;;
    [4-8])    levels+=("$arg") ;;
    *)        sed -n '2,12s/^# \?//p' "$0"; exit 1 ;;
  esac
done
[ ${#levels[@]} = 0 ] && levels=(6 7 8)
cores=$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)
THREADS=${THREADS:-$cores}

B=$(mktemp -d) || exit 1
trap 'rm -rf "$B"' EXIT
for p in float double cpu adapt; do
  mkdir $B/$p && cp ../*.h ../*.c ../*.cu ../*.cuh *.c *.h *.cu $B/$p || exit 1
done

QCC="$BASILISK/qcc -O2 -Wall -disable-dimensions -grid=octree"
CUDALIB="-L$(dirname $(which nvcc))/../lib64 -lcudart_static -lstdc++ -ldl -lrt -lpthread"

gpu() { # float or double
  local P=; [ $1 = float ] && P=-DSINGLE_PRECISION
  cd $B/$1 &&
  gcc -std=c99 -O2 $P -Ddimension=3 -c nano-vdb.c family-pool.c tree.c our-tree.c &&
  nvcc -arch=sm_86 -O2 $P -Ddimension=3 -c tree-gpu.cu test-heat.cu bench.cu &&
  $QCC $P -DBENCH_GPU=1 bench.c nano-vdb.o family-pool.o tree.o our-tree.o \
    tree-gpu.o test-heat.o bench.o \
    -o bench $CUDALIB -lm
}
# adapt_wavelet() on a moving front: Basilisk's, with threads, is in the same
# program
adapt() {
  cd $B/adapt &&
  gcc -std=c99 -O2 -fopenmp -Ddimension=3 -c nano-vdb.c family-pool.c tree.c our-tree.c &&
  nvcc -arch=sm_86 -O2 -Ddimension=3 -c test-adapt.cu -o gpu.o &&
  $QCC -fopenmp bench-adapt.c nano-vdb.o family-pool.o tree.o our-tree.o gpu.o \
    -o bench $CUDALIB -lm
}
cpu() {
  cd $B/cpu &&
  gcc -std=c99 -O2 -Ddimension=3 -c nano-vdb.c -o nano-vdb.o &&
  $QCC bench.c nano-vdb.o -o serial -lm &&
  $QCC -fopenmp bench.c nano-vdb.o -o openmp -lm
}
( gpu float  > $B/float.log  2>&1 || touch $B/failed ) &
( gpu double > $B/double.log 2>&1 || touch $B/failed ) &
( adapt      > $B/adapt.log  2>&1 || touch $B/failed ) &
( cpu        > $B/cpu.log    2>&1 || touch $B/failed ) &
wait
[ -e $B/failed ] && { cat $B/*.log; echo "bench.sh: it does not compile"; exit 1; }

results() {
  local commit=$(git log -1 --format='%h %s' 2>/dev/null | cut -c1-60)
  [ -n "$(git status --porcelain -- .. ':!bench.txt' 2>/dev/null)" ] &&
    commit="$commit (+ uncommitted changes)"
  echo "=== $(date '+%Y-%m-%d %H:%M')  $commit"
  echo "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader), $(
    lscpu | sed -n 's/^Model name: *//p')"
  echo "load before: CPU $(cut -d' ' -f1 /proc/loadavg), GPU $(
    nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)"
  local names=($($B/cpu/serial))
  for l in "${levels[@]}"; do
    local f d m s
    f=($($B/float/bench $l))  && d=($($B/double/bench $l)) &&
    m=($(OMP_NUM_THREADS=$THREADS $B/cpu/openmp $l)) &&
    s=($($B/cpu/serial $l)) || { echo "level $l FAILED"; return 1; }
    printf '\nlevel %d: %d leaves, %d cells (ms)\n' $l ${d[0]} ${d[1]}
    printf '%-12s %10s %10s %10s %10s   %s\n' "" "GPU float" "GPU double" \
      "CPU x$THREADS" "CPU x1" "double/float  CPU x$THREADS/GPU double"
    for i in "${!names[@]}"; do
      local c=$((i + 2))
      awk -v n=${names[$i]} -v f=${f[$c]} -v d=${d[$c]} -v m=${m[$c]} -v s=${s[$c]} \
        'BEGIN { printf "%-12s %10.4f %10.4f %10.3f %10.3f   %-12.2f  %.1f\n",
                 n, f, d, m, s, d/f, m/d }'
    done
  done
  for l in "${levels[@]}"; do
    printf '\nadapt_wavelet, moving front, level %d, double, CPU x%d (ms)\n' \
      $l $THREADS
    OMP_NUM_THREADS=$THREADS $B/adapt/bench $l || return 1
  done
  printf '\narithmetic only: float %d, double %d Gflop/s\n\n' ${f[-1]} ${d[-1]}
}

results > >(tee $B/results) || failed=1
wait
[ "$failed" ] && exit 1
[ $save = 1 ] && cat $B/results >> bench.txt && echo "added to $(realpath bench.txt)"
exit 0
