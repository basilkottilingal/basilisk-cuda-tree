#!/bin/bash
# Multigrid in single, double and mixed precision: time of each part, memory and
# convergence, in 3D. See bench-poisson.cu.
#
# usage: ./bench-poisson.sh [LEVEL...]      from 5 to 9, default: 7 8 9
#
# One program at a time on the card. Leave the computer alone meanwhile.

cd "$(dirname "$0")" || exit 1
levels=("$@")
[ $# = 0 ] && levels=(7 8 9)
for l in "${levels[@]}"; do
  [[ $l == [5-9] ]] || { sed -n '2,7s/^# \?//p' "${0##*/}"; exit 1; }
done
B=$(mktemp -d) || exit 1
trap 'rm -rf "$B"' EXIT

build() { # float or double
  local P=; [ $1 = float ] && P=-DSINGLE_PRECISION
  mkdir $B/$1 && cp ../*.h ../*.c ../*.cu ../*.cuh bench-poisson.cu $B/$1 &&
  cd $B/$1 &&
  gcc -std=c99 -O2 -fopenmp $P -Ddimension=3 -c nano-vdb.c family-pool.c tree.c &&
  nvcc -arch=sm_86 -O2 $P -Ddimension=3 bench-poisson.cu *.o -lgomp -o bench
}
( build float  > $B/float.log  2>&1 || touch $B/failed ) &
( build double > $B/double.log 2>&1 || touch $B/failed ) &
wait
[ -e $B/failed ] && { cat $B/*.log; echo "bench-poisson.sh: it does not compile"; exit 1; }

for l in "${levels[@]}"; do
  $B/double/bench $l $B/rhs > $B/d && $B/float/bench $l $B/rhs > $B/f ||
    { echo "level $l FAILED"; exit 1; }
  # f: name single mixed; d: name double. The mixed solver is the same in both
  join -j 1 <(cat -n $B/f | awk '{print $2, $1, $3, $4}' | sort -k1,1) \
    <(sort -k1,1 $B/d) | sort -k2,2n |
    awk '{ if (NF == 5) print $1, $2, $3, $5, $4; else print }' | awk -v l=$l '
    function v(x) { return x == -1 ? "-" : x }
    $1 == "leaves" { leaves = $3; if ($3 != $4) bad = 1; next }
    $1 == "cells"  { if ($3 != $4 || bad) { print "not the same mesh"; exit 1 }
      printf "\nlevel %d: %d leaves, %d cells\n", l, leaves, $3
      printf "%-22s %10s %10s %10s   %s\n", "", "single", "double", "mixed", "double/mixed"
      next }
    {
      split ($1, n, ":")
      if (n[1] != kind) {
        kind = n[1]
        if (kind == "mem") print "memory (MB)"
        if (kind == "ms")  print "one iteration, 4 relaxations (ms)"
        if (kind == "res") print "residual after n iterations"
        if (kind == "solve" && !seen++) print "solution from zero: ms, iterations"
      }
      name = n[2] ? n[2] : n[1]
      if (kind == "solve")      { s = $3; d = $4; m = $5; next }
      if (kind == "iterations")
        printf "  tolerance %-10s %10s %10s %10s   %.2f\n", name,
          s < 0 ? "-" : s " (" $3 ")", d " (" $4 ")", m " (" $5 ")", d/m
      else
        printf "  %-20s %10s %10s %10s   %s\n", name, $3, $4, $5,
          kind == "res" || kind == "error" ? "" : sprintf ("%.2f", $4/$5)
    }' || exit 1
done
