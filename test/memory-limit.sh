#!/usr/bin/env bash
# How many cells fit on the card, with how many scalars? Runs the examples of "Memory
# limits" and "Large meshes" in the README, one after the other:
#
#   solver   the Poisson solver alone, with 2 scalars, level 11: bench-limit.cu
#   single   Navier-Stokes, 23 scalars, level 12, single precision: deep-ring.c
#   double   the same in double precision, for three sizes
#   stop     the same without reserving the room: it must stop with a message
#
# usage: ./memory-limit.sh [solver] [single] [double] [stop]     default: all of them
#        ./memory-limit.sh single|double LEVEL ERROR RESERVE     another size: see deep-ring.c
#
# All of them take about 6 minutes. The sizes are for a card with 6 GB. The computer needs 9 GB of free memory: if it runs
# out, the graphics driver can hang, so the programs cannot use more. Another program on the
# card changes the results. Nothing is written in src/ or in this folder.

[ -x "$BASILISK/qcc" ] || {
  echo "memory-limit.sh: warning: qcc was not found in BASILISK='$BASILISK'." \
    "Set it first: export BASILISK=/path/to/basilisk/src" >&2; exit 1; }
export BASILISK=$(realpath "$BASILISK")
cd "$(dirname "$0")" || exit 1
usage() { sed -n '2,16s/^# \?//p' "${0##*/}"; exit 1; }
custom=()
case "$#:$1" in
  4:single|4:double) [[ $2 =~ ^[0-9]+$ ]] && custom=("$@") ;;
esac
if [ ${#custom[@]} = 0 ]; then
  for arg in "$@"; do
    case $arg in solver|single|double|stop) ;; *) usage ;; esac
  done
  [ $# = 0 ] && set -- solver single double stop
fi

for tool in nvcc nvidia-smi systemd-run; do
  command -v $tool > /dev/null || { echo "$tool was not found"; exit 1; }
done
B=$(mktemp -d) || exit 1
pid= meter=
trap '[ -n "$pid$meter" ] && kill $pid $meter 2> /dev/null; rm -rf "$B"' EXIT
trap 'exit 1' INT TERM
failed=0
cp deep-ring.c $B

compile() {                             # name of the program, grid
  [ -x $B/$1 ] || ../compile.sh -grid=$2 $B/deep-ring.c -o $B/$1 > $B/log 2>&1 ||
    { cat $B/log; exit 1; }
}

# Runs a program alone on the card, with the same lock as test.sh and bench.sh. Sets
# `memory`, the most used on the card in MB (read about 50 times per second, so a very short
# peak can be missed), and `status`
exec 9> ${XDG_RUNTIME_DIR:-/tmp}/gpu-tree.lock
watch() {
  flock 9
  nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits \
    -lms 20 > $B/memory 2>&1 9>&- &
  meter=$!
  systemd-run --user --scope -q -p MemoryMax=9G -p MemorySwapMax=0 \
    timeout 600 "$@" > $B/out 2>&1 9>&- &
  pid=$!
  wait $pid; status=$? pid=
  kill $meter; wait $meter 2> /dev/null; meter=
  memory=$(grep -E '^[0-9]+$' $B/memory | sort -n | tail -1)
  flock -u 9
}

header() {
  printf '%-8s %6s %9s %9s %9s %8s %10s %8s\n' "" level leaves cells room scalars \
    "card (MB)" "s/step"
}

flow() {                                # single or double, level, error, reserved
  compile $1 $([ $1 = double ] && echo cuda/double/octree || echo cuda/octree)
  watch $B/$1 $2 $3 12 0.03 $4
  if [ $status = 0 ]; then
    awk -v name=$1 -v memory=$memory '/^depth/ {
      printf "%-8s %6d %8.1fM %8.1fM %8.1fM %8d %10d %8.2f\n", name, $2, $4/1e6,
        $6/1e6, $8/1e6, $10, memory, $12 }' $B/out
  else
    printf '%-8s %6d stopped: %s\n' $1 $2 "$(grep -v '^$' $B/out | tail -1)"
  fi
  return $status
}

nvidia-smi --id=0 --query-gpu=name,memory.total,memory.used --format=csv,noheader
if [ ${#custom[@]} != 0 ]; then
  header; flow "${custom[@]}"; exit
fi

for case in "$@"; do
  echo; echo "$case:"
  case $case in
    solver)
      for f in nano-vdb family-pool tree; do
        gcc -std=c99 -O2 -fopenmp -Ddimension=3 -c ../$f.c -o $B/$f.o || exit 1
      done
      nvcc -arch=${CUDA_ARCH:-sm_86} -O2 -Ddimension=3 -I.. bench-limit.cu $B/*.o -lgomp \
        -o $B/limit || exit 1
      watch $B/limit 11 44 150
      grep -E "radius|^ +[0-9]+\.[0-9]+ .*\)$" $B/out | sed -n '1p;$p'
      echo "  at most $memory MB on the card"
      if [ $status != 0 ] || ! grep -q "card against CPU: 0 differences" $B/out; then
        tail -3 $B/out; failed=1
      fi ;;
    single)
      header; flow single 12 0.0025 24 || failed=1 ;;
    double)
      header
      flow double 12 0.01 0    || failed=1
      flow double 12 0.0045 14 || failed=1
      flow double 12 0.0039 14 || failed=1 ;;
    stop)
      header
      if flow double 12 0.0039 0; then
        echo "  it did not stop: this card has more memory"
      elif ! grep -q "not enough memory on the card" $B/out; then
        tail -3 $B/out; failed=1
      fi ;;
  esac
done
[ $failed = 0 ] || echo "FAILED"
exit $failed
