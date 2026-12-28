/**
# A deep Basilisk mesh, looked up on the GPU

The mesh is refined along a small circle. Every cell looks for itself,
its 26 neighbours, its parent and its first child in a kernel. The
answers are compared with the addresses of the cells in Basilisk's tree.

See test.sh. usage: test-tree-gpu LEVEL */

#include "utils.h"
#include "tree-ids.h"

double gpu_lookup (const NanoVDB * m, const int * q, int * out, int n);

#define NQ 29

int main (int argc, char * argv[])
{
  int maxlevel = argc > 1 ? atoi (argv[1]) : TREE_MAX_DEPTH;
  L0 = 8.;
  origin (-L0/2., -L0/2., -L0/2.);
  init_grid (16);
  refine (level < maxlevel &&
	  sqrt (sq(sqrt (sq(x - 0.7) + sq(y - 0.3)) - 0.05) + sq(z - 0.1))
	  < 1.5*Delta);

  TreeIds t = {0};
  timer tm = timer_start();
  tree_ids_update (&t);
  double update = timer_elapsed (tm);

  int n = t.n*NQ;
  int * q = malloc (4*sizeof(int)*(size_t) n), * out = malloc (sizeof(int)*(size_t) n);
  for (int id = 0; id < t.n; id++) {
    TreeCell c = t.index[id];
    for (int m = 0; m < NQ; m++) {
      int * p = q + 4*((size_t) id*NQ + m);
      if (m < 27) { // itself and its neighbours
	p[0] = c.level;
	p[1] = c.x[0] + m/9 - 1, p[2] = c.x[1] + m/3%3 - 1, p[3] = c.x[2] + m%3 - 1;
      }
      else if (m == 27) { // parent
	p[0] = c.level - 1;
	for (int d = 0; d < 3; d++) p[1 + d] = (c.x[d] + GHOSTS)/2;
      }
      else { // first child
	p[0] = c.level + 1;
	for (int d = 0; d < 3; d++) p[1 + d] = 2*c.x[d] - GHOSTS;
      }
    }
  }
  double ms = gpu_lookup (&t.lookup, q, out, n);

  long failures = 0, found = 0;
  for (int m = 0; m < n; m++) {
    int * p = q + 4*(size_t) m, id = out[m];
    if (!tree_id_is_used (&t, m/NQ))
      continue;
    char * data = tree_cell_data (p[0], p + 1);
    bool ok = data ? id >= 0 && id < t.n &&
      tree_cell_data (t.index[id].level, t.index[id].x) == data : id == NVDB_NONE;
    if (m % NQ == 13 && id != m/NQ) // itself
      ok = false;
    if (!ok && failures++ < 5)
      printf ("level %d (%d,%d,%d): got %d\n", p[0], p[1], p[2], p[3], id);
    found += data != NULL;
  }
  for (int l = 0; l <= depth(); l++)
    printf ("level %2d: %d cells\n", l, t.start[l + 1] - t.start[l]);
  size_t top = 0;
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    if (t.lookup.top[l]) top += nvdb_top_size (l)*sizeof(int);
  printf ("update %.1f ms, kernel %.2f ms, top %.1f MB, middle %.1f MB, leaf %.1f MB, "
	  "leaf slots used %.0f%%\n", 1e3*update, ms, top/1e6,
	  t.lookup.nmiddle*4.*NVDB_MIDDLE_SLOTS/1e6,
	  t.lookup.nleaf*4.*NVDB_LEAF_SLOTS/1e6,
	  100.*t.n/(t.lookup.nleaf*(double) NVDB_LEAF_SLOTS));
  printf ("GPU: depth %d, %d cells, %d checks (%ld found), %ld failures\n",
	  depth(), t.n, n, found, failures);
  free (q); free (out);
  tree_ids_free (&t);
  return failures > 0 || depth() != maxlevel;
}
