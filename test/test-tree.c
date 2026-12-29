/**
# Our tree (tree.c) against Basilisk's

The same random changes are made in both, then everything is compared: cells,
flags, links, lists and values. See compare-tree.h.

usage: test-tree MAXLEVEL PERIODIC (0: no, 1: x, 3: all) ROUNDS [SEED] */

#include "utils.h"
#include "compare-tree.h"

static unsigned long seed = 1;
static int pick (int n) // 0 <= pick (n) < n
{
  seed = seed*6364136223846793005UL + 1442695040888963407UL;
  return (seed >> 33) % n;
}

static Point point_at (int l, const int * x)
{
  Point point = {0};
  point.level = l;
  point.i = x[0];
#if dimension > 1
  point.j = x[1];
#endif
#if dimension > 2
  point.k = x[2];
#endif
  return point;
}

/* Basilisk does not fill the ghost cells which only touch halo cells, or
   which are too far: they are not compared. They get our values, since they
   can be read when several cells are refined before the next boundary(). */

static double compare_values (const void * our, int s, TreeIds * t, scalar p,
			      scalar mark, long * nghost)
{
  reset ({mark}, 0.);
  for (int l = 0; l <= depth(); l++)
    foreach_boundary_level (l)
      mark[] = tree_basilisk_fills (point);
  const Real * filled = tree_field_get (t, mark);

  const TreeLinks * a = our_links (our);
  int * m = make_map (our, t);
  const Real * f = our_data (our, s), * g = tree_field_get (t, p);
  double emax = 0.;
  for (int id = 0; id < a->n; id++)
    if (a->flags[id]) {
      int r = m[id];
      if ((a->flags[id] & TREE_NODE_IS_BOUNDARY) && filled[r] != 1. &&
	  !tree_id_is_root_copy (t, r)) {
	((real *) (tree_cell_data (t->index[r].level, t->index[r].x) +
		   sizeof (Cell)))[p.i] = f[id];
	continue;
      }
      double e = fabs (f[id] - g[r])/(1. + fabs (g[r]));
      CHECK (e <= 1e-12);
      emax = max (emax, e);
      *nghost += (a->flags[id] & TREE_NODE_IS_BOUNDARY) != 0;
    }
  free (m);
  return emax;
}

#if TEST_GPU
/* the kernels on the links of our tree, against those of the reference */
static void compare_gpu (void * our, int s, TreeIds * t, const TreeLinks * b,
			 scalar p, const TreeBC * bc)
{
  const TreeLinks * h[2] = {our_links (our), b};
  const Real * f[2] = {our_data (our, s), tree_field_get (t, p)};
  Real * r[2][3];
  int niter[2];
  for (int i = 0; i < 2; i++) {
    TreeLinks d = {0};
    gpu_links_upload (&d, h[i]);
    CHECK (gpu_links_differ (&d, h[i]) == 0);
    Real * a = gpu_field_new (d.max), * lap = gpu_field_new (d.max);
    Real * sol = gpu_field_new (d.max);
    FaceField g = gpu_face_new (d.max);
    Real * leaves = (Real *) malloc (h[i]->n*sizeof (Real));
    for (int id = 0; id < h[i]->n; id++)
      leaves[id] = h[i]->flags[id] & TREE_NODE_LEAF ? f[i][id] : 0.;
    gpu_field_upload (a, leaves, h[i]->n);
    gpu_boundary (&d, a, bc, L0);
    gpu_face_gradient (&d, a, g, L0);
    gpu_flux_matching (&d, g);
    gpu_divergence (&d, g, lap, L0);
    TreeMgStats mg = gpu_poisson (&d, sol, a, bc, -1., 1e-8, 4, L0);
    CHECK (mg.i > 1 && mg.resa < 1e-6*mg.resb);
    niter[i] = mg.i;
    Real * v[] = {a, lap, sol};
    for (int k = 0; k < 3; k++) {
      r[i][k] = (Real *) malloc (h[i]->n*sizeof (Real));
      gpu_field_download (r[i][k], v[k], h[i]->n);
    }
    free (leaves);
    gpu_field_free (a), gpu_field_free (lap), gpu_field_free (sol);
    gpu_face_free (&g);
    gpu_links_free (&d);
  }
  int * m = make_map (our, t);
  for (int k = 0; k < 3; k++) {
    double emax = 0., big = 0.;
    for (int e = 0; e < b->nleaves; e++)
      big = max (big, fabs (r[1][k][b->leaves[e]]));
    for (int e = 0; e < h[0]->nleaves; e++) {
      int id = h[0]->leaves[e];
      emax = max (emax, fabs (r[0][k][id] - r[1][k][m[id]])/big);
    }
    CHECK (big > 0. && emax < 1e-12);
    printf ("  GPU, %s: difference %.1e\n",
	    (const char *[]){"boundary", "divergence", "poisson"}[k], emax);
  }
  CHECK (niter[0] == niter[1]);
  printf ("  poisson: %d and %d iterations\n", niter[0], niter[1]);
  free (m);
  for (int k = 0; k < 6; k++)
    free (r[k/3][k%3]);
}
#endif

int main (int argc, char * argv[])
{
  int maxlevel = argc > 1 ? atoi (argv[1]) : 5;
  int periodic = argc > 2 ? atoi (argv[2]) : 0;
  int rounds = argc > 3 ? atoi (argv[3]) : 40;
  seed = argc > 4 ? atoi (argv[4]) : 1;
  L0 = 8.;
  origin (-L0/2., -L0/2., -L0/2.);
  if (periodic)
    periodic (right);
#if dimension > 1
  if (periodic > 1)
    periodic (top);
#endif
#if dimension > 2
  if (periodic > 1)
    periodic (front);
#endif
  int axes = periodic > 1 ? 7 : periodic;
  TreeIds t = {0};
  TreeLinks h = {0};

  for (int l = 0; l <= 3; l++) { // uniform
    init_grid (1 << l);
    tree_ids_update (&t);
    tree_links_update (&h, &t);
    void * our = our_new (l, axes);
    compare (our, &t, &h);
    our_free (our);
  }

  init_grid (1);
  void * our = our_new (0, axes);
  scalar p[], mark[];
  reset ({p}, 0.); // also the ghost cells which are never filled
  TreeBC bc[6];
  for (int b = 0; b < 6; b++)
    bc[b] = tree_neumann (0.);
  if (!periodic) {
    p[right] = dirichlet (3.);    bc[0] = tree_dirichlet (3.);
    p[left] = neumann (5.);       bc[1] = tree_neumann (5.);
  }
  our_scalar (our); // one which is never used
  int s = our_scalar (our);
  tree_ids_update (&t);
  for (int id = 0; id < t.n; id++)
    our_data (our, s)[id] = 0.;
  foreach (serial)
    p[] = 1.;
  our_data (our, s)[our_next (our, -1)] = 1.;
  boundary ({p});
  our_boundary (our, s, bc, L0);

  long nrefine = 0, ncoarsen = 0, nrefused = 0, nadded = 0, nremoved = 0;
  long nghost = 0;
  int biggest = 0;
  double emax = 0.;
  for (int r = 0; r < rounds; r++) {
    /* grows, then shrinks, then grows again...  the last rounds grow */
    int grows = ((rounds - 1 - r)/10) % 2 == 0;
    int nops = r % 5 == 0 ? 1 : 1 + pick (60);
    for (int o = 0; o < nops; o++) {
      const TreeLinks * a = our_links (our);
      int refine = pick (100) < (grows ? 85 : 15), id = -1;
      /* a random cell, found from the top. Often close to a corner */
      int corner = pick (4) == 0;
      id = our_next (our, -1);
      while (tree_is_refined (a->flags[id])) {
	int next = a->child[id] + (corner ? 0 : pick (TREE_NCHILDREN));
	if (!refine && !tree_is_refined (a->flags[next]))
	  break; // the last refined cell
	id = next;
      }
      int l = tree_level (a, id), x[dimension];
      for (int d = 0; d < dimension; d++)
	x[d] = tree_x (a, id, d);
      Point point = point_at (l, x);
      bool refined = tree_is_refined (a->flags[id]);
      if (refine && !refined && l < maxlevel) {
	double v = pick (1000)/100.;
	our_data (our, s)[id] = v;
	((real *) (tree_cell_data (l, x) + sizeof (Cell)))[p.i] = v;
	refine_cell (point, {p}, 0, NULL);
	int first = our_refine (our, id);
	CHECK (first >= 0 && first == our_links (our)->child[id]);
	CHECK (our_get (our, l, x) == id);
	nrefine++;
      }
      else if (!refine && refined) {
	bool done = coarsen_cell (point, {p});
	CHECK (our_refine (our, id) == -1);
	CHECK (our_coarsen (our, id) == done);
	if (done)
	  ncoarsen++;
	else
	  nrefused++;
      }
      else if (!refined)
	CHECK (our_coarsen (our, id) == 0);
    }
    int added, removed;
    our_changes (our, &added, &removed);
    nadded += added, nremoved += removed;
    if (pick (3)) { // sometimes the ids are kept for several rounds
      our_commit (our);
      if (!pick (4))
	our_order (our);
    }
    p.stencil.bc = 0;   // boundary() cannot know that p was changed
    boundary ({p});
    if (tree_is_full()) { // then boundary() only fills the finest level
      restriction ({p});
      for (int l = 0; l <= depth(); l++)
	boundary_iterate (level, {p}, l);
    }
    our_boundary (our, s, bc, L0); // this updates the lists
    tree_ids_update (&t);
    tree_links_update (&h, &t);
    compare (our, &t, &h);
    emax = max (emax, compare_values (our, s, &t, p, mark, &nghost));
    biggest = max (biggest, t.n);
  }
  CHECK (nrefine > rounds && ncoarsen > rounds && nrefused > 0);
  CHECK (nadded > 0 && nremoved > 0 && (axes == (1 << dimension) - 1 ||
					axes == 7 || nghost > 0));
  printf ("  %ld refined, %ld coarsened, %ld refused; %d cells at most, "
	  "depth %d; values: %.1e\n", nrefine, ncoarsen, nrefused, biggest,
	  depth(), emax);
#if TEST_GPU
  compare_gpu (our, s, &t, &h, p, bc);
#endif

  /* everything is coarsened again: only level 0 must be left */
  for (int l = maxlevel; l >= 0; l--) {
    const TreeLinks * a = our_links (our);
    for (int id = 0; id < a->n; id++)
      if (a->flags[id] && tree_is_refined (a->flags[id]) && tree_level (a, id) == l)
	CHECK (our_coarsen (our, id));
  }
  our_update (our);
  our_commit (our);
  CHECK (our_check (our) == 0);
  CHECK (our_links (our)->nleaves == 1 && our_links (our)->nactive == 1);
  our_free (our);
  tree_links_free (&h);
  tree_ids_free (&t);
  printf ("%ld checks, %ld failures\n", checks, failures);
  return failures > 0;
}
