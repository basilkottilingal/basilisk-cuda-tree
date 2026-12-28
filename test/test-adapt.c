/**
# adapt_wavelet() on the card against Basilisk's

Both adapt the same mesh to the same fields, then the meshes are compared cell
by cell, and the values too.

usage: test-adapt MAXLEVEL PERIODIC (0: no, 3: all) ROUNDS */

#include "utils.h"
#include "compare-tree.h"
#include "test-adapt.h"

/* the values of the leaves only, from Basilisk to the card */
static void send (void * our, void * card, int field, TreeIds * t, scalar s)
{
  const TreeLinks * a = our_links (our);
  int * m = make_map (our, t);
  const Real * f = tree_field_get (t, s);
  Real * g = (Real *) malloc (a->n*sizeof (Real));
  for (int id = 0; id < a->n; id++)
    g[id] = a->flags[id] & TREE_NODE_LEAF ? f[m[id]] : 1e30;
  our_set (card, field, g);
  free (g);
  free (m);
}

/* leaves and halo cells. boundary() of Basilisk does not fill the refined
   cells if the mesh is uniform */
static double check_values (void * our, void * card, int field, TreeIds * t,
			    scalar s)
{
  const TreeLinks * a = our_links (our);
  int * m = make_map (our, t);
  const Real * f = tree_field_get (t, s);
  Real * g = (Real *) malloc (a->n*sizeof (Real));
  our_get_field (card, field, g);
  double emax = 0.;
  for (int id = 0; id < a->n; id++)
    if (a->flags[id] & (TREE_NODE_LEAF | TREE_NODE_IS_HALO)) {
      double e = fabs (g[id] - f[m[id]]);
      CHECK (e <= 1e-12);
      emax = max (emax, e);
    }
  free (g);
  free (m);
  return emax;
}

/* A field equal to one must stay so in all the cells, new ones included, and
   also in the ghost cells which can be used */
static void check_one (void * our, void * card, int field)
{
  const TreeLinks * a = our_links (our);
  Real * g = (Real *) malloc (a->n*sizeof (Real));
  our_get_field (card, field, g);
  for (int id = 0; id < a->n; id++)
    if (a->flags[id] && !(a->flags[id] & TREE_NODE_IS_BOUNDARY))
      CHECK (g[id] == 1.);
  const HyperEdges * b = &a->edges[TREE_BOUNDARY];
  for (int e = 0; e < b->n; e++)
    CHECK (g[b->target[e]] == 1.);
  free (g);
}

/* The new ids are those of Basilisk's order: by level, along a z-order curve.
   Its ghost cells are elsewhere, and are not compared */
static void check_order (void * our, TreeIds * t)
{
  const TreeLinks * a = our_links (our);
  int * m = make_map (our, t), last = -1, level = -1;
  for (int id = 0; id < a->n; id++) {
    CHECK (a->flags[id] || id < a->start[1]);                /* no holes */
    if (a->flags[id] && !(a->flags[id] & TREE_NODE_IS_BOUNDARY)) {
      CHECK (tree_level (a, id) >= level);
      if (tree_level (a, id) > level)
        level = tree_level (a, id), last = -1;
      CHECK (m[id] > last);
      last = m[id];
    }
  }
  free (m);
}

static double ring (double x, double y, double z, double r0)
{
  double r = sqrt (x*x + y*y) - r0;
  return exp (-(r*r + z*z)/sq(0.3));
}

int main (int argc, char * argv[])
{
  int maxlevel = argc > 1 ? atoi (argv[1]) : 6;
  int periodic = argc > 2 ? atoi (argv[2]) : 0;
  int rounds = argc > 3 ? atoi (argv[3]) : 12;
  L0 = 8.;
  origin (-L0/2., -L0/2., -L0/2.);
  if (periodic) {
    periodic (right);
#if dimension > 1
    periodic (top);
#endif
#if dimension > 2
    periodic (front);
#endif
  }
  init_grid (8);
  scalar p[], q[], one[];
  TreeBC bc[6];
  for (int b = 0; b < 6; b++)
    bc[b] = tree_neumann (0.);
  if (!periodic) {
    p[right] = dirichlet (3.);    bc[0] = tree_dirichlet (3.);
    p[left] = neumann (5.);       bc[1] = tree_neumann (5.);
  }
  TreeIds t = {0};
  TreeLinks h = {0};
  tree_ids_update (&t);
  tree_links_update (&h, &t);
  void * our = our_like (&h, periodic ? 7 : 0);
  void * card = our_card (our, 3, L0);
  our_bc (card, 0, bc);
  compare (our, &t, &h);

  long nf = 0, nc = 0, nbalance = 0;
  int biggest = 0, smallest = 1 << 30, same = 0;
  double emax = 0.;
  for (int r = 0; r < rounds; r++) {
    /* the ring crosses the side of the box, with changes of the limits:
       several levels are then added or removed, one at each call */
    double shift = 0.5*(r/2);
    int top = r % 6 == 4 ? maxlevel - 2 : maxlevel, low = r % 5 == 3 ? 3 : 1;
    double tolerance = r == rounds - 1 ? 1e3 : 1e-2;
    foreach() {
      p[] = ring (x - shift, y, z, 1.);
      q[] = ring (x + 2. - shift, y - 1., z, 0.5);
      one[] = 1.;
    }
    boundary ({p, q, one});
    send (our, card, 0, &t, p);
    send (our, card, 1, &t, q);
    send (our, card, 2, &t, one);

    /* the second call uses the values which were interpolated by the first */
    for (int i = 0; i < 2; i++) {
      double tol[] = {tolerance, 3.*tolerance};
      int n[2];
      astats st = adapt_wavelet ({p, q}, tol, top, low, {p, q, one});
      our_adapt (card, 2, tol, top, low, n, NULL);
      CHECK (our_links_differ (card) == 0);
      tree_ids_update (&t);
      tree_links_update (&h, &t);
      long before = failures;
      compare (our, &t, &h);
      if (failures > before) {
	printf ("round %d: not the same mesh\n", r);
	return 1;
      }
      CHECK (n[1] == st.nc && n[0] >= st.nf);
      nf += n[0], nc += n[1], nbalance += n[0] - st.nf;
      same += n[0] == 0 && n[1] == 0;
      biggest = max (biggest, t.n), smallest = min (smallest, t.n);
      check_one (our, card, 2);
      boundary ({p, q});
      emax = max (emax, check_values (our, card, 0, &t, p));
      emax = max (emax, check_values (our, card, 1, &t, q));
      if (r % 3 == 1) {
	CHECK (our_renumber (card) == 0);
	CHECK (our_links_differ (card) == 0);
	compare (our, &t, &h);
	check_order (our, &t);
	check_values (our, card, 0, &t, p);
	check_one (our, card, 2);
      }
    }
  }
  CHECK (nf > 0 && nc > 0 && nbalance > 0 && emax > 0.);

  /* until only one cell is left. minlevel is 1: level 0 has no error, but its
     children can be removed only if it has one, so 2^d leaves must remain */
  for (int i = 0; i < maxlevel + 2; i++) {
    double tol[] = {1e3, 1e3};
    int n[2];
    foreach()
      p[] = 1., q[] = 1.;
    boundary ({p, q});
    adapt_wavelet ({p, q}, tol, maxlevel, 1, {p, q, one});
    our_adapt (card, 2, tol, maxlevel, 1, n, NULL);
    CHECK (our_links_differ (card) == 0);
    tree_ids_update (&t);
    tree_links_update (&h, &t);
    compare (our, &t, &h);
    check_one (our, card, 2);
  }
  CHECK (our_links (our)->nleaves == TREE_NCHILDREN);

  printf ("  %ld refined, %ld only for the balance, %ld coarsened; "
	  "%d to %d cells; unchanged %d times; values: %.1e\n",
	  nf, nbalance, nc, smallest, biggest, same, emax);
  /* the card follows any change of the mesh, not only those above */
  long changed = 0;
  for (int i = 0; i < 40; i++) {
    changed += our_random_changes (card, i % 4 == 0 ? 1 : 150, maxlevel);
    CHECK (our_links_differ (card) == 0);
    if (i % 5 == 0) {
      CHECK (our_renumber (card) == 0);
      CHECK (our_links_differ (card) == 0);
      CHECK (our_check (our) == 0);
    }
  }
  CHECK (changed > 1000);
  our_random_changes (card, 0, maxlevel);
  CHECK (our_links_differ (card) == 0);
  CHECK (our_links (our)->nleaves == 1);
  CHECK (our_renumber (card) == 0);
  CHECK (our_links_differ (card) == 0);
  for (int i = 0; i < 8; i++) {
    our_random_changes (card, 1 << i, maxlevel);
    CHECK (our_links_differ (card) == 0);
  }
  CHECK (our_links (our)->nleaves > 1);
  printf ("  random changes: %ld families\n", changed);
  our_card_free (card);
  our_free (our);
  tree_links_free (&h);
  tree_ids_free (&t);
  printf ("%ld checks, %ld failures\n", checks, failures);
  return failures > 0;
}
