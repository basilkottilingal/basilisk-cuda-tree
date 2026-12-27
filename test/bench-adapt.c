/**
# Times adapt_wavelet() on a moving front, against Basilisk's

A sphere with a sharp side moves by one cell of the finest level between two
calls. See bench.sh. usage: bench-adapt LEVEL

The time of Basilisk includes the next boundary(), which rebuilds its lists of
cells: ours does all this before it returns. */

#include "utils.h"
#include "tree-fields.h"
#include "test-tree.h"
#include "test-adapt.h"

#define N 7 // calls of each kind

void gpu_wait (void);

static int compare_double (const void * a, const void * b)
{
  double x = *((const double *) a), y = *((const double *) b);
  return (x > y) - (x < y);
}

static double median (double * a, int n)
{
  qsort (a, n, sizeof (double), compare_double);
  return a[n/2];
}

/* back and forth, so that the sphere stays in the box */
static double move (double x0, double step)
{
  static int direction = 1;
  if (direction*x0 > 1.)
    direction = - direction;
  return x0 + direction*step;
}

int main (int argc, char * argv[])
{
  int maxlevel = argc > 1 ? atoi (argv[1]) : 6;
  double tolerance = 1e-2, radius = 2.;
  L0 = 8.;
  origin (-L0/2., -L0/2., -L0/2.);
  double step = L0/(1 << maxlevel), width = 2.*step, x0 = -0.5;
  init_grid (8);
  scalar T[];
#define front() (1. - tanh ((sqrt (sq(x - x0) + sq(y) + sq(z)) - radius)/width))/2.
  for (int l = 0; l < maxlevel + 2; l++) {
    foreach()
      T[] = front();
    adapt_wavelet ({T}, &tolerance, maxlevel);
  }
  TreeIds t = {0};
  TreeLinks h = {0};
  tree_ids_update (&t);
  tree_links_update (&h, &t);
  void * our = our_like (&h, 0), * card = our_card (our, 1, L0);
  int nleaves = our_links (our)->nleaves, ncells = t.n;

  static const char * names[] = {"error", "copy", "mesh", "links", "lists",
				 "fill"};
  double ms[6][N], total[N], basilisk[N], refined[N], coarsened[N];
  for (int i = 0; i < 2*N; i++) {
    x0 = move (x0, step);
    our_front (card, 0, x0, radius, width);
    int n[2];
    if (i % 2) { // the steps
      double s[6];
      our_adapt (card, 1, &tolerance, maxlevel, 1, n, s);
      for (int k = 0; k < 6; k++)
	ms[k][i/2] = s[k];
      refined[i/2] = n[0], coarsened[i/2] = n[1];
    }
    else { // the total, without waiting between the steps
      gpu_wait();
      timer tm = timer_start();
      our_adapt (card, 1, &tolerance, maxlevel, 1, n, NULL);
      gpu_wait();
      total[i/2] = 1e3*timer_elapsed (tm);
    }
    foreach()
      T[] = front();
    timer tm = timer_start();
    adapt_wavelet ({T}, &tolerance, maxlevel);
    boundary ({T});
    if (i % 2)
      basilisk[i/2] = 1e3*timer_elapsed (tm);
    our_update (our); // only for the next line
    if (our_links (our)->nleaves != grid->n) {
      printf ("bench-adapt: not the same mesh: %d and %ld leaves\n",
	      our_links (our)->nleaves, grid->n);
      return 1;
    }
  }

  double nr = median (refined, N), nc = median (coarsened, N);
  printf ("%d leaves, %d cells; %g refined, %g coarsened at each call "
	  "(%.1f%% of the leaves)\n", nleaves, ncells, nr, nc,
	  100.*(nr + TREE_NCHILDREN*nc)/nleaves);
  double sum = 0.;
  for (int k = 0; k < 6; k++) {
    double m = median (ms[k], N);
    printf ("  %-10s %8.2f\n", names[k], m);
    sum += m;
  }
  printf ("  %-10s %8.2f   (%.2f when each step waits)\n", "total",
	  median (total, N), sum);
  printf ("  %-10s %8.2f\n", "Basilisk", median (basilisk, N));

  /* Do the ids get worse with time? The same mesh with new ids */
  for (int i = 0; i < 30; i++) {
    int n[2];
    x0 = move (x0, step);
    our_front (card, 0, x0, radius, width);
    our_adapt (card, 1, &tolerance, maxlevel, 1, n, NULL);
  }
  our_update (our);
  double old = our_laplacian_time (card), used = our_used (our);
  void * fresh = our_like (our_links (our), 0);
  void * card1 = our_card (fresh, 1, L0);
  // the same values too: a field of zeros is slower
  our_front (card1, 0, x0, radius, width);
  double new = our_laplacian_time (card1);
  old = min (old, our_laplacian_time (card)); // the order must not matter
  new = min (new, our_laplacian_time (card1));
  printf ("  after %d calls: %.0f%% of the ids are in use, laplacian "
	  "%.4f ms, with new ids %.4f ms\n", 2*N + 30, 100.*used, old, new);
  our_card_free (card);
  our_card_free (card1);
  our_free (our);
  our_free (fresh);
  tree_links_free (&h);
  tree_ids_free (&t);
  return 0;
}
