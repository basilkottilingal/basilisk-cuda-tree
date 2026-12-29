/* A vortex in a box, or a periodic one, with the whole Navier-Stokes solver and
   an adapted mesh. Prints all the leaves: the same file must come out of all the
   grids. RENUMBER: with renumbering-event.h, which must not change the values */
#include "poisson-mixed.h"             /* only used with -DPOISSON_MIXED=1 */
#include "navier-stokes/centered.h"
#include "tracer.h"
#include "diffusion.h"
#if RENUMBER
# define RENUMBERING_STEPS 2
/* a value which is known from the place of the cell */
scalar place[];
# define PLACE (x + 2.*y + 4.*z)

/* once in two, all the fields are read on the CPU just before: their copies there
   are then in the old order */
event before_renumbering (i++)
{
  foreach()
    place[] = PLACE;
  if (i % 4 == 0)
    foreach_cell()
      if (is_leaf (cell) && place[] != PLACE)
	fprintf (stderr, "error: step %d: wrong place\n", i);
}

# include "renumbering-event.h"
#endif

#ifndef MAXLEVEL
# define MAXLEVEL (dimension == 2 ? 6 : 5)
#endif

scalar T[], * tracers = {T};

#if WALLS
u.n[left]  = dirichlet (0.);
u.t[left]  = dirichlet (0.);
u.t[top]   = dirichlet (1.);
u.n[right] = neumann (0.);
p[right]   = dirichlet (0.);
pf[right]  = dirichlet (0.);
T[bottom]  = dirichlet (1.);
#endif

int main()
{
#if !WALLS
  foreach_dimension()
    periodic (right);
#endif
  size (1.);
  origin (-0.5, -0.5, -0.5);
  const face vector muc[] = {1e-2, 1e-2, 1e-2};
  mu = muc;
#if TOLERANCE_FLOAT
  TOLERANCE = 1e-3;          /* single precision cannot do much better */
#else
  TOLERANCE = 1e-6;
#endif
  N = 16;
  run();
}

static void fields()
{
  /* not in the middle: where a velocity is zero by symmetry, its sign is only
     rounding, and the upwind scheme takes its side from it */
  foreach() {
    double X = x - 0.013, Y = y + 0.021, Z = z - 0.037;
    double e = exp (- 40.*(sq(X) + sq(Y) + sq(Z)));
    u.x[] = - 8.*Y*e;
    u.y[] = 8.*X*e;
    T[] = e;
  }
}

#if RENUMBER && TREE_CARD
/* are the ids in the best order? */
static bool ordered (void)
{
  int * list = qmalloc (family_used (_tree->pool), int);
  int n = tree_order (_tree, list), f = 0;
  while (f < n && list[f] == f)
    f++;
  free (list);
  return f == n;
}

static int nmixed = 0;                 /* how often the event had something to do */

event check_order (i++)
{
  if (i % RENUMBERING_STEPS == 0) {
    if (!ordered())
      fprintf (stderr, "error: step %d: not in order\n", i);
    if (gpu_renumber())
      fprintf (stderr, "error: step %d: renumbered twice\n", i);
    int nwrong = 0;
    foreach_cell()                                             /* on the CPU */
      if (is_leaf (cell))
	nwrong += (place[] != PLACE);
    if (nwrong)
      fprintf (stderr, "error: step %d: %d values moved\n", i, nwrong);
    update_cache();
    if (tree_errors (_tree))
      fprintf (stderr, "error: step %d: wrong tree\n", i);
  }
  else
    nmixed += !ordered();
}

event end_check (t = end)
  if (nmixed == 0)
    fprintf (stderr, "error: the ids were always in order\n");
#endif

event init (i = 0)
{
  for (int l = 0; l < 3; l++) {
    fields();
    adapt_wavelet ((scalar *){u}, (double[]){0.02,0.02,0.02}, MAXLEVEL, 3);
  }
  fields();
}

event tracer_diffusion (i++)
  diffusion (T, dt, mu);

event adapt (i++)
  adapt_wavelet ({T, u}, (double[]){0.02,0.02,0.02,0.02}, MAXLEVEL, 3);

event finish (i = 12)
{
  stats s = statsf (T);
  printf ("# step %d leaves %ld depth %d\n", i, grid->tn, depth());
  printf ("# values %.10g %.10g %.10g %.10g\n", t, s.sum, s.max, normf (u.x).rms);
  foreach_cell()                    /* always in the same order, unlike foreach() */
    if (is_leaf (cell)) {
      printf ("%d 0 0 1 1 %g %g", level, x, y);
#if dimension > 2
      printf (" %g", z);
#endif
      printf (" %.15g %.15g", T[], p[]);
      foreach_dimension()
	printf (" %.15g", u.x[]);
      printf ("\n");
    }
}
