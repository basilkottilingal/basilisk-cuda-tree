/* A long simulation: a drop falls into a pool, and then a new one each unit of time. It
   looks for what short tests do not show: leaks, a drift of the volume, NaN, steps which
   get slower. Not in test.sh, as it takes about 10 minutes. From this folder:

     ../compile.sh -grid=cuda/double/octree long-drops.c -o /tmp/long-drops
     /tmp/long-drops

   -DTEND=2.5       a shorter run (default: 10)
   -DMAXLEVEL=6     a coarser mesh (default: 7)
   -DSLICES=1       also writes slices of f and T in the current folder: slice-TIME

   Every 50 steps it prints one line, see watch() below. At the end: "ok", or "FAILED" and
   an exit status of 1.

   Two runs do not give exactly the same numbers on the card, for example 599 and 608 steps
   for the same time. Compare the behaviour, not the digits.

   The tracer T can get very large values: this is a bug of vof.h, with all the grids, see
   basilisk-bugs/10-tracer.c. So T is printed, but not checked */

#include <sys/time.h>
#include "navier-stokes/centered.h"
#include "two-phase.h"
#include "curvature-card.h"
#include "tension.h"
#include "reduced.h"
#if TREE_CARD
# include "renumbering-event.h"
int cudaMemGetInfo (size_t *, size_t *);
#endif

#ifndef MAXLEVEL
# define MAXLEVEL 7
#endif
#ifndef TEND
# define TEND 10.
#endif

scalar T[];
u.t[bottom] = dirichlet (0.);
u.r[bottom] = dirichlet (0.);

static double volume0, tracer0;         /* at the start, and with the new drops */
static double start;
static int failed = 0;

static double seconds()
{
  struct timeval t;
  gettimeofday (&t, NULL);
  return t.tv_sec + 1e-6*t.tv_usec;
}

int main()
{
  size (1.);
  origin (-0.5, -0.5, -0.5);
  rho1 = 1., rho2 = 0.05;
  mu1 = 5e-4, mu2 = 5e-5;
  f.sigma = 0.01;
  G.y = -4.;
  f.tracers = {T};
  TOLERANCE = 1e-3;
  DT = 5e-3;
  N = 32;
  run();
  return failed;
}

/* the first drop, and the pool */
#define SHAPE max (sq(0.12) - sq(x - 0.013) - sq(y - 0.05) - sq(z + 0.017), -0.253 - y)

event init (i = 0)
{
  for (int l = 0; l < 3; l++) {
    fraction (f, SHAPE);
    adapt_wavelet ({f}, (double[]){1e-3}, MAXLEVEL, 3);
  }
  fraction (f, SHAPE);
  foreach() {
    u.y[] = y > -0.1 ? - 1.2*f[] : 0.;
    T[] = y > -0.1 ? f[] : 0.;
  }
}

/* a new drop at t = 1, 2, 3..., each at another place */
event drops (t = 1.; t += 1.)
{
  if (t < TEND - 0.5) {
    double xc = 0.25*sin (2.4*t), zc = 0.25*cos (1.7*t), r = 0.09;
    double before = 0., after = 0., tracer_before = 0., tracer_after = 0.;
    scalar g[];
    foreach (reduction(+:before) reduction(+:tracer_before))
      before += f[]*dv(), tracer_before += T[]*dv();
    refine (sq(x - xc) + sq(y - 0.25) + sq(z - zc) < sq(r + 2.*Delta) &&
	    level < MAXLEVEL);
    fraction (g, sq(r) - sq(x - xc) - sq(y - 0.25) - sq(z - zc));
    foreach() {
      double added = g[] > f[] ? g[] - f[] : 0.;
      if (added > 0.) {
	f[] += added, T[] += added;
	u.y[] = - 1.5*g[] + (1. - g[])*u.y[];
      }
    }
    foreach (reduction(+:after) reduction(+:tracer_after))
      after += f[]*dv(), tracer_after += T[]*dv();
    volume0 += after - before, tracer0 += tracer_after - tracer_before;
    fprintf (stderr, "# drop at t = %g, volume %.5g\n", t, after - before);
  }
}

event adapt (i++)
  adapt_wavelet ({f, u}, (double[]){1e-3, 0.03, 0.03, 0.03}, MAXLEVEL, 3);

/* The columns:
   dV/V dT/T     relative change of the volume and of the tracer, without the new drops
   ke umax       kinetic energy, largest velocity
   fmin-0 fmax-1 how far f is outside of 0 and 1
   mgp mgpf mgu  iterations of the solvers, resp: residual of the pressure
   h par av cen  how the curvature was found: heights, parabola, average, centroids
   fields kernels cardMB rssMB   must not grow all the time
   cells idmax   cells and ghost cells, and the room for them
   cpu-card      volume calculated on the CPU minus on the card, every 200 steps
   bad           values of u and p which are not finite, every 200 steps */
event watch (i += 50)
{
  double V = 0., VT = 0., ke = 0., umax = 0., fmin1 = 1., fmax1 = 0.;
  long leaves = 0, bad = 0;
  foreach (reduction(+:V) reduction(+:VT) reduction(+:ke) reduction(max:umax)
	   reduction(min:fmin1) reduction(max:fmax1) reduction(+:leaves)) {
    V += f[]*dv(), VT += T[]*dv(), leaves++;
    double q = 0.;
    foreach_dimension()
      q += sq(u.x[]);
    ke += 0.5*rho(f[])*q*dv();
    if (q > umax)
      umax = q;
    if (f[] < fmin1)
      fmin1 = f[];
    if (f[] > fmax1)
      fmax1 = f[];
  }
  umax = sqrt (umax);

  double on_cpu = V;                    /* are the copies to the CPU right? */
  if (i % 200 == 0) {
    on_cpu = 0.;
    foreach (serial, reduction(+:on_cpu) reduction(+:bad)) {
      on_cpu += f[]*dv();
      foreach_dimension()
	if (!isfinite (u.x[]))
	  bad++;
      if (!isfinite (p[]))
	bad++;
    }
  }

  scalar kappa[];
  cstats s = curvature (f, kappa);

  static double last = 0.;
  static int ilast = 0;
  if (i == 0)
    volume0 = V, tracer0 = VT, start = seconds();
  double now = seconds(), ms = i > ilast ? 1e3*(now - last)/(i - ilast) : 0.;
  last = now, ilast = i;

  long rss = 0;                         /* memory of the program, in pages */
  FILE * fp = fopen ("/proc/self/statm", "r");
  if (fp) {
    if (fscanf (fp, "%*d %ld", &rss) != 1)
      rss = 0;
    fclose (fp);
  }
  double card = 0.;
  long kernels = 0, cells = 0, idmax = 0;
#if TREE_CARD
  size_t available, total;
  cudaMemGetInfo (&available, &total);
  card = (total - available)/1048576.;
  kernels = _nkernels;
  cells = grid->tn;
  idmax = (long) family_max (_tree->pool) << dimension;
#endif
  int fields = datasize/sizeof(real);

  if (i == 0)
    fprintf (stderr, "i t dt leaves dV/V dT/T ke umax fmin-0 fmax-1 mgp mgpf mgu resp "
	     "h par av cen fields kernels cardMB rssMB ms/step cells idmax cpu-card bad\n");
  fprintf (stderr, "%d %.4f %.2e %ld %.2e %.2e %.5g %.4f %.1e %.1e %d %d %d %.1e "
	   "%d %d %d %d %d %ld %.0f %.0f %.1f %ld %ld %.1e %ld\n",
	   i, t, dt, leaves, V/volume0 - 1., VT/tracer0 - 1., ke, umax, fmin1, fmax1 - 1.,
	   mgp.i, mgpf.i, mgu.i, mgp.resa, s.h, s.f, s.a, s.c,
	   fields, kernels, card, rss*4096./1048576., ms, cells, idmax, on_cpu - V, bad);

  static int fields0 = 0;
  if (i == 50)
    fields0 = fields;
  const char * problem =
    !isfinite (umax) || umax > 100. || bad ? "values which are not finite, or too large" :
    fabs (V/volume0 - 1.) > 1e-3 ? "the volume changes" :
    fabs (on_cpu - V) > 1e-5*V ? "not the same values on the CPU" :
    i > 50 && fields > fields0 ? "the number of fields grows" : NULL;
  if (problem) {
    fprintf (stderr, "FAILED at step %d: %s\n", i, problem);
    failed = 1;
    return 1;
  }
}

#if SLICES
event slices (t = {1.3, 2.3, 4.3, 6.3, 8.3, 10.})
{
  char name[80];
  sprintf (name, "slice-%.2f", t);
  FILE * fp = fopen (name, "w");
  foreach (serial)
    if (z > 0. && z < Delta)
      fprintf (fp, "%g %g %g %g %g\n", x, y, Delta, f[], T[]);
  fclose (fp);
}
#endif

event finish (t = TEND)
{
  fprintf (stderr, "ok: %d steps, %.1f s\n", i, seconds() - start);
  return 1;
}
