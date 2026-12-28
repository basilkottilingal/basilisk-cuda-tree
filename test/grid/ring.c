/**
# Vortex ring: uniform CUDA grid versus adaptive octree

Same source for both grids; the grid is chosen with qcc's -grid= option.
The initial velocity is the curl of a localised azimuthal vector
potential, so it is divergence-free analytically.

usage: ring LEVEL TEND */

#include "navier-stokes/centered.h"

#define WARMUP 5      // steps excluded from the timings
int maxlevel = 7;
double tend = 1.;
const double R = 1., S = 0.3, C = 0.25, UE = 0.01;

static timer t0;
static double cells = 0.; // cell updates since end of warm-up
static int i0 = 0;

int main (int argc, char * argv[])
{
  if (argc > 1) maxlevel = atoi (argv[1]);
  if (argc > 2) tend = atof (argv[2]);
  L0 = 8.;
  origin (-L0/2., -L0/2., -L0/2.);
  const face vector muc[] = {2e-3, 2e-3, 2e-3};
  mu = muc;
#if TREE
  N = 1 << min(maxlevel, 5);
#else
  N = 1 << maxlevel;
#endif
  run();
}

static void ring()
{
  foreach() {
    double r = sqrt (x*x + y*y);
    double e = C*exp (-((r - R)*(r - R) + z*z)/(S*S));
    u.x[] = 2.*z/(S*S)*x*e;
    u.y[] = 2.*z/(S*S)*y*e;
    u.z[] = e*(2. - 2.*r*(r - R)/(S*S));
  }
}

#if SKIP_HOST_BC
// Experiment: multigrid_restriction() fills coarse-level ghost cells in host
// memory, which the GPU never reads. Turn that host callback into a no-op.
static void no_level (const Boundary * b, scalar * list, int l) {}
#endif

event init (i = 0)
{
#if SKIP_HOST_BC
  for (Boundary ** b = boundaries; b && *b; b++)
    if ((*b)->level) (*b)->level = no_level;
#endif
  ring();
#if TREE
  for (int l = 0; l < 10; l++) {
    astats s = adapt_wavelet ((scalar *){u}, (double[]){UE,UE,UE}, maxlevel, 3);
    ring();
    if (!s.nf && !s.nc) break;
  }
#endif
}

#if TREE
event adapt (i++)
  adapt_wavelet ((scalar *){u}, (double[]){UE,UE,UE}, maxlevel, 3);
#endif

event count (i++, last)
{
  if (i == WARMUP) {
    device_synchronize();
#if TRACE
    FILE * fp = fopen ("/dev/null", "w");
    trace_print (fp, 0.); // also resets the counters: drops JIT and setup
    fclose (fp);
#endif
    t0 = timer_start(), i0 = i, cells = 0.;
  }
  else if (i > WARMUP)
    cells += grid->tn;
}

event finish (t = tend, last)
{
  device_synchronize();
  double w = timer_elapsed (t0);
  int n = i - i0;
  double ke = 0., umax = 0.;
  foreach (reduction(+:ke) reduction(max:umax)) {
    ke += dv()*(sq(u.x[]) + sq(u.y[]) + sq(u.z[]))/2.;
    if (fabs(u.z[]) > umax) umax = fabs(u.z[]);
  }
  fprintf (stderr, "RESULT level=%d t=%g steps=%d wall=%.4f ms_step=%.3f "
	   "cells=%ld meancells=%.0f Mcells_s=%.3f ke=%.6g umax=%.6g "
	   "mgp=%d mgpf=%d mgu=%d depth=%d\n",
	   maxlevel, t, n, w, 1e3*w/n, (long) grid->tn, cells/n, cells/w/1e6,
	   ke, umax, mgp.i, mgpf.i, mgu.i, depth());
}
