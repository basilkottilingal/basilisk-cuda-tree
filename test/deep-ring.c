/**
# A vortex ring with a thin core: how deep, and how many cells?

The flow is that of grid/ring.c, but the core can be thin, so that the mesh needs deep
levels in a small part of the box. It shows if such a mesh fits on the card and what a
step costs. It does not check that the flow is right. See memory-limit.sh, which runs it
with several sizes.

usage: deep-ring [LEVEL [ERROR [STEPS [CORE [RESERVE]]]]]

  LEVEL     maximum level (12)
  ERROR     error allowed on the velocity: smaller for more cells (0.01)
  STEPS     number of time steps (12). The first 5 are not in the time per step
  CORE      radius of the core. The ring has a radius of 1, and the box a size of 8 (0.03)
  RESERVE   room for this many millions of cells, or 0 (0). Without it the room doubles each
            time it is full, and both the old and the new arrays must fit on the card

From this folder:

  ../compile.sh -grid=cuda/double/octree deep-ring.c -o /tmp/deep-ring
  /tmp/deep-ring 12 0.01 */

#include "navier-stokes/centered.h"

#define WARMUP 5
int maxlevel = 12, nsteps = 12;
double error = 0.01, core = 0.03, reserve = 0.;
static timer start;

int main (int argc, char * argv[])
{
  if (argc > 1) maxlevel = atoi (argv[1]);
  if (argc > 2) error = atof (argv[2]);
  if (argc > 3) nsteps = atoi (argv[3]);
  if (argc > 4) core = atof (argv[4]);
  if (argc > 5) reserve = atof (argv[5]);
  if (maxlevel < 3 || maxlevel > 15 || error <= 0. || nsteps < 1 || core <= 0.) {
    fprintf (stderr, "usage: deep-ring [LEVEL [ERROR [STEPS [CORE [RESERVE]]]]]\n");
    return 1;
  }
  L0 = 8.;
  origin (-L0/2., -L0/2., -L0/2.);
  const face vector muc[] = {2e-3, 2e-3, 2e-3};
  mu = muc;
  /* a thin core must be seen by the first mesh, or it is never refined */
  N = 1 << min (maxlevel, core < 0.09 ? 7 : 5);
  run();
}

/* the curl of a vector potential, so without divergence */
static void ring()
{
  double c = core/1.2;
  foreach() {
    double r = sqrt (x*x + y*y);
    double e = c*exp (-((r - 1.)*(r - 1.) + z*z)/(core*core));
    u.x[] = 2.*z/(core*core)*x*e;
    u.y[] = 2.*z/(core*core)*y*e;
    u.z[] = e*(2. - 2.*r*(r - 1.)/(core*core));
  }
}

event init (i = 0)
{
#if TREE_CARD
  if (reserve > 0.)
    family_reserve (_tree->pool, reserve*1e6/(1 << dimension));
#endif
  ring();
  for (int l = 0; l < 20; l++) {
    astats s = adapt_wavelet ((scalar *){u}, (double[]){error,error,error},
			      maxlevel, 3);
    ring();
    if (!s.nf && !s.nc)
      break;
  }
}

event adapt (i++)
  adapt_wavelet ((scalar *){u}, (double[]){error,error,error}, maxlevel, 3);

event warmup (i = WARMUP)
{
  device_synchronize();
  start = timer_start();
}

event finish (i = nsteps, last)
{
  device_synchronize();
  double seconds = i > WARMUP ? timer_elapsed (start)/(i - WARMUP) : 0.;
  double energy = 0.;
  foreach (reduction(+:energy))
    energy += dv()*(sq(u.x[]) + sq(u.y[]) + sq(u.z[]))/2.;
  /* the cells are those of the tree: refined, halo and ghost cells too */
  printf ("depth %d leaves %ld ", depth(), (long) grid->tn);
#if TREE_CARD
  tree_update (_tree); // the CPU does not count them at each step
  printf ("cells %d room %d ", _tree->links.n, _tree->links.max);
#endif
  printf ("scalars %ld step %.3f energy %.6g\n",
	  (long) (datasize/sizeof (real)), seconds, energy);
  if (!(energy > 0.)) { // also if it is NaN
    printf ("FAILED: there is no flow\n");
    exit (1);
  }
}
