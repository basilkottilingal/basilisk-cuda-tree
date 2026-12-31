/**
# Head-on collision of two vortex rings

Both rings are pushed towards each other by their own flow. They meet, grow
together, become unstable, and break up. The mesh only follows the vortices.

    colliding-rings LEVEL TEND RE DT_FRAME [UE]

RE is the circulation divided by the viscosity. A dump file frame-NNNN is
written for each picture. */

#include "navier-stokes/centered.h"
#include "renumbering-event.h"

#ifndef WAVE
# define WAVE 0.05       // size of the waviness
#endif

int maxlevel = 8;
double tend = 20., Re = 2000., dtframe = 0.5, ue = 0.01;
const double RING = 1., CORE = 0.2, HALF = 1.;   // radius, core, distance to z = 0
static timer t0;

int main (int argc, char * argv[])
{
  if (argc > 1) maxlevel = atoi (argv[1]);
  if (argc > 2) tend = atof (argv[2]);
  if (argc > 3) Re = atof (argv[3]);
  if (argc > 4) dtframe = atof (argv[4]);
  if (argc > 5) ue = atof (argv[5]);
  L0 = 12.;
  origin (-L0/2., -L0/2., -L0/2.);
  foreach_dimension()
    periodic (right);
  const face vector muc[] = {1./Re, 1./Re, 1./Re};
  mu = muc;
  N = 64;
  t0 = timer_start();
  run();
}

/**
The vorticity of two rings with a small waviness. The velocity is the curl of the
vector potential, thus without divergence. */

event init (i = 0)
{
  refine (level < maxlevel &&
	  fabs (sqrt (x*x + y*y) - RING) < 0.7 && fabs (fabs (z) - HALF) < 0.7);
  scalar ox[], oy[], px[], py[];
  foreach() {
    double r = sqrt (x*x + y*y) + 1e-12, a = atan2 (y, x), sum = 0.;
    double e1 = WAVE*(cos (5.*a + 1.) + cos (8.*a + 2.5) + cos (13.*a + 4.) + cos (21.*a));
    double e2 = WAVE*(cos (6.*a + 3.) + cos (9.*a + 0.5) + cos (14.*a + 5.) + cos (22.*a + 2.));
    double d1 = sq (r - RING*(1. + e1)) + sq (z + HALF);
    double d2 = sq (r - RING*(1. + e2)) + sq (z - HALF);
    sum = (exp (- d1/sq(CORE)) - exp (- d2/sq(CORE)))/(pi*sq(CORE));
    ox[] = sum*y/r;              // minus the vorticity, for Poisson
    oy[] = - sum*x/r;
    px[] = py[] = 0.;
  }
  poisson (px, ox, tolerance = 1e-4);
  poisson (py, oy, tolerance = 1e-4);
  foreach() {
    u.x[] = - (py[0,0,1] - py[0,0,-1])/(2.*Delta);
    u.y[] = (px[0,0,1] - px[0,0,-1])/(2.*Delta);
    u.z[] = (py[1] - py[-1] - px[0,1] + px[0,-1])/(2.*Delta);
  }
  adapt_wavelet ((scalar *){u}, (double[]){ue,ue,ue}, maxlevel, 4);
}

event adapt (i++)
  adapt_wavelet ((scalar *){u}, (double[]){ue,ue,ue}, maxlevel, 4);

event logfile (i += 20)
{
  double ke = 0., um = 0.;
  foreach (reduction(+:ke) reduction(max:um)) {
    ke += dv()*(sq(u.x[]) + sq(u.y[]) + sq(u.z[]))/2.;
    if (fabs (u.z[]) > um) um = fabs (u.z[]);
  }
  fprintf (stderr, "%d t %g ke %g uz %g leaves %ld wall %.1f\n",
	   i, t, ke, um, (long) grid->tn, timer_elapsed (t0));
}

event frame (t = 0.; t += dtframe; t <= tend)
{
  vector v[];
  foreach()
    foreach_dimension()
      v.x[] = u.x[];
  char name[80];
  sprintf (name, "frame-%04d", (int)(t/dtframe + 0.5));
  dump (name, (scalar *){v});
}
