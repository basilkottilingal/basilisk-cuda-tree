/**
# Three-dimensional Taylor--Green vortex

Smooth vortices stretch each other, and break up into turbulence. The box is
periodic, of size 2 pi. The mesh follows the vortices.

    taylor-green-3D LEVEL TEND RE DT_FRAME [UE]

With -DCOMPRESSIBLE=1: compressible gas without viscosity (RE is ignored),
Mach number MACH.

A dump file frame-NNNN is written for each picture. */

#if COMPRESSIBLE
# include "compressible.h"
# ifndef MACH
#  define MACH 0.5
# endif
#else
# include "navier-stokes/centered.h"
#endif

int maxlevel = 6;
double tend = 10., Re = 400., dtframe = 0.5, ue = 0.02;
static timer t0;

int main (int argc, char * argv[])
{
  if (argc > 1) maxlevel = atoi (argv[1]);
  if (argc > 2) tend = atof (argv[2]);
  if (argc > 3) Re = atof (argv[3]);
  if (argc > 4) dtframe = atof (argv[4]);
  if (argc > 5) ue = atof (argv[5]);
  L0 = 2.*pi;
  origin (-pi, -pi, -pi);
  foreach_dimension()
    periodic (right);
#if !COMPRESSIBLE
  const face vector muc[] = {1./Re, 1./Re, 1./Re};
  mu = muc;
#endif
  N = 1 << min (maxlevel, 6);
  t0 = timer_start();
  run();
}

static void taylor_green()
{
#if COMPRESSIBLE
  double p0 = 1./(gammao*sq(MACH));
  foreach() {
    double u1 = sin(x)*cos(y)*cos(z), v1 = - cos(x)*sin(y)*cos(z);
    double p1 = p0 + (cos(2.*x) + cos(2.*y))*(cos(2.*z) + 2.)/16.;
    double r1 = p1/p0;           // the temperature is uniform
    rho[] = r1;
    w.x[] = r1*u1, w.y[] = r1*v1, w.z[] = 0.;
    E[] = p1/(gammao - 1.) + r1*(sq(u1) + sq(v1))/2.;
  }
#else
  foreach() {
    u.x[] = sin(x)*cos(y)*cos(z);
    u.y[] = - cos(x)*sin(y)*cos(z);
    u.z[] = 0.;
  }
#endif
}

#if COMPRESSIBLE
# define VELOCITY w
#else
# define VELOCITY u
#endif

event init (i = 0)
{
  taylor_green();
}

event adapt (i++)
  adapt_wavelet ((scalar *){VELOCITY}, (double[]){ue,ue,ue}, maxlevel, 4);

event logfile (i += 10)
{
  double ke = 0.;
  foreach (reduction(+:ke))
#if COMPRESSIBLE
    ke += dv()*(sq(w.x[]) + sq(w.y[]) + sq(w.z[]))/(2.*rho[]);
#else
    ke += dv()*(sq(u.x[]) + sq(u.y[]) + sq(u.z[]))/2.;
#endif
  fprintf (stderr, "%d t %g ke %g leaves %ld wall %.1f\n",
	   i, t, ke/cube(L0), (long) grid->tn, timer_elapsed (t0));
}

event frame (t = 0.; t += dtframe; t <= tend)
{
  vector v[];
  foreach()
    foreach_dimension()
#if COMPRESSIBLE
      v.x[] = w.x[]/rho[];
#else
      v.x[] = u.x[];
#endif
  char name[80];
  sprintf (name, "frame-%04d", (int)(t/dtframe + 0.5));
  dump (name, (scalar *){v});
}
