/* embed.h does not compile with the GPU grids: see 12-names.c for the cause */
#include "embed.h"
#include "run.h"
scalar p[];
vector u[];
face vector mu[];
int main()
{
  init_grid (32);
  run();
}
event init (i = 0)
{
  solid (cs, fs, sq(x - 0.5) + sq(y - 0.5) - sq(0.3));
  u.n[embed] = dirichlet (0.);
  u.t[embed] = dirichlet (0.);
  foreach() {
    p[] = x;
    u.x[] = y, u.y[] = 0.;
  }
  foreach_face()
    mu.x[] = fm.x[];
  coord Fp, Fmu;
  embed_force (p, u, mu, &Fp, &Fmu);
  fprintf (stderr, "%.4f %.4f %.4f %.4f\n", Fp.x, Fp.y, Fmu.x, Fmu.y);
}
