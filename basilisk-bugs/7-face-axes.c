/* foreach_face() with some of the axes, or in another order, in 3D */

face vector g[];

int main()
{
  init_grid (4);
  foreach_face()
    g.x[] = 0.;
#if ERROR
  foreach_face (y,z)          /* does not compile */
    g.y[] = 1.;
#else
  foreach_face (x,z,y)        /* compiles, but does not set all the faces */
    g.x[] = 1.;
  int bad = 0, n = 0;
  foreach_face (serial) {
    n++;
    if (g.x[] != 1.)
      bad++;
  }
  fprintf (stderr, "%d of %d faces not set\n", bad, n);
#endif
}
