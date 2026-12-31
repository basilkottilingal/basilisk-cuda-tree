/* a kernel calls twice() from times(), which has a parameter called val: qcc takes the
   val() of s[], in twice(), for this parameter. The same without embed.h */
scalar s[], b[];
static double twice (Point point, scalar s) { return 2.*s[]; }
static double times (Point point, scalar s, double val) { return val*twice (point, s); }
int main() { init_grid (4); foreach() s[] = 1.;
  foreach() b[] = times (point, s, 3.);
  foreach (serial) if (b[] != 6.) { fprintf (stderr, "wrong %g\n", b[]); exit (1); }
  fprintf (stderr, "right\n"); }
