/* an array used in a function which a kernel calls: its dimensions are lost, on a GPU grid */
static double w[3] = {1.,2.,3.};
attribute { double (* mine) (Point point, scalar s); }
static double twice (Point point, scalar s) { return w[1]*s[]; }
scalar s[], r[];
int main() { init_grid (16); s.mine = twice; foreach() s[] = 2.;
  foreach() r[] = s.mine (point, s);
  double a = 0.; foreach (reduction(+:a)) a += r[]; printf ("%g, should be 4\n", a/256.); }
