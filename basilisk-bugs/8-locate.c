/* locate() finds no cell for some points inside of the domain. Here 16x16 regular
   points, on a mesh with several levels */

int main()
{
  size (2.7);
  origin (-1.35, -1.35);
  init_grid (8);
  refine (level < 7 && sq(x - 0.1*L0) + sq(y) < sq((0.4 - 0.04*level)*L0));
  int n = 16, missed = 0;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++) {
      double xp = X0 + L0/n*(i + 0.5), yp = Y0 + L0/n*(j + 0.5);
      Point point = locate (xp, yp);
      if (point.level < 0 && missed++ == 0) {
	fprintf (stderr, "first point missed: %.17g %.17g\n", xp, yp);
	for (int l = 5; l <= 7; l++) {
	  double a = (xp - X0)/L0*(1 << l), b = (yp - Y0)/L0*(1 << l);
	  fprintf (stderr, "level %d: %.17g %.17g, with 2 ghost cells %.17g %.17g\n",
		   l, a, b, a + 2, b + 2);
	}
      }
    }
  fprintf (stderr, "%d of %d points missed\n", missed, n*n);
}
