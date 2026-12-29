/* foreach_region(): regular points in a box, on an adapted mesh. The boxes are inside,
   partly outside or completely outside of the domain, flat, on the edges between cells,
   and with more or fewer points than cells. Prints for each box the number of points
   which are in the domain, and sums which depend on the cell found for each point. */
#ifndef SIZE
# define SIZE 1.
#endif
#define MAXLEVEL (dimension == 2 ? 7 : 5)

scalar a[], hit[];
coord gp;                              /* a position which is a global variable */

/* the same numbers in all the programs */
static double between (double min, double max)
{
  static unsigned int seed = 1;
  seed = 1664525u*seed + 1013904223u;
  return min + (max - min)*(seed >> 8)/16777216.;
}

/* locate() of Basilisk misses some points which are just below the edge of a cell,
   because of rounding, when L0 is not a power of 2: to compare with it, the boxes are
   moved a little. Without this, we only check that each point is found once */
static bool count_only = false;

static void region (const char * name, coord box[2], coord n)
{
  static int which = 0;
#if PERIODIC
  /* outside of a periodic domain, locate() of Basilisk finds some points, in the
     copies of the cells near the edges. The card does not: only boxes inside */
  double left = X0, right = X0 + L0*(1. - 1e-9);
  for (int k = 0; k < 2; k++)
    box[k] = (coord){ clamp (box[k].x, left, right), clamp (box[k].y, left, right),
		      clamp (box[k].z, left, right) };
#endif
  if (SIZE != 1. && !count_only)
    for (int k = 0; k < 2; k++)
      box[k].x += 1.234e-3*L0, box[k].y += 1.234e-3*L0, box[k].z += 1.234e-3*L0;
  coord p, m = n;
  long c = 0;
  double s1 = 0., s2 = 0., s3 = 0., low = HUGE, high = - HUGE;
  /* m: the loop changes the numbers below 1 */
  foreach_region (p, box, m, reduction(+:c) reduction(+:s1) reduction(+:s2)
		  reduction(+:s3) reduction(min:low) reduction(max:high)) {
    c++;
    s1 += a[]*(1. + p.x - 2.*p.y + 3.*p.z);
    s2 += interpolate_linear (point, a, p.x, p.y, p.z);
    /* the point must be in the cell */
    s3 += sq (x - p.x) + sq (y - p.y) + level*Delta;
    if (x < low) low = x;
    if (y > high) high = y;
  }
  if (count_only) {
    bool inside = true;
    for (int k = 0; k < 2; k++)
      foreach_dimension()
	if (box[k].x < X0 || box[k].x > X0 + L0*(box[0].x == box[1].x ? 0.999 : 1.))
	  inside = false;
    if (inside && c != ((long) m.x)*((long) m.y)*((long) m.z))
      fprintf (stderr, "error: %s: %ld points found of %gx%gx%g\n",
	       name, c, m.x, m.y, m.z);
    return;
  }
  double t = max (c, 1);
  if (c == 0)
    low = high = 0.;
  printf ("%s %d %ld %g %g %g", name, which++, c, m.x, m.y, m.z);
#if dimension == 3
  printf (" 0 0");
#else
  printf (" 0");
#endif
  printf (" %.17g %.17g %.17g %.17g %.17g\n", s1/t, s2/t, s3/t, low, high);
}

static void regions (void)
{
  double o = X0, L = L0, c = X0 + L0/2.;
#define BOX(...) (coord[2]){__VA_ARGS__}
  region ("all", BOX({o,o,o},{o + L,o + L,o + L}), (coord){16,16,16});
  region ("fine", BOX({o,o,c},{o + L,o + L,c}), (coord){300,300,1});
  region ("coarse", BOX({o,o,o},{o + L,o + L,o + L}), (coord){3,2,2});
  region ("one", BOX({c,c,c},{c,c,c}), (coord){1,1,1});
  region ("zero", BOX({o,o,o},{o + L,o + L,o + L}), (coord){5,0,0});
  region ("slice", BOX({c,o,o},{c,o + L,o + L}), (coord){1,64,64});
  region ("same", BOX({c,o,c},{c,o + L,c}), (coord){7,64,3});
  region ("reverse", BOX({o + L,o + L,o + L},{o,o,o}), (coord){20,17,9});
  region ("left", BOX({o,o,o},{o,o + L,o + L}), (coord){1,40,40});
  region ("right", BOX({o + L,o,o},{o + L,o + L,o + L}), (coord){1,40,40});
  region ("edges", BOX({o - L/64.,o - L/64.,c},{o + L - L/64.,o + L - L/64.,c}),
	  (coord){32,32,1});
  region ("thin", BOX({c - 1e-9*L,o,c},{c + 1e-9*L,o + L,c}), (coord){9,30,1});
  region ("many", BOX({c + L/16.,c,c},{c + L/8.,c + 1e-5*L,c}), (coord){20000,2,1});
  region ("larger", BOX({o - L,o - L,c - L/9.},{o + 2.*L,o + 2.*L,c + L/9.}),
	  (coord){50,60,4});
  region ("outside", BOX({o + 2.*L,o,c},{o + 3.*L,o + L,c}), (coord){10,10,1});
  region ("three", BOX({o,o,o},{o + L,o + L,c}), (coord){10,10,3});
  for (int i = 0; i < 40; i++) {
    coord box[2], n;
    for (int k = 0; k < 2; k++)
      box[k] = (coord){ between (o - L/4., o + 5./4.*L), between (o - L/4., o + 5./4.*L),
			between (o - L/4., o + 5./4.*L) };
    n.x = (int) between (1, 80), n.y = (int) between (1, 80), n.z = (int) between (1, 9);
    region ("random", box, n);
  }

  if (count_only)
    return;

  /* a global variable, and a field which is written */
  foreach()
    hit[] = 0.;
  coord box[2] = {{o + L/5.,o,c},{o + L,o + L/1.5,c}}, n = {11,13,1};
  double s = 0.;
  foreach_region (gp, box, n, reduction(+:s)) {
    hit[] = 1.;
    if (gp.x <= c)
      s += gp.y;
  }
  double h = 0.;
  foreach (reduction(+:h))
    h += hit[]*(1. + x + y);
  printf ("global 0 0 0 0 0 0%s %.17g %.17g\n", dimension == 3 ? " 0" : "", s, h);

#if ARRAY
  double v[11*13];
  for (int i = 0; i < 11*13; i++)
    v[i] = - HUGE;
  coord p;
  foreach_region (p, box, n, reduction(max:v[:11*13])) {
    int i = (p.x - box[0].x)/(box[1].x - box[0].x)*n.x;
    int j = (p.y - box[0].y)/(box[1].y - box[0].y)*n.y;
    v[13*i + j] = a[];
  }
  for (int i = 0; i < 11*13; i++)
    printf ("array %d 0 0 0 0 0%s %.17g\n", i, dimension == 3 ? " 0" : "", v[i]);
#endif
}

int main()
{
#if PERIODIC
  periodic (right);
  periodic (top);
#endif
  size (SIZE);
  origin (- SIZE/2., - SIZE/2., - SIZE/2.);
  init_grid (1);                                       /* one leaf */
  foreach()
    a[] = 3.;
  regions();
  init_grid (8);
  refine (level < MAXLEVEL && sq(x - 0.1*L0) + sq(y) + sq(z) <
	  sq((0.4 - 0.04*level)*L0));
  foreach()
    a[] = sin (3.*x/L0) + 2.*cos (5.*y/L0) + x*z/sq(L0) + level;
  regions();
#if _GPU
  count_only = true;
  for (int i = 0; i < 5; i++)
    regions();
#endif
}
