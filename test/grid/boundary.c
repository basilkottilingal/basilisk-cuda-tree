/* foreach_boundary(): the leaves along each side of the domain, on meshes with one leaf,
   one level, and several levels. Prints for each side the number of leaves, and sums
   which depend on all what the loop gives. */
#define MAXLEVEL (dimension == 2 ? 7 : 5)

/* On periodic axes, foreach_boundary() of Basilisk visits some leaves through their copy
   outside of the domain: the values are right, but x is one period too far. To
   compare, only periodic functions of x are used, and we check that our x is inside */
#if PERIODIC_X
# define X cos (2.*pi*(x - X0)/L0)
#else
# define X x
#endif

scalar a[], b[];
a[left]   = dirichlet (y + 2.*z);
a[top]    = neumann (X);
a[right]  = dirichlet (sin (3.*y));

#if dimension == 3
# define END " 0"
#else
# define END ""
#endif

/* the side is an argument, as in discharge.h */
static void side (int mesh, int s)
{
  long n = 0, out = 0;
  double s1 = 0., s2 = 0., s3 = 0., low = HUGE, high = - HUGE;
  foreach_boundary (s, reduction(+:n) reduction(+:out) reduction(+:s1) reduction(+:s2)
		    reduction(+:s3) reduction(min:low) reduction(max:high)) {
    n++;
    s1 += Delta*(ig + 2*jg + 4*kg)*(1. + X + 2.*y + 4.*z);
    s2 += Delta*(a[] + 3.*a[ig,jg,kg]);              /* inside, and the ghost value */
    s3 += level*(1. + sq(X) + y*z) + a[-ig,-jg,-kg];
    if (a[ig,jg,kg] < low) low = a[ig,jg,kg];
    if (X + y + z > high) high = X + y + z;
    if (x < X0 || x > X0 + L0) out++;
  }
#if _GPU
  if (out)
    fprintf (stderr, "error: side %d: %ld positions outside of the domain\n", s, out);
#endif
  double t = max (n, 1);
  if (n == 0)
    low = high = 0.;
  printf ("side %d %d %ld 0 0 0%s %.17g %.17g %.17g %.17g %.17g\n", mesh, s, n, END,
	  s1/t, s2/t, s3/t, low, high);

  /* writing: in the leaf, then in the ghost cell */
  foreach()
    b[] = 0.;
  foreach_boundary (s)
    b[] += 1. + X + 2.*y;
  double h = 0., g = 0.;
  foreach (reduction(+:h))
    h += b[]*(1. + sq(x) + 3.*y + z);
  foreach_boundary (s)
    b[ig,jg,kg] = 2.*b[] + X - y;
  foreach_boundary (s, reduction(+:g))
    g += b[ig,jg,kg]*(1. + y + z);
  printf ("write %d %d 0 0 0 0%s %.17g %.17g\n", mesh, s, END, h/t, g/t);
}

static void sides (int mesh)
{
  foreach()
    a[] = sin (3.*x) + 2.*cos (5.*y) + x*z + level;
  boundary ({a});               /* foreach_boundary() does not do it */
  for (int s = 0; s < 2*dimension; s++)
#if PERIODIC_X
    if (s != left && s != right)
#endif
    side (mesh, s);
  /* a constant, and only one variable */
  double sum = 0.;
  foreach_boundary (top, reduction(+:sum))
    sum += a[]*Delta;
  printf ("top %d 0 0 0 0 0%s %.17g\n", mesh, END, sum);
}

int main()
{
#if PERIODIC_X
  periodic (right);
#endif
  size (1.7);
  origin (-0.5, -0.6, -0.7);
  init_grid (1);
  sides (0);
  init_grid (8);
  sides (1);
  refine (level < MAXLEVEL && sq(x + 0.4) + sq(y + 0.2) + sq(z) <
	  sq(0.9 - 0.12*level));
  sides (2);
}
