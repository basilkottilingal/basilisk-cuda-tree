/**
# Curvature on the graphics card

The same results as curvature() and position() of curvature.h, written so that they can
be kernels. To use it, include it before tension.h, reduced.h or contact.h:

    #include "two-phase.h"
    #include "curvature-card.h"
    #include "tension.h"

It works on all the grids of Basilisk. curvature.h itself is not changed: the two
functions are replaced by macros, at the end of this file.

What is different from curvature.h:

* The curvature of an axis is found from its number, not from a pointer to a function,
  which does not exist in a kernel.
* The parabola uses plain arrays: the type ParabolaFit is not known in a kernel, and
  neither are the matrices of variable size of smatrix_inverse().
* The work is split, from the most common case to the rarest. The kernels for the
  difficult cells are only started if there are such cells:

    1. height functions, for all the interface cells
    2. parabola through the heights               if 1 failed somewhere
    3. average of the neighbours                  (in the loop which writes the result)
    4. parabola through the centroids             if there are no neighbours */

#include "curvature.h"

#if dimension > 1

/**
## 1. Height functions

As height_curvature(). */

static double curvature_axis (Point point, vector h, int axis)
{
#if dimension == 3
  if (axis == 2)
    return kappa_z (point, h);
#endif
  if (axis == 1)
    return kappa_y (point, h);
  return kappa_x (point, h);
}

static double curvature_from_heights (Point point, scalar c, vector h)
{
  /* the axes, from the largest component of the normal to the smallest */
  typedef struct { double n; int axis; } NormAxis;
  struct { NormAxis x, y, z; } n;
  foreach_dimension()
    n.x.n = c[1] - c[-1];
  n.x.axis = 0, n.y.axis = 1;
#if dimension == 3
  n.z.axis = 2;
#endif
  if (fabs(n.x.n) < fabs(n.y.n))
    swap (NormAxis, n.x, n.y);
#if dimension == 3
  if (fabs(n.x.n) < fabs(n.z.n))
    swap (NormAxis, n.x, n.z);
  if (fabs(n.y.n) < fabs(n.z.n))
    swap (NormAxis, n.y, n.z);
#endif

  double kappa = nodata;
  int axis = 0; NOT_UNUSED (axis);
  foreach_dimension()
    if (kappa == nodata) {
      kappa = curvature_axis (point, h, n.x.axis);
      if (kappa != nodata) {
	axis = n.x.axis;
	if (n.x.n < 0.)
	  kappa = - kappa;
      }
    }

  if (kappa != nodata) {
    if (fabs(kappa) > 1./Delta)
      kappa = sign(kappa)/Delta;
#if AXI
    double nr, r = y, hx;
    if (axis == 0) {
      hx = (height(h.x[0,1]) - height(h.x[0,-1]))/2.;
      nr = hx*(orientation(h.x[]) ? 1 : -1);
    }
    else {
      r += height(h.y[])*Delta;
      hx = (height(h.y[1,0]) - height(h.y[-1,0]))/2.;
      nr = orientation(h.y[]) ? -1 : 1;
    }
    /* limit the minimum radius to half the grid size */
    kappa += nr/max (sqrt(1. + sq(hx))*r, Delta/2.);
#endif
  }
  return kappa;
}

/**
## Parabola

As in parabola.h: a least squares fit of z = a0 x^2 + a1 y^2 + a2 x y + a3 x + a4 y + a5
in 3D, and y = a0 x^2 + a1 x + a2 in 2D, in the axes nx, ny, nz of the interface. */

#if dimension == 2
# define FIT_SIZE 3
#else
# define FIT_SIZE 6
#endif

static void fit_init (coord m, coord * nx, coord * ny, coord * nz,
		      double M[FIT_SIZE][FIT_SIZE], double rhs[FIT_SIZE])
{
  foreach_dimension()
    nz->x = m.x;
  normalize (nz);
#if dimension == 3
  /* a vector orthogonal to nz */
  coord a = {0., 0., 0.}, b = *nz;
  int d = 0;
  double largest = sq(b.x);
  if (sq(b.y) > largest) { largest = sq(b.y); d = 1; }
  if (sq(b.z) > largest) d = 2;
  if (d == 0)
    a.x = - b.z/b.x, a.z = 1.;
  else if (d == 1)
    a.y = - b.z/b.y, a.z = 1.;
  else
    a.z = - b.x/b.z, a.x = 1.;
  normalize (&a);
  /* and one orthogonal to both */
  foreach_dimension() {
    nx->x = a.x;
    ny->x = b.y*a.z - b.z*a.y;
  }
#endif
  for (int i = 0; i < FIT_SIZE; i++) {
    for (int j = 0; j < FIT_SIZE; j++)
      M[i][j] = 0.;
    rhs[i] = 0.;
  }
}

/* o: the origin, m: the point to add, w: its weight */
static void fit_add (coord o, coord nx, coord ny, coord nz, coord m, double w,
		     double M[FIT_SIZE][FIT_SIZE], double rhs[FIT_SIZE])
{
#if dimension == 2
  double x1 = m.x - o.x, y1 = m.y - o.y;
  double xp = nz.y*x1 - nz.x*y1;
  double yp = nz.x*x1 + nz.y*y1;
  double x2 = w*xp*xp, x3 = x2*xp, x4 = x3*xp;
  M[0][0] += x4;
  M[1][0] += x3; M[1][1] += x2;
  M[2][1] += w*xp; M[2][2] += w;
  rhs[0] += x2*yp; rhs[1] += w*xp*yp; rhs[2] += w*yp;
#else
  double x1 = m.x - o.x, y1 = m.y - o.y, z1 = m.z - o.z;
  double xp = nx.x*x1 + nx.y*y1 + nx.z*z1;
  double yp = ny.x*x1 + ny.y*y1 + ny.z*z1;
  double zp = nz.x*x1 + nz.y*y1 + nz.z*z1;
  double x2 = xp*xp, x3 = x2*xp, x4 = x3*xp;
  double y2 = yp*yp, y3 = y2*yp, y4 = y3*yp;
  M[0][0] += w*x4; M[1][1] += w*y4; M[2][2] += w*x2*y2;
  M[3][3] += w*x2; M[4][4] += w*y2; M[5][5] += w;
  M[0][2] += w*x3*yp; M[0][3] += w*x3; M[0][4] += w*x2*yp;
  M[1][2] += w*xp*y3; M[1][3] += w*xp*y2; M[1][4] += w*y3;
  M[2][5] += w*xp*yp;
  M[3][5] += w*xp;
  M[4][5] += w*yp;
  rhs[0] += w*x2*zp; rhs[1] += w*y2*zp; rhs[2] += w*xp*yp*zp;
  rhs[3] += w*xp*zp; rhs[4] += w*yp*zp; rhs[5] += w*zp;
#endif
}

/* As smatrix_inverse() of common.h, for this size only. False: no inverse */
static bool fit_inverse (double M[FIT_SIZE][FIT_SIZE])
{
  int column[FIT_SIZE], row[FIT_SIZE], done[FIT_SIZE];
  double smallest = 1e30;
  for (int j = 0; j < FIT_SIZE; j++)
    done[j] = -1;
  for (int i = 0; i < FIT_SIZE; i++) {
    double largest = 0.;
    int r = 0, c = 0;
    for (int j = 0; j < FIT_SIZE; j++)
      if (done[j] != 0)
	for (int k = 0; k < FIT_SIZE; k++)
	  if (done[k] == -1 && fabs (M[j][k]) >= largest)
	    largest = fabs (M[j][k]), r = j, c = k;
    done[c]++;
    if (r != c)
      for (int l = 0; l < FIT_SIZE; l++) {
	double a = M[r][l];
	M[r][l] = M[c][l], M[c][l] = a;
      }
    row[i] = r, column[i] = c;
    if (fabs (M[c][c]) < smallest)
      smallest = fabs (M[c][c]);
    if (smallest < 1e-10)
      return false;
    double inverse = 1./M[c][c];
    M[c][c] = 1.;
    for (int l = 0; l < FIT_SIZE; l++)
      M[c][l] *= inverse;
    for (int j = 0; j < FIT_SIZE; j++)
      if (j != c) {
	double a = M[j][c];
	M[j][c] = 0.;
	for (int l = 0; l < FIT_SIZE; l++)
	  M[j][l] -= M[c][l]*a;
      }
  }
  for (int l = FIT_SIZE - 1; l >= 0; l--)
    if (row[l] != column[l])
      for (int k = 0; k < FIT_SIZE; k++) {
	double a = M[k][row[l]];
	M[k][row[l]] = M[k][column[l]], M[k][column[l]] = a;
      }
  return true;
}

/* The curvature at the origin, for cells of size 1. slope: a[1], for AXI */
static double fit_curvature (double M[FIT_SIZE][FIT_SIZE], double rhs[FIT_SIZE],
			     double * slope)
{
  double a[FIT_SIZE], kappa;
#if dimension == 2
  M[0][1] = M[1][0];
  M[0][2] = M[2][0] = M[1][1];
  M[1][2] = M[2][1];
#else
  M[0][1] = M[2][2]; M[0][5] = M[3][3];
  M[1][5] = M[4][4];
  M[2][3] = M[0][4]; M[2][4] = M[1][3];
  M[3][4] = M[2][5];
  for (int i = 1; i < FIT_SIZE; i++)
    for (int j = 0; j < i; j++)
      M[i][j] = M[j][i];
#endif
  bool found = fit_inverse (M);      /* false for an isolated piece of interface */
  for (int i = 0; i < FIT_SIZE; i++) {
    a[i] = 0.;
    if (found)
      for (int j = 0; j < FIT_SIZE; j++)
	a[i] += M[i][j]*rhs[j];
  }
#if dimension == 2
  double dnm = 1.[0] + sq(a[1]);
  kappa = - 2.*a[0]/pow(dnm, 3/2.);
#else
  double hxx = 2.*a[0], hyy = 2.*a[1], hxy = a[2], hx = a[3], hy = a[4];
  double dnm = 1. + sq(hx) + sq(hy);
  kappa = - (hxx*(1. + sq(hy)) + hyy*(1. + sq(hx)) - 2.*hxy*hx*hy)
    /sqrt (dnm*dnm*dnm);
#endif
  *slope = a[1];
  if (fabs (kappa) > 2.)
    return kappa > 0. ? 2. : - 2.;
  return kappa;
}

/* As parabola_fit_axi_curvature() */
static double fit_axi (coord nz, double slope, double r, double h)
{
  double nr = (nz.x*slope + nz.y)/sqrt (1. + sq(slope));
  return nr/max(r, h/2.);
}

/**
## Centroid of the interface in a cell

As plane_area_center() of geometry.h. In 3D it writes the 2D normal through the address
of a structure, which qcc does not translate correctly for a kernel. */

#if dimension == 3
static double edge_center (double nx, double ny, double alpha, double * a, double * b)
{
  coord n, q;
  n.x = nx, n.y = ny, n.z = 0.;
  double length = line_length_center (n, alpha, &q);
  *a = q.x, *b = q.y;
  return length;
}

static double interface_center (coord m, double alpha, coord * p)
{
  double length = -1., a = 0., b = 0.;
  foreach_dimension()
    if (length < 0. && fabs (m.x) < 1e-4) {
      length = edge_center (m.y, m.z, alpha, &a, &b);
      p->x = 0., p->y = a, p->z = b;
    }
  if (length >= 0.)
    return length;

  /* the same lines as in geometry.h */
  alpha += (m.x + m.y + m.z)/2.;
  coord n = m;
  foreach_dimension()
    if (n.x < 0.) {
      alpha -= n.x;
      n.x = - n.x;
    }

  double amax = n.x + n.y + n.z;
  if (alpha < 0. || alpha > amax) {
    p->x = p->y = p->z = 0.;
    return 0.;
  }

  double area = sq(alpha);
  p->x = p->y = p->z = area*alpha;

  foreach_dimension() {
    double b = alpha - n.x;
    if (b > 0.) {
      area -= b*b;
      p->x -= b*b*(2.*n.x + alpha);
      p->y -= b*b*b;
      p->z -= b*b*b;
    }
  }

  amax = alpha - amax;
  foreach_dimension() {
    double b = amax + n.x;
    if (b > 0.) {
      area += b*b;
      p->y += b*b*(2.*n.y + alpha - n.z);
      p->z += b*b*(2.*n.z + alpha - n.y);
      p->x += b*b*b;
    }
  }

  area *= 3.;
  foreach_dimension() {
    if (area) {
      p->x /= area*n.x;
      p->x = clamp (p->x, 0., 1.);
    }
    else
      p->x = 0.;
    if (m.x < 0.) p->x = 1. - p->x;
    p->x -= 0.5;
  }

  return area*sqrt (1./(sq(n.x)*sq(n.y)) +
		    1./(sq(n.x)*sq(n.z)) +
		    1./(sq(n.z)*sq(n.y)))/6.;
}
#else
# define interface_center(m,alpha,p) line_length_center (m, alpha, p)
#endif

/**
## 2. Parabola through the heights

As height_curvature_fit(). `nodata` if there are not enough heights. */

static double curvature_from_parabola (Point point, scalar c, vector h)
{
  coord ip[dimension == 2 ? 6 : 27];
  int n = 0;

  /* the heights of each direction, with the most common orientation */
  foreach_dimension() {
    int n1 = 0, n2 = 0;
#if dimension == 2
    for (int i = -1; i <= 1; i++)
      if (h.y[i] != nodata) {
	if (orientation(h.y[i])) n1++; else n2++;
      }
    int ori = (n1 > n2);
    for (int i = -1; i <= 1; i++)
      if (h.y[i] != nodata && orientation(h.y[i]) == ori)
	ip[n].x = i, ip[n++].y = height(h.y[i]);
#else
    for (int i = -1; i <= 1; i++)
      for (int j = -1; j <= 1; j++)
	if (h.z[i,j] != nodata) {
	  if (orientation(h.z[i,j])) n1++; else n2++;
	}
    int ori = (n1 > n2);
    for (int i = -1; i <= 1; i++)
      for (int j = -1; j <= 1; j++)
	if (h.z[i,j] != nodata && orientation(h.z[i,j]) == ori)
	  ip[n].x = i, ip[n].y = j, ip[n++].z = height(h.z[i,j]);
#endif
  }
  if (independents (ip, n) < (dimension == 2 ? 3 : 9))
    return nodata;

  coord m = mycs (point, c), fc, nx, ny, nz;
  double alpha = plane_alpha (c[], m);
  double area = interface_center (m, alpha, &fc);
  double M[FIT_SIZE][FIT_SIZE], rhs[FIT_SIZE], slope;
  fit_init (m, &nx, &ny, &nz, M, rhs);
#if dimension == 2
  NOT_UNUSED (area);
  fit_add (fc, nx, ny, nz, fc, PARABOLA_FIT_CENTER_WEIGHT, M, rhs);
#else
  fit_add (fc, nx, ny, nz, fc, area*100., M, rhs);
#endif
  for (int i = 0; i < n; i++)
    fit_add (fc, nx, ny, nz, ip[i], 1., M, rhs);
  double kappa = fit_curvature (M, rhs, &slope)/Delta;
#if AXI
  kappa += fit_axi (nz, slope, y + fc.y*Delta, Delta);
#endif
  return kappa;
}

/**
## 4. Parabola through the centroids

As centroids_curvature_fit(): always gives a value. */

static double curvature_from_centroids (Point point, scalar c)
{
  coord m = mycs (point, c), fc, nx, ny, nz;
  double alpha = plane_alpha (c[], m);
  interface_center (m, alpha, &fc);
  double M[FIT_SIZE][FIT_SIZE], rhs[FIT_SIZE], slope;
  fit_init (m, &nx, &ny, &nz, M, rhs);

  coord r = {x,y,z};
  foreach_neighbor(1)
    if (c[] > 0. && c[] < 1.) {
      coord m1 = mycs (point, c), p;
      double alpha1 = plane_alpha (c[], m1);
      double area = interface_center (m1, alpha1, &p);
      coord rn = {x,y,z};
      foreach_dimension()
	p.x += (rn.x - r.x)/Delta;
      fit_add (fc, nx, ny, nz, p, area, M, rhs);
    }
  double kappa = fit_curvature (M, rhs, &slope)/Delta;
#if AXI
  kappa += fit_axi (nz, slope, y + fc.y*Delta, Delta);
#endif
  return kappa;
}

/**
## The position from the heights

As height_position(). G and Z are given by value. */

foreach_dimension()
static double position_axis_x (Point point, vector h, coord G, coord Z)
{
  if (fabs(height(h.x[])) > 1.)
    return nodata;
  coord o = {x, y, z};
  o.x += height(h.x[])*Delta;
  double pos = 0.;
  foreach_dimension()
    pos += (o.x - Z.x)*G.x;
  return pos;
}

/* not inside foreach_dimension(), which would also rotate these names */
static double position_axis (Point point, vector h, coord G, coord Z, int axis)
{
#if dimension == 3
  if (axis == 2)
    return position_axis_z (point, h, G, Z);
#endif
  if (axis == 1)
    return position_axis_y (point, h, G, Z);
  return position_axis_x (point, h, G, Z);
}

static double position_from_heights (Point point, scalar c, vector h,
				     coord G, coord Z)
{
  typedef struct { double n; int axis; } NormAxis;
  struct { NormAxis x, y, z; } n;
  foreach_dimension()
    n.x.n = c[1] - c[-1];
  n.x.axis = 0, n.y.axis = 1;
#if dimension == 3
  n.z.axis = 2;
#endif
  if (fabs(n.x.n) < fabs(n.y.n))
    swap (NormAxis, n.x, n.y);
#if dimension == 3
  if (fabs(n.x.n) < fabs(n.z.n))
    swap (NormAxis, n.x, n.z);
  if (fabs(n.y.n) < fabs(n.z.n))
    swap (NormAxis, n.y, n.z);
#endif
  double pos = nodata;
  foreach_dimension()
    if (pos == nodata)
      pos = position_axis (point, h, G, Z, n.x.axis);
  return pos;
}

/**
## The two functions

The same arguments and results as in curvature.h. */

trace
cstats curvature_card (scalar c, scalar kappa,
		       double sigma = 1.[0], bool add = false)
{
  int sh = 0, sf = 0, sa = 0, sc = 0, missing = 0;

#if TREE
  kappa.refine = kappa.prolongation = curvature_prolongation;
  kappa.restriction = curvature_restriction;
#endif

  vector ch = c.height, h = automatic (ch);
  if (!ch.x.i)
    heights (c, h);

  scalar k[];
  scalar_clone (k, kappa);

  /* 1. the heights */
  foreach (reduction(+:sh) reduction(+:missing)) {
    k[] = nodata;
    if (interfacial (point, c)) {
      k[] = curvature_from_heights (point, c, h);
      if (k[] != nodata)
	sh++;
      else
	missing++;
    }
  }

  /* 2. the parabola through the heights */
  if (missing) {
    foreach (reduction(+:sf))
      if (k[] == nodata && interfacial (point, c)) {
	k[] = curvature_from_parabola (point, c, h);
	if (k[] != nodata)
	  sf++;
      }
    missing -= sf;
  }

  /* 3. the average of the neighbours: in another field, as k[] is read around */
  if (missing) {
    scalar a[];
    foreach (reduction(+:sa)) {
      a[] = k[];
      if (k[] == nodata && interfacial (point, c)) {
	double sum = 0., n = 0.;
	foreach_neighbor(1)
	  if (k[] < nodata)
	    sum += k[], n++;
	if (n > 0.)
	  a[] = sum/n, sa++;
      }
    }

    /* 4. the parabola through the centroids */
    sc = missing - sa;
    if (sc)
      foreach()
	if (a[] == nodata && interfacial (point, c))
	  a[] = curvature_from_centroids (point, c);
    foreach()
      k[] = a[];
  }

  foreach() {
    if (k[] == nodata)
      kappa[] = nodata;
    else if (add)
      kappa[] += sigma*k[];
    else
      kappa[] = sigma*k[];
  }

  return (cstats){sh, sf, sa, sc};
}

void position_card (scalar f, scalar pos,
		    coord G = {0}, coord Z = {0}, bool add = false)
{
#if TREE
  pos.refine = pos.prolongation = curvature_prolongation;
  pos.restriction = curvature_restriction;
#endif

  vector fh = f.height, h = automatic (fh);
  if (!fh.x.i)
    heights (f, h);
  foreach() {
    if (interfacial (point, f)) {
      double hp = position_from_heights (point, f, h, G, Z);
      if (hp == nodata) {
	coord n = mycs (point, f), o = {x,y,z}, c;
	double alpha = plane_alpha (f[], n);
	interface_center (n, alpha, &c);
	hp = 0.;
	foreach_dimension()
	  hp += (o.x + Delta*c.x - Z.x)*G.x;
      }
      if (add)
	pos[] += hp;
      else
	pos[] = hp;
    }
    else
      pos[] = nodata;
  }
}

/* From here, a call of curvature() or position() is a call of the functions above */
#define curvature(...) curvature_card (__VA_ARGS__)
#define position(...) position_card (__VA_ARGS__)

#endif // dimension > 1
