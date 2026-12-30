/**
# Checks the links, the copies of fields and, with -DTEST_GPU, the Laplacian

See test.sh. usage: test-tree-links LEVEL PERIODIC (0: no, 1: x, 3: all) */

#include <float.h>
#include "utils.h"
#include "tree-fields.h"

static long checks = 0, failures = 0;
#define CHECK(cond) do { checks++; if (!(cond) && failures++ < 5)	\
      printf ("line %d: failed: %s\n", __LINE__, #cond); } while (0)

/* does this id stand for the cell at this address? */
static bool same (const TreeIds * t, int id, const char * data)
{
  return data ? id >= 0 && id < t->n &&
    tree_cell_data (t->index[id].level, t->index[id].x) == data :
    id == -1 || !tree_id_is_used (t, id);
}

static void check_links (const TreeIds * t, const TreeLinks * h)
{
  for (int id = 0; id < h->n; id++) {
    int l = t->index[id].level, x[dimension], first[dimension], up[dimension];
    CHECK (tree_id_is_used (t, id) == (h->flags[id] != 0));
    if (!h->flags[id])
      continue;
    for (int d = 0; d < dimension; d++) {
      x[d] = t->index[id].x[d];
      first[d] = 2*x[d] - GHOSTS, up[d] = (x[d] + GHOSTS)/2;
      if (tree_id_is_copy (t, id) && tree_axis_is_periodic (d))
	first[d] = GHOSTS; // the children of the root
    }
    CHECK (tree_level (h, id) == l);
    for (int d = 0; d < dimension; d++) {
      CHECK (tree_x (h, id, d) == x[d]);
      CHECK (tree_half (id, d) == x[d] % 2);
    }
    CHECK (same (t, tree_parent (h, id), tree_cell_data (l - 1, up)));
    CHECK (same (t, h->child[id], tree_cell_data (l + 1, first)));
    for (int d = 0; d < dimension; d++)
      for (int side = 0; side <= 1; side++) {
	int n = tree_beside (h, id, d, side);
	x[d] += 2*side - 1;
	CHECK (same (t, n, tree_cell_data (l, x)));
	x[d] -= 2*side - 1;
	if (n >= 0) // and back
	  CHECK (tree_beside (h, n, d, !side) == id);
	else
	  CHECK (!(h->flags[id] & TREE_NODE_LEAF));
      }
    if (h->child[id] >= 0 && !tree_id_is_copy (t, id))
      for (int c = 0; c < (1 << dimension); c++)
	CHECK (tree_parent (h, h->child[id] + c) == id);
  }
  CHECK (h->nleaves == grid->n);

  /* the halo list: every halo cell once, and each level in its own range */
  int nhalo = 0;
  for (int id = 0; id < h->n; id++)
    nhalo += (h->flags[id] & TREE_NODE_IS_HALO) != 0;
  CHECK (h->nhalo == nhalo);
  CHECK (h->halostart[0] == 0 && h->halostart[TREE_MAX_DEPTH + 1] == nhalo);
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    for (int e = h->halostart[l]; e < h->halostart[l + 1]; e++) {
      CHECK (h->flags[h->halo[e]] & TREE_NODE_IS_HALO);
      CHECK (tree_level (h, h->halo[e]) == l);
      CHECK (e == 0 || h->halo[e] > h->halo[e - 1]);
      // its parent is interpolated from cells which must all exist
      int p = tree_parent (h, h->halo[e]);
      CHECK (p >= 0 && (h->flags[p] & TREE_NODE_LEAF));
      for (int d = 0; d < dimension; d++)
	CHECK (tree_beside (h, p, d, 0) >= 0 && tree_beside (h, p, d, 1) >= 0);
    }
}

/* tree_neighbor() for all the cells and offsets, against Basilisk's tree */
static void check_neighbors (const TreeIds * t, const TreeLinks * h)
{
  int noffset = 1;
  for (int d = 0; d < dimension; d++)
    noffset *= 5;
  for (int id = 0; id < h->n; id++)
    for (int p = 0; p < noffset && h->flags[id]; p++) {
      int o[dimension], x[dimension];
      for (int d = dimension - 1, q = p; d >= 0; d--, q /= 5) {
	o[d] = q % 5 - 2;
	x[d] = t->index[id].x[d] + o[d];
      }
      int n = tree_neighbor (h, id, TREE_X (o));
      CHECK (same (t, n, tree_cell_data (t->index[id].level, x)));
      // and one axis after the other: a cell on the way may not exist
      int m = id;
      for (int d = 0; d < dimension; d++)
	for (int s = o[d]; s != 0 && m >= 0; s += s > 0 ? -1 : 1)
	  m = tree_beside (h, m, d, s > 0);
      CHECK (m < 0 || m == n);
    }
}

/* Fills all the cells from the leaves with the lists of cells to write, on the
   CPU: the same as gpu_boundary() */
static void apply_targets (const TreeLinks * h, Real * f, const TreeBC * bc)
{
  for (int l = TREE_MAX_DEPTH; l >= 0; l--)
    for (int i = h->refinedstart[l]; i < h->refinedstart[l + 1]; i++) {
      double sum = 0.;
      for (int c = 0; c < TREE_NCHILDREN; c++)
	sum += f[h->child[h->refined[i]] + c];
      f[h->refined[i]] = sum/TREE_NCHILDREN;
    }
  for (int l = 0; l <= TREE_MAX_DEPTH; l++) {
    for (int i = h->halostart[l]; i < h->halostart[l + 1]; i++) {
      int id = h->halo[i], o[dimension];
      for (int d = 0; d < dimension; d++)
	o[d] = tree_half (id, d) ? 1 : -1; // which half of the parent
      double sum = 0.;
      for (int w = 0; w < TREE_NCHILDREN; w++) {
	double weight = 1.;
	for (int d = 0; d < dimension; d++)
	  weight *= w & (1 << d) ? 0.25 : 0.75;
	int source = tree_offset (h, tree_parent (h, id), o, w);
	CHECK (source >= 0 && source < h->n && h->flags[source]);
	sum += weight*f[source];
      }
      f[id] = sum;
    }
    for (int i = h->ghoststart[l]; i < h->ghoststart[l + 1]; i++) {
      double s = f[h->ghost_source[i]], sum = s;
      for (int side = 0; side < 2*dimension; side++)
	if (h->ghost_side[i] & (1 << side))
	  sum += bc[side].a*s + bc[side].b + bc[side].c*L0/(1 << l) - s;
      f[h->ghost_target[i]] = sum;
    }
  }
}

/* A list must have cells of the right level. written: how many times each cell is
   written by all the lists */
static void check_written (const TreeLinks * h, const int * list,
			   const int * start, int n, int * written)
{
  CHECK (start[0] == 0 && start[TREE_MAX_DEPTH + 1] == n);
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    for (int i = start[l]; i < start[l + 1]; i++) {
      CHECK (tree_level (h, list[i]) == l);
      written[list[i]]++;
    }
}

/* boundary(), then any value where Basilisk leaves `undefined`: reading it stops the
   program. These cells are not compared, see mark */
static void boundary_and_corners (scalar p)
{
  boundary ({p});
  foreach_boundary_level (0)
    if (!tree_basilisk_fills (point))
      p[] = 0.;
}

/* what the lists give must be what Basilisk's boundary() gives */
static void check_targets (TreeIds * t, const TreeLinks * h, scalar p,
			 scalar mark, const TreeBC * bc)
{
  // marks the ghost cells which Basilisk fills
  reset ({mark}, 0.);
  for (int l = 0; l <= depth(); l++)
    foreach_boundary_level (l)
      mark[] = tree_basilisk_fills (point);
  const Real * m = tree_field_get (t, mark);

  boundary_and_corners (p);
  const Real * f = tree_field_get (t, p);
  Real * g = (Real *) malloc (h->n*sizeof (Real));
  int * written = (int *) calloc (h->n, sizeof (int));
  for (int id = 0; id < h->n; id++) // nothing but the leaves is known
    g[id] = h->flags[id] & TREE_NODE_LEAF ? f[id] : 1e30;
  apply_targets (h, g, bc);

  check_written (h, h->refined, h->refinedstart, h->nrefined, written);
  check_written (h, h->halo, h->halostart, h->nhalo, written);
  check_written (h, h->ghost_target, h->ghoststart, h->nghost, written);
  double eps = sizeof (Real) == 4 ? 1e-5 : 1e-13;
  long nghost = 0;
  for (int id = 0; id < h->n; id++) {
    if (!h->flags[id]) {
      CHECK (!written[id]);
      continue;
    }
    bool ghost = h->flags[id] & TREE_NODE_IS_BOUNDARY;
    bool leaf = h->flags[id] & TREE_NODE_LEAF;
    // each cell is written once, except leaves and ghost cells which are too far.
    // Basilisk has no copies of the root: it is the root
    CHECK (ghost ? written[id] <= 1 : written[id] == !leaf);
    if (!ghost || m[id] == 1. || tree_id_is_root_copy (t, id)) {
      CHECK (written[id] == !leaf);
      CHECK (fabs (g[id] - f[id]) <= eps*(1. + fabs (f[id])));
      nghost += ghost;
    }
  }
  free (g);
  free (written);
  printf ("  cells to write: %d refined, %d halo, %d ghost "
	  "(%ld used by Basilisk)\n", h->nrefined, h->nhalo, h->nghost, nghost);
}

/* the indices, through the coordinates given by Basilisk */
static void check_coordinates (TreeIds * t, const TreeLinks * h, scalar s)
{
  double origin[] = {X0, Y0, Z0};
  for (int d = 0; d < dimension; d++) {
    foreach (serial) {
      double o[] = {x, y, z};
      s[] = o[d];
    }
    const Real * f = tree_field_get (t, s);
    for (int e = 0; e < h->nleaves; e++) {
      int id = h->leaves[e];
      double Delta = L0/(1 << tree_level (h, id));
      CHECK (f[id] == (Real) ((tree_x (h, id, d) - GHOSTS + 0.5)*Delta + origin[d]));
    }
    for (int id = 0; id < h->n; id++)
      CHECK (tree_x (h, id, d) == t->index[id].x[d]);
  }
}

/* the flags against Basilisk's own lists: marks each list in a field */
static void check_flags (TreeIds * t, const TreeLinks * h, scalar mark)
{
  reset ({mark}, 0.);
  foreach (serial)
    mark[] = 1.;
  for (int l = 0; l < depth(); l++)
    foreach_halo (prolongation, l)
      foreach_child()
        if (!is_boundary (cell))
	  mark[] = 2.;
  const Real * f = tree_field_get (t, mark);
  for (int id = 0; id < h->n; id++) {
    CHECK (((h->flags[id] & TREE_NODE_LEAF) != 0) == (f[id] == 1.));
    CHECK (((h->flags[id] & TREE_NODE_IS_HALO) != 0) == (f[id] == 2.));
  }
}

/* the lists by level, against foreach_level_or_leaf() */
static void check_levels (TreeIds * t, const TreeLinks * h, scalar mark)
{
  for (int l = 0; l <= depth(); l++) {
    reset ({mark}, 0.);
    foreach_level_or_leaf (l)
      mark[] = 1.;
    const Real * f = tree_field_get (t, mark);
    int n = 0, m = 0;
    for (int id = 0; id < h->n; id++)
      n += f[id] == 1. && !tree_id_is_copy (t, id);
    for (int i = h->activestart[l]; i < h->activestart[l + 1]; i++, m++)
      CHECK (f[h->active[i]] == 1. && tree_level (h, h->active[i]) == l);
    for (int i = 0; i < h->leafstart[l]; i++, m++)
      CHECK (f[h->leaves[i]] == 1. && tree_level (h, h->leaves[i]) < l);
    CHECK (n == m && n > 0);
  }
}

/* Reads the cells directly: a foreach() would first refill the halo and
   ghost cells of `copy`, and hide what tree_field_set() wrote there. */
static void check_copy (TreeIds * t, scalar p, scalar copy)
{
  const Real * f = tree_field_get (t, p);
  Real * g = nvdb_new_scalar (&t->lookup, copy.i);
  memcpy (g, f, t->n*sizeof (Real));
  reset ({copy}, -1.);
  tree_field_set (t, copy);
  long nonzero = 0;
  for (int id = 0; id < t->n; id++) {
    if (!tree_id_is_used (t, id))
      continue;
    char * c = tree_cell_data (t->index[id].level, t->index[id].x);
    real * data = (real *) (c + sizeof (Cell));
    CHECK (data[copy.i] == (Real) data[p.i]);
    nonzero += f[id] != 0.;
  }
  CHECK (nonzero > t->n/10);
}

#if TEST_GPU
/* test-neighbor.cu */
int gpu_neighbor_errors (const TreeLinks * d, const TreeLinks * h);
int gpu_neighbor_bench (const TreeLinks * d, const Real * p, const Real * lap,
			double L0);

static void check_laplacian (TreeIds * t, const TreeLinks * h, TreeLinks * d,
			     scalar p, scalar lap)
{
  timer tm = timer_start();
  gpu_links_upload (d, h);
  gpu_wait();
  double upload = timer_elapsed (tm);
  CHECK (gpu_links_differ (d, h) == 0);
  CHECK (gpu_neighbor_errors (d, h) == 0);

  Real * dp = gpu_field_new (d->max), * dlap = gpu_field_new (d->max);
  gpu_field_upload (dp, tree_field_get (t, p), t->n);
  const int repeat = 200;
  gpu_laplacian (d, dp, dlap, L0);
  gpu_wait();
  tm = timer_start();
  for (int i = 0; i < repeat; i++)
    gpu_laplacian (d, dp, dlap, L0);
  gpu_wait();
  double gpu = timer_elapsed (tm)/repeat;

  Real * f = nvdb_new_scalar (&t->lookup, lap.i);
  gpu_field_download (f, dlap, t->n);
  for (int id = 0; id < t->n; id++) // only leaves must be written
    CHECK ((h->flags[id] & TREE_NODE_LEAF) || f[id] == 0.);
  tree_field_set (t, lap);

  scalar ref[];
  tm = timer_start();
  foreach (serial) {
    double sum = 0.;
    foreach_dimension()
      sum += p[1] + p[-1];
    ref[] = (sum - 2.*dimension*p[])/sq(Delta);
  }
  double cpu = timer_elapsed (tm);

  double eps = sizeof (Real) == 4 ? FLT_EPSILON : DBL_EPSILON, emax = 0., big = 0.;
  foreach (serial) {
    // rounding: a few eps times the largest term
    double scale = 4.*dimension*1.5/sq(Delta), e = fabs (lap[] - ref[])/scale;
    CHECK (e <= 4.*eps);
    emax = max(emax, e), big = max(big, fabs (ref[]));
  }
  CHECK (big > 1.);
  printf ("  %d leaves, %d halo, %d cells: laplacian GPU %.3f ms, CPU (1 core) %.2f ms, "
	  "upload of links %.1f ms, error/eps %.2f\n",
	  h->nleaves, h->nhalo, h->n, 1e3*gpu, 1e3*cpu, 1e3*upload, emax/eps);
  CHECK (gpu_neighbor_bench (d, dp, dlap, L0) == 0);
  gpu_field_free (dp);
  gpu_field_free (dlap);
}
#endif

/* The value of component s (its index) of a face field, in Basilisk */
static real * at_face (const TreeIds * t, int s, int id)
{
  static real unset = 1e30;
  if (!tree_id_is_used (t, id))
    return &unset;
  char * c = tree_cell_data (t->index[id].level, t->index[id].x);
  return &((real *) (c + sizeof (Cell)))[s];
}

/* The list of faces against foreach_face(), and the matching of the coarse
   faces against halo_face(). `d` is NULL, or the links on the card */
static void check_faces (const TreeIds * t, const TreeLinks * h,
			 const TreeLinks * d)
{
  face vector F[];
#if dimension == 1
  int s[] = {F.x.i};
#elif dimension == 2
  int s[] = {F.x.i, F.y.i};
#else
  int s[] = {F.x.i, F.y.i, F.z.i};
#endif
  const double unset = 1e30;
  reset ({F}, unset);
  foreach_face (serial)
    F.x[] = sin (3.*x) + cos (2.*y)*(z + 1.);

  Real * f[dimension];
  int * count = (int *) malloc (h->n*sizeof (int));
  for (int a = 0; a < dimension; a++) {
    f[a] = (Real *) malloc (h->n*sizeof (Real));
    for (int id = 0; id < h->n; id++)
      f[a][id] = *at_face (t, s[a], id), count[id] = 0;
    for (int i = 0; i < h->nfaces[a]; i++)
      count[h->faces[a][i]]++;
    for (int id = 0; id < h->n; id++)
      CHECK (count[id] == (f[a][id] != (Real) unset));
  }
  free (count);

  vectorl list = {NULL};
  foreach_dimension()
    list.x = list_append (list.x, F.x);
  boundary_face (list);
  foreach_dimension()
    free (list.x);

#if TEST_GPU
  FaceField g = {{NULL}};
  if (d) {
    g = gpu_face_new (d->max);
    for (int a = 0; a < dimension; a++)
      gpu_field_upload (g.x[a], f[a], h->n);
    gpu_flux_matching (d, g);
  }
#endif

  int nflux = 0;
  double eps = sizeof (Real) == 4 ? 1e-6 : 1e-15;
  for (int a = 0; a < dimension; a++) {
    for (int i = 0; i < h->ncoarse[a]; i++) {
      int id = h->coarse[a][i];
      double sum = 0.;
      for (int c = 0; c < TREE_NCHILDREN; c++)
	if (!tree_half (c, a)) { // the fine faces
	  Real fine = f[a][h->child[id] + c];
	  CHECK (fine != (Real) unset); // it is in the list
	  sum += fine;
	}
      CHECK (f[a][id] == (Real) unset); // and this one is not
      f[a][id] = sum/(TREE_NCHILDREN/2);
    }
    nflux += h->ncoarse[a];
    // all the faces, also those which must not change
    for (int id = 0; id < h->n; id++)
      CHECK (fabs (f[a][id] - (Real) *at_face (t, s[a], id)) <=
	     10.*eps*(f[a][id] == (Real) unset ? 0. : 1.));
    // every face of a leaf must be known by now
    for (int i = 0; i < h->nleaves; i++) {
      int id = h->leaves[i];
      CHECK (f[a][id] != (Real) unset);
      CHECK (f[a][tree_beside (h, id, a, 1)] != (Real) unset);
    }
#if TEST_GPU
    if (d) {
      Real * r = (Real *) malloc (h->n*sizeof (Real));
      gpu_field_download (r, g.x[a], h->n);
      for (int id = 0; id < h->n; id++)
	CHECK (fabs (r[id] - f[a][id]) <=
	       10.*eps*(f[a][id] == (Real) unset ? 0. : 1.));
      free (r);
    }
#endif
  }
#if TEST_GPU
  if (d)
    gpu_face_free (&g);
#endif
  printf ("  faces: %d along x, %d coarse faces in all directions\n",
	  h->nfaces[0], nflux);
  for (int a = 0; a < dimension; a++)
    free (f[a]);
}

#if TEST_GPU
/* The card gets only the leaves, and must find all the other cells. */
static void check_gpu_boundary (TreeIds * t, const TreeLinks * h,
				const TreeLinks * d, scalar p, scalar mark,
				const TreeBC * bc)
{
  reset ({mark}, 0.);
  for (int l = 0; l <= depth(); l++)
    foreach_boundary_level (l)
      mark[] = tree_basilisk_fills (point);
  const Real * m = tree_field_get (t, mark);
  boundary_and_corners (p);
  const Real * f = tree_field_get (t, p);
  Real * g = (Real *) malloc (h->n*sizeof (Real));
  for (int id = 0; id < h->n; id++)
    g[id] = h->flags[id] & TREE_NODE_LEAF ? f[id] : 1e30;

  Real * dp = gpu_field_new (d->max);
  gpu_field_upload (dp, g, h->n);
  gpu_boundary (d, dp, bc, L0);
  gpu_field_download (g, dp, h->n);

  double eps = sizeof (Real) == 4 ? 1e-5 : 1e-13, emax = 0.;
  long far = 0;
  for (int id = 0; id < h->n; id++) {
    if (h->flags[id] & TREE_NODE_LEAF)
      CHECK (g[id] == f[id]); // untouched
    else if (h->flags[id] && (!(h->flags[id] & TREE_NODE_IS_BOUNDARY) ||
			      m[id] == 1. ||
			      tree_id_is_root_copy (t, id))) {
      double e = fabs (g[id] - f[id])/(1. + fabs (f[id]));
      CHECK (e <= eps);
      emax = max(emax, e);
    }
    else if (h->flags[id] && tree_level (h, id) == 0)
      CHECK (g[id] != (Real) 1e30); // corners which only we fill
    else { // ghost cells which are too far: not written
      far++;
      CHECK (g[id] == (Real) 1e30);
    }
  }

  /* again, from its own result: nothing must change */
  Real * g2 = (Real *) malloc (h->n*sizeof (Real));
  gpu_boundary (d, dp, bc, L0);
  gpu_field_download (g2, dp, h->n);
  CHECK (!memcmp (g, g2, h->n*sizeof (Real)));

  const int repeat = 100;
  gpu_wait();
  timer tm = timer_start();
  for (int i = 0; i < repeat; i++)
    gpu_boundary (d, dp, bc, L0);
  gpu_wait();
  double gpu = timer_elapsed (tm)/repeat;
  tm = timer_start();
  for (int i = 0; i < 5; i++)
    boundary_level ({p}, -1);
  double cpu = timer_elapsed (tm)/5;
  printf ("  boundary: GPU %.3f ms, CPU (1 core) %.2f ms, error %.1e, "
	  "%ld ghost cells too far\n", 1e3*gpu, 1e3*cpu, emax, far);
  gpu_field_free (dp);
  free (g);
  free (g2);
}
#endif

static double ring (double x, double y, double z)
{
  double r = sqrt (x*x + y*y) - 1.;
  return exp (-(r*r + z*z)/sq(0.3));
}

int main (int argc, char * argv[])
{
  int maxlevel = argc > 1 ? atoi (argv[1]) : 5;
  int periodic = argc > 2 ? atoi (argv[2]) : 0;
  double tolerance = argc > 3 ? atof (argv[3]) : 1e-2;
  L0 = 8.;
  origin (-L0/2., -L0/2., -L0/2.);
  if (periodic)
    periodic (right);
#if dimension > 1
  if (periodic > 1)
    periodic (top);
#endif
#if dimension > 2
  if (periodic > 1)
    periodic (front);
#endif
  TreeIds t = {0};
  TreeLinks h = {0};
#if TEST_GPU
  TreeLinks d = {0};
#endif

  init_grid (1);
  tree_ids_update (&t);
  tree_links_update (&h, &t);
  check_links (&t, &h);
  check_neighbors (&t, &h);

  init_grid (16);
  scalar p[], tmp[];
  TreeBC bc[6];
  for (int b = 0; b < 6; b++)
    bc[b] = tree_neumann (0.); // symmetry
  if (!periodic) { // different on all the sides, to tell them apart
    p[right] = dirichlet (3.);    bc[0] = tree_dirichlet (3.);
    p[left] = neumann (5.);       bc[1] = tree_neumann (5.);
#if dimension > 1
    p[top] = dirichlet (-7.);     bc[2] = tree_dirichlet (-7.);
    p[bottom] = neumann (11.);    bc[3] = tree_neumann (11.);
#endif
#if dimension > 2
    p[front] = dirichlet (13.);   bc[4] = tree_dirichlet (13.);
    p[back] = neumann (-17.);     bc[5] = tree_neumann (-17.);
#endif
  }
  for (int n = 0; n < 3; n++) { // the ring moves across the box side
    double shift = 1.9*n;
    for (int l = 0; l < maxlevel; l++) {
      foreach()
	p[] = ring (x - shift, y, z);
      adapt_wavelet ({p}, (double[]){tolerance}, maxlevel, 2);
    }
    boundary_and_corners (p);
    tree_ids_update (&t);
    timer tm = timer_start();
    tree_links_update (&h, &t);
    printf ("  links of %d cells: %.1f ms\n", h.n, 1e3*timer_elapsed (tm));
    check_links (&t, &h);
    check_neighbors (&t, &h);
    check_targets (&t, &h, p, tmp, bc);
    check_flags (&t, &h, tmp);
    check_levels (&t, &h, tmp);
    check_coordinates (&t, &h, tmp);
    check_copy (&t, p, tmp);
    check_faces (&t, &h, NULL);
#if TEST_GPU
    check_laplacian (&t, &h, &d, p, tmp);
    check_gpu_boundary (&t, &h, &d, p, tmp, bc);
    check_faces (&t, &h, &d);
#endif
  }
#if TEST_GPU
  gpu_links_free (&d);
#endif
  tree_links_free (&h);
  tree_ids_free (&t);
  printf ("%ld checks, %ld failures\n", checks, failures);
  return failures > 0;
}
