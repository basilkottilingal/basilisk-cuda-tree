/**
# Adaptation and boundary conditions on our tree

Included after [tree-grid.h](), and on the card after the loops of
tree-grid-loops.h, so that qcc can also make kernels from the loops below.

Refinement, coarsening and adapt_wavelet() are those of Basilisk. On the card
its adapt_wavelet() gets another name: ours is in tree-grid-adapt.h. */

#if _GPU
# define adapt_wavelet adapt_wavelet_cpu
#endif
#include "grid/tree-common.h"
#undef adapt_wavelet

/**
## Boundary conditions

The ghost cell gets its value from the cell inside, on the other side of the
wall. In a corner two or three walls are crossed: the value is the sum of the
conditions on each of them, minus the value inside for each one after the
first, as in Basilisk.

The components of a vector are given for each wall as normal, tangential and
other tangential: v.n, v.t and v.r are stored in the conditions of v.x, v.y and
v.z. */

attribute {
  double (* boundary_right)  (Point, Point, scalar, bool *);
  double (* boundary_left)   (Point, Point, scalar, bool *);
#if dimension > 1
  double (* boundary_top)    (Point, Point, scalar, bool *);
  double (* boundary_bottom) (Point, Point, scalar, bool *);
#endif
#if dimension > 2
  double (* boundary_front)  (Point, Point, scalar, bool *);
  double (* boundary_back)   (Point, Point, scalar, bool *);
#endif
}

/* The value of s in the ghost cell. b: the scalar which has the condition.
   side: as in Basilisk, right, left, top, ... */
static double box_value (Point point, Point ghost, scalar b, scalar s, int side)
{
  if (side == 0) { if (b.boundary_right) return b.boundary_right (point, ghost, s, NULL); }
  if (side == 1) { if (b.boundary_left) return b.boundary_left (point, ghost, s, NULL); }
#if dimension > 1
  if (side == 2) { if (b.boundary_top) return b.boundary_top (point, ghost, s, NULL); }
  if (side == 3) { if (b.boundary_bottom) return b.boundary_bottom (point, ghost, s, NULL); }
#endif
#if dimension > 2
  if (side == 4) { if (b.boundary_front) return b.boundary_front (point, ghost, s, NULL); }
  if (side == 5) { if (b.boundary_back) return b.boundary_back (point, ghost, s, NULL); }
#endif
  return 0.;
}

/* Has b a condition on this side? */
static bool box_has_condition (scalar b, int side)
{
  if (side == 0) { if (b.boundary_right) return true; }
  if (side == 1) { if (b.boundary_left) return true; }
#if dimension > 1
  if (side == 2) { if (b.boundary_top) return true; }
  if (side == 3) { if (b.boundary_bottom) return true; }
#endif
#if dimension > 2
  if (side == 4) { if (b.boundary_front) return true; }
  if (side == 5) { if (b.boundary_back) return true; }
#endif
  return false;
}

/* The component of s: 0, 1 or 2 */
static int box_axis (scalar s)
{
#if dimension > 1
  if (s.i == s.v.y.i)
    return 1;
#endif
#if dimension > 2
  if (s.i == s.v.z.i)
    return 2;
#endif
  return 0;
}

/* which = 0, 1 or 2: s.v.n, s.v.t or s.v.r */
static scalar box_component (scalar s, int which)
{
  vector v = s.v;             /* qcc cannot return s.v.x in a kernel */
#if dimension > 1
  if (which == 1)
    return v.y;
#endif
#if dimension > 2
  if (which == 2)
    return v.z;
#endif
  return v.x;
}

/* s, or the component which has its condition on the wall across axis w. In 3D,
   v.t and v.r are not chosen in the same way on the walls, on the edges and in
   the corners: this is what Basilisk does. out: the walls crossed, 1 bit each */
static scalar box_condition (scalar s, int w, int out)
{
  if (s.v.x.i < 0)
    return s;
  int c = box_axis (s);
  if (c == w)
    return box_component (s, 0);
#if dimension > 2
  if (out == 7)
    return box_component (s, c == 2 ? 2 : 1);
  if (out != 1 << w)
    return box_component (s, out & (1 << c) ? 1 : 2);
  return box_component (s, (c - w + 3) % 3);
#else
  return box_component (s, 1);
#endif
}

static void box_scalar (Point point, scalar s)
{
  int i = _tree_out (point.i, point.level, 0), j = 0, k = 0, out = 0;
#if dimension > 1
  j = _tree_out (point.j, point.level, 1);
#endif
#if dimension > 2
  k = _tree_out (point.k, point.level, 2);
#endif
  if (i != 0) out |= 1;
  if (j != 0) out |= 2;
  if (k != 0) out |= 4;
  /* In a corner, along the diagonal: the largest distance on each axis. This is what
     Basilisk does, it only matters with two layers */
  int distance = max(abs(i), max(abs(j), abs(k)));
  if (i != 0) i = i > 0 ? distance : - distance;
  if (j != 0) j = j > 0 ? distance : - distance;
  if (k != 0) k = k > 0 ? distance : - distance;
  if (out != 0 && distance <= BGHOSTS && allocated(i,j,k) &&
      !is_boundary(neighbor(i,j,k))) {       /* on level 0 it can be on the other side */
    double inside = s[i,j,k], sum = inside;
    if (i != 0)
      sum += box_value (neighborp(i,j,k), neighborp(0,j,k),
			box_condition (s, 0, out), s, i > 0 ? 1 : 0) - inside;
#if dimension > 1
    if (j != 0)
      sum += box_value (neighborp(i,j,k), neighborp(i,0,k),
			box_condition (s, 1, out), s, j > 0 ? 3 : 2) - inside;
#endif
#if dimension > 2
    if (k != 0)
      sum += box_value (neighborp(i,j,k), neighborp(i,j,0),
			box_condition (s, 2, out), s, k > 0 ? 5 : 4) - inside;
#endif
    s[] = sum;
  }
}

/**
For a face field, the faces on the wall itself (only if there is a condition on
the normal component), and the faces of the ghost cells which prolong those of
the cells inside. */

#define is_neighbor(...) (allocated(__VA_ARGS__) &&		\
			  !is_boundary(neighbor(__VA_ARGS__)))

/* A cell inside which has the same face (or the next one, along x) on its side:
   -1 or 1 along y, -2 or 2 along z, 0 if there is none. In the frame of the axis:
   y is the next axis, and z the one after */
foreach_dimension()
static int box_beside_x (Point point)
{
#if dimension > 1
  if (is_neighbor(0,-1) || is_neighbor(-1,-1))
    return -1;
#endif
#if dimension > 2
  if (is_neighbor(0,0,-1) || is_neighbor(-1,0,-1))
    return -2;
#endif
#if dimension > 1
  if (is_neighbor(0,1) || is_neighbor(-1,1))
    return 1;
#endif
#if dimension > 2
  if (is_neighbor(0,0,1) || is_neighbor(-1,0,1))
    return 2;
#endif
  return 0;
}

/* The faces on the wall. n: the scalar with the condition on v.n */
foreach_dimension()
static void box_wall_x (Point point, vector v, int axis, scalar n)
{
  if (is_neighbor(1))
    if (box_has_condition (n, 2*axis + 1))
      v.x[1] = box_value (neighborp(1), point, n, v.x, 2*axis + 1);
  if (is_neighbor(-1))
    if (box_has_condition (n, 2*axis))
      v.x[] = box_value (neighborp(-1), point, n, v.x, 2*axis);
}

/* The other faces of the ghosts. t, r: the scalars with the conditions on v.t and
   v.r. In 3D the wall on the side of the next axis uses v.r, as in Basilisk */
foreach_dimension()
static void box_face_x (Point point, vector v, int axis, scalar t, scalar r)
{
  if (!is_neighbor(-1)) {
    /* the sides are written as constants: qcc must know them */
    int beside = box_beside_x (point);
#if dimension > 1
    int a = 2*((axis + 1) % dimension);
    if (beside == 1)
      v.x[] = box_value (neighborp(0,1), point, r, v.x, a + 1);
    if (beside == -1)
      v.x[] = box_value (neighborp(0,-1), point, r, v.x, a);
#endif
#if dimension > 2
    int b = 2*((axis + 2) % dimension);
    if (beside == 2)
      v.x[] = box_value (neighborp(0,0,1), point, t, v.x, b + 1);
    if (beside == -2)
      v.x[] = box_value (neighborp(0,0,-1), point, t, v.x, b);
#endif
    if (beside == 0)
      v.x[] = 0.;
  }
}

/* The list of ghosts also has the copies of the root, on periodic axes */
static bool box_is_ghost (Point point)
{
#if dimension == 1
  return _tree_out (point.i, point.level, 0) != 0;
#elif dimension == 2
  return _tree_out (point.i, point.level, 0) != 0 || _tree_out (point.j, point.level, 1) != 0;
#else
  return _tree_out (point.i, point.level, 0) != 0 || _tree_out (point.j, point.level, 1) != 0 ||
    _tree_out (point.k, point.level, 2) != 0;
#endif
}

static void box_boundary_level (const Boundary * b, scalar * list, int l)
{
  scalar * scalars = NULL;
  vector * faces = NULL;
  for (scalar s in list)
    if (!is_constant(s) && s.refine != no_restriction) {
      if (s.face) {
	if (s.v.x.i == s.i)
	  faces = vectors_add (faces, s.v);
      }
      else if (s.boundary[0])
	scalars = list_add (scalars, s);
    }
  for (scalar s in all)                /* a list would forget those of cm, fm */
    if (s.boundary) {
      s.boundary_right  = s.boundary[right];
      s.boundary_left   = s.boundary[left];
#if dimension > 1
      s.boundary_top    = s.boundary[top];
      s.boundary_bottom = s.boundary[bottom];
#endif
#if dimension > 2
      s.boundary_front  = s.boundary[front];
      s.boundary_back   = s.boundary[back];
#endif
    }
  if (scalars)
    foreach_boundary_level (l, nowarning)
      for (scalar s in scalars)
	box_scalar (point, s);
  /**
  Two loops for the faces: near an edge, the second one reads faces which the
  first one sets. In a single loop, as in Basilisk, the result depends on the order
  of the cells, and there is no order on the card. */

  if (faces) {
    foreach_boundary_level (l, nowarning)
      if (box_is_ghost (point))
	for (vector v in faces) {
	  box_wall_x (point, v, 0, v.x);
#if dimension > 1
	  box_wall_y (point, v, 1, v.x);
#endif
#if dimension > 2
	  box_wall_z (point, v, 2, v.x);
#endif
	}
    foreach_boundary_level (l, nowarning)
      if (box_is_ghost (point))
	for (vector v in faces) {
#if dimension == 1
	  box_face_x (point, v, 0, v.x, v.x);
#elif dimension == 2
	  box_face_x (point, v, 0, v.y, v.y);
	  box_face_y (point, v, 1, v.y, v.y);
#else
	  box_face_x (point, v, 0, v.y, v.z);
	  box_face_y (point, v, 1, v.y, v.z);
	  box_face_z (point, v, 2, v.y, v.z);
#endif
	}
  }
  free (scalars);
  free (faces);
}

/**
## Fluxes on the faces between two levels

The coarse face gets the mean of its fine faces, as halo_face() of
tree-common.h. That one loops on a structure of lists, which a kernel cannot
have. */

foreach_dimension()
static void face_fluxes_x (scalar * list)
{
  for (scalar s in list) {
    s.stencil.bc |= s_face;
    s.stencil.bc &= ~s_centered;
  }
  if (list)
    for (int l = depth() - 1; l >= 0; l--)
      foreach_halo_level (l, nowarning) {
	if (is_refined (neighbor(-1)))
	  for (scalar s in list)
#if dimension == 1
	    s[] = fine(s,0);
#elif dimension == 2
	    s[] = (fine(s,0,0) + fine(s,0,1))/2.;
#else
	    s[] = (fine(s,0,0,0) + fine(s,0,1,0) +
		   fine(s,0,0,1) + fine(s,0,1,1))/4.;
#endif
	if (is_refined (neighbor(1)))
	  for (scalar s in list)
#if dimension == 1
	    s[1] = fine(s,2);
#elif dimension == 2
	    s[1] = (fine(s,2,0) + fine(s,2,1))/2.;
#else
	    s[1] = (fine(s,2,0,0) + fine(s,2,1,0) +
		    fine(s,2,0,1) + fine(s,2,1,1))/4.;
#endif
      }
}

static void face_fluxes (vectorl vl)
{
  foreach_dimension()
    face_fluxes_x (vl.x);
}

// overload the default periodic() function
void tree_periodic (int dir)
{
  int depth = grid ? depth() : -1;
  if (grid)
    free_grid();
  periodic (dir);
  if (depth >= 0)
    init_grid (1 << depth);
}
#define periodic(dir) tree_periodic(dir)

void mpi_boundary_refine  (scalar * list){}
void mpi_boundary_coarsen (int a, int b){}
void mpi_boundary_update  (scalar * list) {
  for (scalar s in list)
    set_dirty_stencil (s);
  boundary (list);
}

void own_tree_methods()
{
  tree_methods();
  boundary_face = face_fluxes;
}

#undef _I
#undef _J
#undef _K
#undef _DELTA
