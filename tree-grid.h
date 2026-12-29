/**
# Our tree as a grid of Basilisk

The same interface as [grid/tree.h](/src/grid/tree.h), on top of
[our own tree](tree.h). Refinement, coarsening and the boundary conditions are
those of Basilisk: tree-common.h is not changed. On the card, adapt_wavelet() is
in tree-grid-adapt.h.

* A cell is found with its indices, through the lookup table: id = nvdb_get().
* `cell` is a small structure, one for each id.
* The value of scalar s in cell id is _fields[s.i*_size + id].

Used by grid/cuda/quadtree.h and grid/cuda/octree.h, which run the loops on the
card (tree-grid-gpu.h), and by the grids of the tests, on the CPU only. The
other half is tree-grid-bc.h.

Not possible: mask(), MPI, layers. */

#if SINGLE_PRECISION
typedef float real;
#else
typedef double real;
#endif

#include "tree.h"
#include "tree-range.h"

#if _MPI
# error "this grid does not work with MPI"
#endif
#if LAYERS
# error "this grid does not work with layers"
#endif

struct _Point {
  int i;
#if dimension > 1
  int j;
#endif
#if dimension > 2
  int k;
#endif
  int level;
  int id;                    /* only used on the card */
  int axis;                  /* foreach_face(): the axis of the face */
@define _BLOCK_INDEX
};
static Point last_point;

#if _GPU
static bool _gpu_done_ = false;   /* the last loop was done on the card */
#endif

#define _I     (point.i - GHOSTS)
#define _J     (point.j - GHOSTS)
#define _K     (point.k - GHOSTS)
#define _DELTA (1./(1 << point.level))

/**
## The grid */

typedef struct {
  unsigned short flags;
  unsigned short neighbors;  /* refined cells in the 3^dimension around it */
  int pid;                   /* 0, or - 1 - side for the ghost cells */
} Cell;

enum {
  active    = 1 << 0,
  leaf      = 1 << 1,
  border    = 1 << 2,
  vertex    = 1 << 3,
  user      = 4
};

typedef struct { int n; } Cache;       /* only for refine_cell() */

typedef struct {
  Grid g;
  Cache refined;
  bool dirty;                /* not used: see update_cache() */
} TreeGrid;

#define tree ((TreeGrid *)grid)

static Tree * _tree = NULL;
static Cell * _cells = NULL;           /* these two arrays follow the pool */
static real * _fields = NULL;
static size_t _size = 0;               /* values for each scalar */
static long _nfamily[TREE_MAX_DEPTH + 2];  /* families of each level */
static int * _vertices = NULL, _nvertices = 0;
static bool _vertices_dirty = true;
static bool _cells_dirty = false;      /* _cells is not the one of the tree */

@define depth() (grid->depth)

/**
Families are one after the other in memory, so with id = -1, "no cell", the
value read is one of the scalar before. There is some room in front of the
first one, so that this is never an error. */

#define FIELDS_FRONT TREE_NCHILDREN
#define field_size() _size
#define grid_data()  ((char *) _fields)

/**
## From indices to cells

qcc must see the names below as functions: it then rotates their arguments in
foreach_dimension(), and leaves them as they are in the kernels, where they have
another definition (tree-grid-gpu.h). */

Cell neighbor (int i, int j, int k);
Cell aparent (int i, int j, int k);
Cell child (int i, int j, int k);
bool allocated (int i, int j, int k);
bool allocated_child (int i, int j, int k);
Point neighborp (int i, int j, int k);
int _tree_first_child (int id);
int _tree_parent_id (int id);
int _tree_out (int i, int level, int axis);

/* the copies of level 0 are the root: see tree-links.h */
static inline int _cpu_original (int id)
{
  return id >= 0 && id < TREE_NLEVEL0 ? _tree->cell[id] : id;
}

static inline int _cpu_id (int l, int i, int j, int k)
{
#if dimension == 1
  return _cpu_original (nvdb_get (&_tree->lookup, l, i));
#elif dimension == 2
  return _cpu_original (nvdb_get (&_tree->lookup, l, i, j));
#else
  return _cpu_original (nvdb_get (&_tree->lookup, l, i, j, k));
#endif
}

static inline Point _cpu_point (int id)
{
  Point p;
  p.i = tree_x (&_tree->links, id, 0);
#if dimension > 1
  p.j = tree_x (&_tree->links, id, 1);
#endif
#if dimension > 2
  p.k = tree_x (&_tree->links, id, 2);
#endif
  p.level = tree_level (&_tree->links, id);
  p.id = id, p.axis = 0;
  return p;
}

static inline Point _cpu_move (Point p, int i, int j, int k)
{
  p.i += i;
#if dimension > 1
  p.j += j;
#endif
#if dimension > 2
  p.k += k;
#endif
  p.id = -1;
  return p;
}

static inline int _cpu_index (Point p, int d)
{
#if dimension > 1
  if (d == 1) return p.j;
#endif
#if dimension > 2
  if (d == 2) return p.k;
#endif
  return p.i;
}

/* 0: inside the domain along axis d. 1 or 2: this distance on the left of it.
   -1 or -2: on the right */
static inline int _cpu_out (int i, int l, int d)
{
  i -= GHOSTS;
  int n = 1 << l;
  if (_tree->periodic & (1 << d))
    return 0;
  return i < 0 ? - i : i >= n ? n - 1 - i : 0;
}

#if dimension == 1
@define _AT(p,i1,j1,k1) (_cpu_id ((p).level, (p).i + (i1), 0, 0))
@define _AT_CHILD(i1,j1,k1) (_cpu_id (point.level + 1, 2*point.i - GHOSTS + (i1), 0, 0))
@define _AT_PARENT(i1,j1,k1) (_cpu_id (point.level - 1, (point.i + GHOSTS)/2 + (i1), 0, 0))
#elif dimension == 2
@define _AT(p,i1,j1,k1) (_cpu_id ((p).level, (p).i + (i1), (p).j + (j1), 0))
@def _AT_CHILD(i1,j1,k1) (_cpu_id (point.level + 1, 2*point.i - GHOSTS + (i1),
				   2*point.j - GHOSTS + (j1), 0))
@
@def _AT_PARENT(i1,j1,k1) (_cpu_id (point.level - 1, (point.i + GHOSTS)/2 + (i1),
				    (point.j + GHOSTS)/2 + (j1), 0))
@
#else // dimension == 3
@define _AT(p,i1,j1,k1) (_cpu_id ((p).level, (p).i + (i1), (p).j + (j1), (p).k + (k1)))
@def _AT_CHILD(i1,j1,k1) (_cpu_id (point.level + 1, 2*point.i - GHOSTS + (i1),
				   2*point.j - GHOSTS + (j1),
				   2*point.k - GHOSTS + (k1)))
@
@def _AT_PARENT(i1,j1,k1) (_cpu_id (point.level - 1, (point.i + GHOSTS)/2 + (i1),
				    (point.j + GHOSTS)/2 + (j1),
				    (point.k + GHOSTS)/2 + (k1)))
@
#endif

@define neighbor(k,l,n)        (_cells[_AT(point,k,l,n)])
@define aparent(k,l,n)         (_cells[_AT_PARENT(k,l,n)])
@define child(k,l,n)           (_cells[_AT_CHILD(k,l,n)])
@define allocated(k,l,n)       (_AT(point,k,l,n) >= 0)
@define allocated_child(k,l,n) (_AT_CHILD(k,l,n) >= 0)
@define neighborp(k,l,n)       (_cpu_move (point,k,l,n))
@define _tree_first_child(id)  (-1)
@define _tree_parent_id(id)    (-1)
@define _tree_out(i,l,axis)    (_cpu_out (i,l,axis))

#define cell (neighbor(0,0,0))

@undef val
@define val(a,k,l,n)    (_fields[_index(a,n)*_size + _AT(point,k,l,n)])
@define fine(a,k,l,n)   (_fields[_index(a,n)*_size + _AT_CHILD(k,l,n)])
@define coarse(a,k,l,n) (_fields[_index(a,n)*_size + _AT_PARENT(k,l,n)])

#define is_active(c)       ((c).flags & active)
#define is_leaf(c)         ((c).flags & leaf)
#define is_coarse()        (cell.neighbors > 0)
#define is_border(c)       ((c).flags & border)
#define is_local(c)        ((c).pid == 0)
#define is_vertex(c)       ((c).flags & vertex)
#define is_refined(c)      (!is_leaf (c) && (c).neighbors && (c).pid >= 0)
#define is_prolongation(c) (!is_leaf (c) && !(c).neighbors && (c).pid >= 0)
#define is_boundary(c)     ((c).pid < 0)
#define bid(c)             (- (c).pid - 1)

/**
## Around a cell */

macro POINT_VARIABLES (Point point = point) {
  VARIABLES();
  int level = point.level; NOT_UNUSED(level);
  Point parent = point; NOT_UNUSED(parent);
  parent.level--;
  parent.id = _tree_parent_id (point.id);
  parent.i = (point.i + GHOSTS)/2;
#if dimension == 1
  struct { int x; } child = { 2*(point.i & 1) - 1 };
#elif dimension == 2
  parent.j = (point.j + GHOSTS)/2;
  struct { int x, y; } child = { 2*(point.i & 1) - 1, 2*(point.j & 1) - 1 };
#else
  parent.j = (point.j + GHOSTS)/2;
  parent.k = (point.k + GHOSTS)/2;
  struct { int x, y, z; } child = {
    2*(point.i & 1) - 1, 2*(point.j & 1) - 1, 2*(point.k & 1) - 1
  };
#endif
  NOT_UNUSED(child);
}

macro1 foreach_child (Point point = point, break = (_c = (1 << dimension))) {
  {
    Point _origin = point;
    int _first = _tree_first_child (point.id);
    for (int _c = 0; _c < (1 << dimension); _c++) {
      point.level = _origin.level + 1;
      point.id = _first + _c;
      point.i = 2*_origin.i - GHOSTS + ((_c >> (dimension - 1)) & 1);
#if dimension > 1
      point.j = 2*_origin.j - GHOSTS + ((_c >> (dimension - 2)) & 1);
#endif
#if dimension > 2
      point.k = 2*_origin.k - GHOSTS + (_c & 1);
#endif
      POINT_VARIABLES();
      {...}
    }
    point = _origin;
  }
}

#if dimension == 1
macro1 foreach_neighbor (int _s = GHOSTS,
			 Point point = point, break = (_l = _nn + 1)) {
  {
    const int _nn = _s;
    Point _origin = point;
    for (int _l = - _nn; _l <= _nn; _l++) {
      point = _origin;
      point = neighborp (_l, 0, 0);
      POINT_VARIABLES();
      {...}
    }
    point = _origin;
  }
}
#elif dimension == 2
macro1 foreach_neighbor (int _s = GHOSTS,
			 Point point = point, break = (_l = _m = _nn + 1)) {
  {
    const int _nn = _s;
    Point _origin = point;
    for (int _l = - _nn; _l <= _nn; _l++)
      for (int _m = - _nn; _m <= _nn; _m++) {
	point = _origin;
	point = neighborp (_l, _m, 0);
	POINT_VARIABLES();
	{...}
      }
    point = _origin;
  }
}
#else // dimension == 3
macro1 foreach_neighbor (int _s = GHOSTS,
			 Point point = point, break = (_l = _m = _n = _nn + 1)) {
  {
    const int _nn = _s;
    Point _origin = point;
    for (int _l = - _nn; _l <= _nn; _l++)
      for (int _m = - _nn; _m <= _nn; _m++)
	for (int _n = - _nn; _n <= _nn; _n++) {
	  point = _origin;
	  point = neighborp (_l, _m, _n);
	  POINT_VARIABLES();
	  {...}
	}
    point = _origin;
  }
}
#endif // dimension == 3

/**
## Loops over the lists

The lists are those of [TreeLinks](tree-range.h), sorted by level. */

static void update_cache_f (void);

/* On the CPU the lists are only made when a loop needs them */
#define update_cache() { if (_tree->dirty) update_cache_f(); update_cells(); }

/* adapt_wavelet() on the card (tree-grid-adapt.h) only changes the tree: this is
   for the next loop which is done on the CPU. foreach_refined_level(): the cells
   of the list are still leaves, as on the card */
static void update_cells (void)
{
  if (!_cells_dirty)
    return;
  const TreeLinks * h = &_tree->links;
  int n = family_ids (_tree->pool);
  OMP_PARALLEL() {
    OMP(omp for schedule(static))
      for (int id = TREE_NLEVEL0; id < n; id++) {
	int f = h->flags[id], up = id;
	if (f & TREE_NODE_IS_BOUNDARY)               /* its side: from level 0 */
	  while (up >= TREE_NLEVEL0)
	    up = tree_parent (h, up);
	_cells[id] = (Cell) {
	  .flags = !f ? 0 : f & TREE_NODE_LEAF ? leaf|active :
	  tree_is_refined (f) ? active : 0,
	  .neighbors = f ? _tree->nrefined[id] : 0,
	  .pid = up == id ? 0 : _cells[up].pid
	};
      }
  }
  for (int id = 0; id < TREE_NLEVEL0; id++)
    _cells[id].neighbors = _tree->nrefined[id];
  memset (_nfamily, 0, sizeof (_nfamily));
  for (int id = TREE_NLEVEL0; id < n; id += TREE_NCHILDREN)
    if (h->flags[id])
      _nfamily[tree_level (h, id)]++;
  _cells_dirty = false;
}

static TreeRange _cpu_range (TreeLoop loop, int l)
{
#if _GPU
  if (loop == TREE_REFINED || loop == TREE_TO_COARSEN) {
    TreeRange card_adapted (TreeLoop loop, int l, int on_card);
    update_cells();
    TreeRange r = card_adapted (loop, l, false);
    if (loop == TREE_REFINED)
      for (int i = 0; i < r.n[0]; i++)
	_cells[r.list[0][i]].flags |= leaf;
    return r;
  }
#endif
  update_cache();
  if (loop != TREE_VERTICES)
    return tree_range (&_tree->links, loop, l);
  void update_vertices (void);
  update_vertices();
  TreeRange r = {{0}};
  r.list[0] = _vertices, r.n[0] = _nvertices;
  return r;
}

macro2 foreach_range (int _loop, int _l, Reduce reductions = None)
{
  {
    TreeRange _range = _cpu_range (_loop, _l);
    OMP_PARALLEL (reductions) {
      int ig = 0, jg = 0, kg = 0; NOT_UNUSED(ig); NOT_UNUSED(jg); NOT_UNUSED(kg);
      int _k, _end = tree_range_size (&_range);
      OMP(omp for schedule(static))
	for (_k = 0; _k < _end; _k++) {
	  int _axis = 0;
	  Point point = _cpu_point (tree_range_id (&_tree->links, &_range, _k, &_axis));
	  point.axis = _axis; NOT_UNUSED (point);
	  {...}
	}
    }
  }
}

macro2 foreach (char flags = 0, Reduce reductions = None) {
  foreach_range (TREE_LEAVES, 0, reductions)
    {...}
}

macro2 foreach_face_generic (char flags = 0, Reduce reductions = None,
			     const char * order = "xyz") {
  foreach_range (TREE_FACES, 0, reductions)
    {...}
}

macro1 is_face_x (Point _p = point) {
  if (_p.axis == 0) {
    int ig = -1; NOT_UNUSED(ig);
    {...}
  }
}

#if dimension > 1
macro1 is_face_y (Point _p = point) {
  if (_p.axis == 1) {
    int jg = -1; NOT_UNUSED(jg);
    {...}
  }
}
#endif
#if dimension > 2
macro1 is_face_z (Point _p = point) {
  if (_p.axis == 2) {
    int kg = -1; NOT_UNUSED(kg);
    {...}
  }
}
#endif

#if dimension == 3
# define foreach_edge(...)			\
  foreach_vertex (__VA_ARGS__)			\
    foreach_dimension()				\
    if (is_vertex(neighbor(1)))
#else // dimension < 3
# define foreach_edge(...) foreach_face(y,x,__VA_ARGS__)
#endif

macro2 foreach_level (int l, char flags = 0, Reduce reductions = None) {
  foreach_range (TREE_LEVEL, l, reductions)
    {...}
}

macro2 foreach_coarse_level (int l, char flags = 0, Reduce reductions = None) {
  foreach_range (TREE_COARSE_LEVEL, l, reductions)
    {...}
}

macro2 foreach_level_or_leaf (int l, char flags = 0, Reduce reductions = None) {
  foreach_range (TREE_LEVEL_OR_LEAF, l, reductions)
    {...}
}

macro2 foreach_halo_level (int l, char flags = 0, Reduce reductions = None) {
  foreach_range (TREE_HALO, l, reductions)
    {...}
}

macro2 foreach_refined_level (int l, char flags = 0, Reduce reductions = None) {
  foreach_range (TREE_REFINED, l, reductions)
    {...}
}

macro2 foreach_to_coarsen (char flags = 0, Reduce reductions = None) {
  foreach_range (TREE_TO_COARSEN, 0, reductions)
    {...}
}

macro2 foreach_boundary_level (int l, char flags = 0, Reduce reductions = None) {
  foreach_range (TREE_GHOSTS, l, reductions)
    {...}
}

/* used as foreach_halo (prolongation, l). The other type, `restriction`, is
   only useful with mask() */
#define foreach_halo(type, l) foreach_halo_##type(l)
#define foreach_halo_prolongation(l) foreach_halo_level(l, nowarning)

macro2 foreach_vertex (char flags = 0, Reduce reductions = None) {
  foreach_range (TREE_VERTICES, 0, reductions) {
    int ig = -1; NOT_UNUSED (ig);
#if dimension > 1
    int jg = -1; NOT_UNUSED (jg);
#endif
#if dimension > 2
    int kg = -1; NOT_UNUSED (kg);
#endif
    {...}
  }
}

static void update_cache_f (void)
{
  tree_update (_tree);
  _vertices_dirty = true;
#if !_GPU
  tree_commit (_tree);               /* on the card: see tree_to_card() */
#endif
}

/* The corners of the leaves. Vertex id is the lower left corner of cell id */
void update_vertices (void)
{
  if (!_vertices_dirty)
    return;
  const TreeLinks * h = &_tree->links;
  for (int id = 0; id < h->n; id++)
    if (h->flags[id])
      _cells[id].flags &= ~vertex;
  qrealloc (_vertices, h->n, int);
  _nvertices = 0;
  for (int e = 0; e < h->nleaves; e++)
    for (int c = 0; c < TREE_NCHILDREN; c++) {
      int o[dimension];
      for (int d = 0; d < dimension; d++)
	o[d] = c >> (dimension - 1 - d) & 1;
      int id = _cpu_original (tree_offset (h, h->leaves[e], o, (1 << dimension) - 1));
      if (!(_cells[id].flags & vertex)) {
	_cells[id].flags |= vertex;
	_vertices[_nvertices++] = id;
      }
    }
  _vertices_dirty = false;
}

/**
## Loops over the tree

On the CPU only. They go into the children, and can change the mesh or any
field without qcc knowing about it: the fields must all come back first. */

#if _GPU
void tree_on_cpu (void);
void mesh_has_changed (void);
#else
# define tree_on_cpu()
#endif

#include "grid/foreach_cell.h"

macro2 foreach_cell()
{
  {
    tree_on_cpu();
#if dimension == 1
    Point root = {GHOSTS,0};
#elif dimension == 2
    Point root = {GHOSTS,GHOSTS,0};
#else // dimension == 3
    Point root = {GHOSTS,GHOSTS,GHOSTS,0};
#endif
    foreach_cell_root (root)
      {...}
  }
}

macro2 foreach_cell_post (bool condition)
{
  {
    tree_on_cpu();
#if dimension == 1
    Point root = {GHOSTS,0};
#elif dimension == 2
    Point root = {GHOSTS,GHOSTS,0};
#else // dimension == 3
    Point root = {GHOSTS,GHOSTS,GHOSTS,0};
#endif
    foreach_cell_post_root (condition, root)
      {...}
  }
}

macro2 foreach_leaf()
{
  foreach_cell()
    if (is_leaf (cell)) {
      if (is_active(cell) && is_local(cell))
	{...}
      continue;
    }
}

/**
## Fields */

/* the arrays with room for n scalars of size values. They keep their values */
static void fields_resize (int n, size_t size)
{
  int nold = _size ? datasize/sizeof(real) : 0;
  real * a = (real *) calloc (n*size + FIELDS_FRONT, sizeof (real));
  assert (a);
  a += FIELDS_FRONT;
  for (int s = 0; s < nold && s < n; s++)
    memcpy (a + s*size, _fields + s*_size, min(size, _size)*sizeof (real));
  if (_fields)
    free (_fields - FIELDS_FRONT);
  _fields = a, _size = size;
}

void realloc_scalar (int size)
{
  if (_size)
    fields_resize ((datasize + size)/sizeof(real), _size);
  datasize += size;
}

@if TRASH
@ undef trash
@ define trash(list) reset(list, undefined)
@endif

void reset (void * alist, double val)
{
  scalar * list = (scalar *) alist;
  for (scalar s in list)
    if (!is_constant(s))
      for (size_t i = 0; i < _size*max(s.block, 1); i++)
	_fields[s.i*_size + i] = val;
}

/**
## Changing the mesh

Not for adapt_wavelet() on the card, which changes the tree itself.

refine_cell() and coarsen_cell() of Basilisk call these two functions, for the
mesh itself. They do the rest: balance, values, and the flag `leaf`. */

static void change_mesh (int id, int refined)
{
  grid->n += refined*(TREE_NCHILDREN - 1);
  grid->tn = grid->n;
  int l = tree_level (&_tree->links, id), nvar = datasize/sizeof(real);
#if _GPU
  mesh_has_changed();
#endif
  size_t size = (size_t) family_max (_tree->pool) << dimension;
  if (size > _size)
    fields_resize (nvar, size);
  for (int dir = 0; dir < TREE_NGROUPS; dir++) {
    int n = _cpu_original (tree_neighbor_dir (&_tree->links, id, dir));
    if (n < 0)
      continue;
    if (refined > 0) {
      if (_cells[n].neighbors++ == 0) {               /* it has new children */
	_nfamily[l + 1]++;
	int first = _tree->links.child[n];
	for (int c = 0; c < TREE_NCHILDREN; c++)
	  _cells[first + c] = (Cell) {.pid = _cells[n].pid};
	for (int s = 0; s < nvar; s++)
	  memset (_fields + s*_size + first, 0, TREE_NCHILDREN*sizeof (real));
      }
    }
    else if (--_cells[n].neighbors == 0)
      _nfamily[l + 1]--;
  }
  grid->depth = 0;
  while (grid->depth < TREE_MAX_DEPTH && _nfamily[grid->depth + 1])
    grid->depth++;
  grid->maxdepth = grid->depth;
}

void increment_neighbors (Point point)
{
  int id = _AT(point,0,0,0);
  assert (point.level < TREE_MAX_DEPTH);
  tree_split (_tree, id);
  change_mesh (id, 1);
}

void decrement_neighbors (Point point)
{
  int id = _AT(point,0,0,0);
  tree_merge (_tree, id);
  change_mesh (id, -1);
  if (_cells[id].neighbors)
    for (int c = 0; c < TREE_NCHILDREN; c++) {
      int i = _tree->links.child[id] + c;
      _cells[i].flags = 0, _cells[i].pid = _cells[id].pid;
    }
}

/* the same as in Basilisk, but does not need the lists */
bool tree_is_full()
{
  return (grid->tn == 1L << grid->maxdepth*dimension);
}

/**
## Creation */

void free_grid (void)
{
  if (!grid)
    return;
  free_boundaries();
  tree_free (_tree);                   /* and _cells */
  _tree = NULL, _cells = NULL;
  if (_fields)
    free (_fields - FIELDS_FRONT);
  _fields = NULL, _size = 0;
  free (_vertices), _vertices = NULL;
  _vertices_dirty = true;
  free (grid);
  grid = NULL;
}

static void refine_level (int depth);
static void box_boundary_level (const Boundary * b, scalar * list, int l);

#ifndef GRID_STRUCT
# define GRID_STRUCT TreeGrid
#endif

trace
void init_grid (int n)
{
  free_grid();
  if (tree_bghosts() < BGHOSTS) {
    fprintf (stderr, "tree: this program needs %d layers of ghost cells, but the "
	     "library was compiled with -DBGHOSTS=%d\n", BGHOSTS, tree_bghosts());
    exit (1);
  }
  int depth = 0;
  while (n > 1) {
    if (n % 2) {
      fprintf (stderr, "tree: N must be a power-of-two\n");
      exit (1);
    }
    n /= 2;
    depth++;
  }
  grid = (Grid *) calloc (1, sizeof (GRID_STRUCT));
  grid->n = grid->tn = 1;
  int periodic = 0;
#if dimension == 1
  periodic = Period.x;
#elif dimension == 2
  periodic = Period.x | Period.y << 1;
#else
  periodic = Period.x | Period.y << 1 | Period.z << 2;
#endif
  _tree = tree_new (0, periodic);
  family_attach_cells (_tree->pool, _cells);
  fields_resize (datasize/sizeof(real),
		 (size_t) family_max (_tree->pool) << dimension);
  memset (_nfamily, 0, sizeof (_nfamily));
  for (int id = 0; id < TREE_NLEVEL0; id++) {
    Point p = _cpu_point (id);
    _cells[id] = (Cell) {0};
    for (int d = dimension - 1; d >= 0; d--)
      if (_cpu_out (_cpu_index (p, d), 0, d))
	_cells[id].pid = - 1 - (2*d + (_cpu_out (_cpu_index (p, d), 0, d) > 0));
  }
  _cells[TREE_ROOT_ID].flags = leaf|active;
  N = 1 << depth;
  // boundaries
  Boundary * b = qcalloc (1, Boundary);
  b->level = box_boundary_level;
  add_boundary (b);
  refine_level (depth);
  reset (all, 0.);
}

Point locate (double xp = 0., double yp = 0., double zp = 0.)
{
  update_cells();
  for (int l = depth(); l >= 0; l--) {
    Point point = {0};
    point.level = l;
    int n = 1 << point.level;
    point.i = floor ((xp - X0)/L0*n) + GHOSTS;
#if dimension >= 2
    point.j = floor ((yp - Y0)/L0*n) + GHOSTS;
#endif
#if dimension >= 3
    point.k = floor ((zp - Z0)/L0*n) + GHOSTS;
#endif
    if (allocated(0) && is_local(cell) && is_leaf(cell))
      return point;
  }
  Point point = {0};
  point.level = -1;
  return point;
}

#include "grid/variables.h"

macro2 foreach_boundary (int _b, char flags = 0, Reduce reductions = None) {
  for (int _l = depth(); _l >= 0; _l--)
    foreach_range (TREE_GHOSTS, _l, reductions) {
      POINT_VARIABLES();
      if (bid(cell) == _b)
	for (int _d = 0; _d < dimension; _d++) {
	  for (int _i = -1; _i <= 1; _i += 2) {
	    if (_d == 0) ig = _i; else if (_d == 1) jg = _i; else kg = _i;
	    if (allocated(-ig,-jg,-kg) &&
		is_leaf (neighbor(-ig,-jg,-kg)) &&
		!is_boundary(neighbor(-ig,-jg,-kg)) &&
		is_local(neighbor(-ig,-jg,-kg))) {
	      point.i -= ig; x -= ig*Delta/2.;
#if dimension >= 2
	      point.j -= jg; y -= jg*Delta/2.;
#endif
#if dimension >= 3
	      point.k -= kg; z -= kg*Delta/2.;
#endif
	      {...}
	      point.i += ig; x += ig*Delta/2.;
#if dimension >= 2
	      point.j += jg; y += jg*Delta/2.;
#endif
#if dimension >= 3
	      point.k += kg; z += kg*Delta/2.;
#endif
	    }
	  }
	  ig = jg = kg = 0;
	}
    }
}
