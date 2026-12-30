/**
# Loops on the card

qcc writes the body of each loop twice: in C for the CPU, and as a text, the
kernel. Before the loop it calls `foreach_..._stencil()`, defined here, which
runs a short version of the body to know which fields are read and written, and
then tree_end_stencil(). If this one returns true, the loop has been done on the
card and the one on the CPU is skipped.

This has the role of [grid/gpu/gpu.h](/src/grid/gpu/gpu.h) and
[grid/gpu/grid.h](/src/grid/gpu/grid.h), which are for Cartesian grids. The
differences are:

* a kernel runs on a list of cells, which is an argument: the same kernel is
  used for all levels, and for all meshes.
* boundary conditions, restriction and prolongation are not added at the end of
  the kernels. They are loops of Basilisk (tree-common.h and tree-grid-bc.h),
  which become kernels like the others.
* loops on levels do not apply boundary conditions, as for tree.h on the CPU.
* each block of threads does its part of the reductions.

Always on the CPU: all the traversals of the tree (foreach_cell()...), and what the
card cannot do (printing, calls to unknown functions...): there is then a warning. */

#include "tree-card.h"

/* where the values of a field are up to date */
attribute {
  struct {
    int stored;   // 0: on both the CPU and the card, 1: CPU only, -1: card only
    int index;    // in the attributes of the kernel, plus one. 0: not used
  } gpu;
}

typedef struct {
  TreeLoop loop;
  int level;
  coord p;                                       /* for foreach_point() */
  /* for foreach_region(): the box, the number of points along each axis, and the
     variable which is the position of the point */
  const coord * box, * sample;
  coord n;
  int side;                       /* for foreach_boundary(): the side, plus one */
} LoopRegion;

bool on_cpu = false;                             /* true: no kernels at all */
static bool _card_ready = false;

bool tree_end_stencil (ForeachData * loop, const LoopRegion * region,
		       External * externals, const char * kernel);

#undef device_synchronize
#define device_synchronize() card_wait()

@ifndef tracing
  @ def tracing(func, file, line) do {
    device_synchronize();
    tracing(func, file, line);
  } while(0) @
  @ def end_tracing(func, file, line) do {
    device_synchronize();
    end_tracing(func, file, line);
  } while(0) @
@endif

/**
## What a loop reads and writes

Loops on the leaves use the functions of cartesian-common.h, which also check
the stencils. Loops on levels are written by people who know the tree: they can
also write in the neighbours or in the children. There we only need to know which
fields are used. The same for foreach_boundary(). */

static bool _level_loop = false;

static void tree_stencil (Point p, scalar s, int i, int j, int k, bool overflow,
			  const char * file, int line)
{
  if (!_level_loop)
    stencil_val (p, s, i, j, k, file, line, overflow);
  else if (!is_constant(s) && s.i >= 0) {
    if (s.block < 0)
      s.i += s.block;
    s.stencil.io |= s_input;
  }
}

static void tree_stencil_a (Point p, scalar s, int i, int j, int k, bool input,
			    const char * file, int line)
{
  if (!_level_loop || is_constant(s) || s.i < 0)
    stencil_val_a (p, s, i, j, k, input, file, line);
  else {
    if (s.block < 0)
      s.i += s.block;
    s.stencil.io |= s_output;
  }
}

@undef _stencil_val
@undef _stencil_val_o
@undef _stencil_val_a
@undef _stencil_val_r
@def _stencil_val(a,_i,_j,_k)
  tree_stencil (point, a, _i, _j, _k, false, S__FILE__, S_LINENO)
@
@def _stencil_val_o(a,_i,_j,_k)
  tree_stencil (point, a, _i, _j, _k, true, S__FILE__, S_LINENO)
@
@def _stencil_val_a(a,_i,_j,_k)
  tree_stencil_a (point, a, _i, _j, _k, false, S__FILE__, S_LINENO)
@
@def _stencil_val_r(a,_i,_j,_k)
  tree_stencil_a (point, a, _i, _j, _k, true, S__FILE__, S_LINENO)
@

macro2 BEGIN_FOREACH()
{
  if (_gpu_done_)
    _gpu_done_ = false;
  else {
    {...}
  }
}

macro2 foreach_stencil_generic (char flags, Reduce reductions, int _kind,
				int _parallel, External * _externals,
				const char * _kernel)
{
  static ForeachData _loop = {
    .fname = S__FILE__, .func = S__func__, .line = S_LINENO, .first = 1
  };
  _loop.parallel = _parallel;
  if (baseblock)
    for (scalar s = baseblock[0], * i = baseblock; s.i >= 0; i++, s = *i) {
      _attribute[s.i].stencil.io = 0;
      _attribute[s.i].stencil.width = 0;
    }
  int ig = 0, jg = 0, kg = 0; NOT_UNUSED(ig); NOT_UNUSED(jg); NOT_UNUSED(kg);
  Point point = {0}; NOT_UNUSED (point);
  LoopRegion _region = { .loop = _kind };
  _level_loop = _kind != TREE_LEAVES && _kind != TREE_FACES &&
    _kind != TREE_VERTICES && _kind != TREE_POINT;

  {...}

  _gpu_done_ = tree_end_stencil (&_loop, &_region, _externals, _kernel);
  _loop.first = 0;
}

macro2 foreach_stencil (char flags, Reduce reductions,
			int _parallel, External * _externals, const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_LEAVES,
			   _parallel, _externals, _kernel)
    {...}
}

macro2 foreach_face_stencil (char flags, Reduce reductions, const char * _order,
			     int _parallel, External * _externals,
			     const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_FACES,
			   _parallel, _externals, _kernel)
    {...}
}

macro2 foreach_vertex_stencil (char flags, Reduce reductions,
			       int _parallel, External * _externals,
			       const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_VERTICES,
			   _parallel, _externals, _kernel) {
    _loop.vertex = true;
    {...}
  }
}

macro2 foreach_point_stencil (double _xp, double _yp, double _zp,
			      char flags, Reduce reductions,
			      int _parallel, External * _externals,
			      const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_POINT,
			   _parallel, _externals, _kernel) {
    _region.p = (coord){ _xp, _yp, _zp };
    {...}
  }
}

macro2 foreach_region_stencil (coord _p, coord _box[2], coord _n,
			       char flags, Reduce reductions,
			       int _parallel, External * _externals,
			       const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_LEAVES,
			   _parallel, _externals, _kernel) {
    if (_n.x < 1) _n.x = 1;                       /* as in foreach_region() */
    if (_n.y < 1) _n.y = 1;
    if (_n.z < 1) _n.z = 1;
    _region.box = _box, _region.n = _n, _region.sample = &_p;
    {...}
  }
}

macro2 foreach_boundary_stencil (int _b, char flags, Reduce reductions,
				 int _parallel, External * _externals,
				 const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_LEAVES,
			   _parallel, _externals, _kernel) {
    /* as in Basilisk on the CPU: no automatic boundary conditions, and the body can
       write in the ghost cells */
    _level_loop = true;
    _region.side = (_b) + 1;
    {...}
  }
}

macro2 foreach_level_stencil (int _level, char flags, Reduce reductions,
			      int _parallel, External * _externals,
			      const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_LEVEL,
			   _parallel, _externals, _kernel) {
    _region.level = _level;
    {...}
  }
}

macro2 foreach_coarse_level_stencil (int _level, char flags, Reduce reductions,
				     int _parallel, External * _externals,
				     const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_COARSE_LEVEL,
			   _parallel, _externals, _kernel) {
    _region.level = _level;
    {...}
  }
}

macro2 foreach_level_or_leaf_stencil (int _level, char flags, Reduce reductions,
				      int _parallel, External * _externals,
				      const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_LEVEL_OR_LEAF,
			   _parallel, _externals, _kernel) {
    _region.level = _level;
    {...}
  }
}

macro2 foreach_halo_level_stencil (int _level, char flags, Reduce reductions,
				   int _parallel, External * _externals,
				   const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_HALO,
			   _parallel, _externals, _kernel) {
    _region.level = _level;
    {...}
  }
}

macro2 foreach_refined_level_stencil (int _level, char flags, Reduce reductions,
				      int _parallel, External * _externals,
				      const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_REFINED,
			   _parallel, _externals, _kernel) {
    _region.level = _level;
    {...}
  }
}

macro2 foreach_to_coarsen_stencil (char flags, Reduce reductions,
				   int _parallel, External * _externals,
				   const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_TO_COARSEN,
			   _parallel, _externals, _kernel)
    {...}
}

macro2 foreach_boundary_level_stencil (int _level, char flags, Reduce reductions,
				       int _parallel, External * _externals,
				       const char * _kernel)
{
  foreach_stencil_generic (flags, reductions, TREE_GHOSTS,
			   _parallel, _externals, _kernel) {
    _region.level = _level;
    {...}
  }
}

/**
## Copies of the fields

Only of the ids in use. Their number is known by the card: the lists on the CPU
are not made when no loop needs them. The copies of the root, on periodic axes, are not used on
the CPU: they get its values before they go to the card. */

static void field_to_cpu (scalar s)
{
  for (int b = 0; b < max(s.block, 1); b++)
    card_download (_fields + (s.i + b)*_size, s.i + b,
		   min (_size, (size_t) card_links()->n));
}

static void field_to_card (scalar s)
{
  for (int b = 0; b < max(s.block, 1); b++) {
    real * f = _fields + (s.i + b)*_size;
    if (_tree->periodic)
      for (int id = 0; id < TREE_NLEVEL0; id++)
	if (_cpu_original (id) >= 0)
	  f[id] = f[_cpu_original (id)];
    card_upload (s.i + b, f, card_links()->n);
  }
}

/* The mesh, and room for all the fields */
static bool _mesh_changed = true;
void mesh_has_changed (void) { _mesh_changed = true; }

static void tree_to_card (void)
{
  if (_mesh_changed) {
    card_mesh (_tree);
    _mesh_changed = false;
  }
  card_fields (datasize/sizeof(real), _size);
}

typedef enum { GPU_READ, GPU_WRITE } SyncMode;

/* Copies the fields of the list which are used by a loop, if the other side is newer */
static void sync_fields (scalar * list, SyncMode mode)
{
  if (_card_ready)
    for (scalar s in list)
      if (s.stencil.io & (s_input|s_output)) {
	if (mode == GPU_WRITE && s.gpu.stored > 0)
	  field_to_card (s), s.gpu.stored = 0;
	else if (mode == GPU_READ && s.gpu.stored < 0)
	  field_to_cpu (s), s.gpu.stored = 0;
      }
}

/* The same name as in grid/gpu/grid.h, for dump(): it copies the fields which it writes
   in the file, then goes through the tree. This foreach_cell() only reads these fields.
   So the others are not copied, and all of them stay valid on the card */
static bool _next_only_reads = false;

static void gpu_cpu_sync (scalar * list, SyncMode mode, const char * fname,
			  int line)
{
  sync_fields (list, mode);
  const char * name = strrchr (fname, '/');
  _next_only_reads = mode == GPU_READ && !strcmp (name ? name + 1 : fname, "output.h");
}

/* For the functions of the card which are not loops, as in poisson-mixed.h. Their
   results are fields with s.gpu.stored = -1 */
#define TREE_CARD 1
static void fields_on_card (scalar * list)
{
  tree_to_card();
  for (scalar s in list)
    if (!is_constant(s) && s.gpu.stored > 0)
      field_to_card (s), s.gpu.stored = 0;
}

/* Before the traversals of the tree, which can do anything, but for the one of dump() */
void tree_on_cpu (void)
{
  bool only_reads = _next_only_reads;
  _next_only_reads = false;
  update_cells();
  if (!_card_ready || only_reads)
    return;
  for (scalar s in baseblock) {
    if (s.gpu.stored < 0)
      field_to_cpu (s);
    s.gpu.stored = 1;
  }
}

/**
## Replacements for the functions of the grid */

void realloc_scalar_cpu (int size) { realloc_scalar (size); }
void reset_cpu (void * alist, double val) { reset (alist, val); }
void init_grid_cpu (int n) { init_grid (n); }
void free_grid_cpu (void) { free_grid(); }

void realloc_scalar_gpu (int size)
{
  realloc_scalar_cpu (size);
  if (_card_ready && !_mesh_changed)
    card_fields (datasize/sizeof(real), _size);
}
#define realloc_scalar(size) realloc_scalar_gpu (size)

void reset_gpu (void * alist, double val)
{
  if (!_card_ready || _mesh_changed) {
    reset_cpu (alist, val);
    for (scalar s in (scalar *) alist)
      if (!is_constant(s))
	s.gpu.stored = 1;
  }
  else
    for (scalar s in (scalar *) alist)
      if (!is_constant(s)) {
	for (int b = 0; b < max(s.block, 1); b++)
	  card_fill (s.i + b, val);
	s.gpu.stored = -1;
      }
}
#define reset(...) reset_gpu (__VA_ARGS__)

static void free_kernels (void);

void free_grid_gpu (void)
{
  if (!grid)
    return;
  card_free_mesh();
  _mesh_changed = true;
  free_grid_cpu();
}
#undef free_grid
#define free_grid() free_grid_gpu()

void init_grid_gpu (int n)
{
  free_grid_gpu();
  init_grid_cpu (n);
  disable_fpe (FE_DIVBYZERO|FE_INVALID);
  if (!_card_ready) {
    free_solver_func_add (free_kernels);
    _card_ready = true;
  }
  for (scalar s in baseblock)
    s.gpu.stored = 1;
}
#define init_grid(n) init_grid_gpu(n)
