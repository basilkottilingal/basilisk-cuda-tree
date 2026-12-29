/**
# adapt_wavelet() on the card

The same as the one of Basilisk ([tree-common.h](/src/grid/tree-common.h)), but
the fields stay on the card:

  1. error    card  with the prolongation() of each field
  2. refine   CPU   the mesh only, with the 2:1 balance
              card  the links, then the new cells, with refine()
  3. coarsen  card  restriction() for these cells
              CPU   the mesh only
              card  the links and the lists
  4. boundary conditions on the new mesh, on the card

Only one decision for each cell goes to the CPU, and the changes of the mesh
come back. prolongation(), restriction() and refine() are functions of the
program: qcc makes kernels from them, as for the body of any loop.

The new cells are filled level by level, from coarse to fine. In Basilisk they are
done one after the other, but a cell is always refined after the coarser ones
around it, so the values are the same.

They are filled before anything is coarsened, as in Basilisk: a face between a
new cell and finer ones keeps its values.

restriction() is needed even after boundary(), which does nothing for the coarse
cells of a uniform mesh. A cell is only coarsened if all its children are leaves,
so these cells do not depend on each other: one loop is enough. */

/* Is there something which only Basilisk's version can do? */
static bool adapt_needs_cpu (scalar * slist, scalar * list)
{
  if (!_card_ready || on_cpu || depth() == 0)
    return true;
  for (scalar s in slist)
    if (is_constant (s) || s.face || s.block > 1)
      return true;
  for (scalar s in list)
    if (s.block > 1 || s.coarsen)      /* coarsen(): only used by distance.h */
      return true;
  return false;
}

/* The decision for each child of the refined cells of level l, from the error on
   s. This is the order of the tests of Basilisk. s changes for a moment: another
   level could read it, so there is one loop for each level */
static void adapt_error (scalar s, scalar decision, int l, bool first,
			 double emax, int maxlevel, int minlevel)
{
  foreach_coarse_level (l, nowarning) {
    double old[1 << dimension];
    int c = 0;
    foreach_child()
      old[c++] = s[];
    s.prolongation (point, s);
    c = 0;
    foreach_child() {
      double e = fabs (old[c] - s[]);
      int d = first ? 0 : (int) decision[];
      if (e > emax && l + 1 < maxlevel)
	d = 1;                                             /* CARD_REFINE */
      else if ((e <= emax/1.5 || l + 1 > maxlevel) && d != 1 && d != 3) {
	if (l + 1 >= minlevel)
	  d = 2;                                           /* CARD_TOO_FINE */
      }
      else if (d != 1)
	d = 3;                                             /* CARD_JUST_FINE */
      decision[] = d;
      s[] = old[c++];
    }
  }
}

/* A copy of s.refine. In a kernel qcc does not accept this name after a dot: it is
   also the one of a macro, refine (cond) */
attribute {
  void (* fill_children) (Point, scalar);
}

static void adapt_fill (scalar * list)
{
  for (scalar s in list)
    s.fill_children = s.refine;
  for (int l = 0; l <= TREE_MAX_DEPTH; l++)
    foreach_refined_level (l, nowarning)
      for (scalar s in list)
	s.fill_children (point, s);
}

static void adapt_restriction (scalar * list)
{
  foreach_to_coarsen (nowarning)
    for (scalar s in list)
      s.restriction (point, s);
}

/* The size of the mesh, and of the arrays of the fields */
static void adapt_grid (void)
{
  size_t size = (size_t) family_max (_tree->pool) << dimension;
  if (size > _size)
    fields_resize (datasize/sizeof(real), size);
  card_fields (datasize/sizeof(real), _size);
  _cells_dirty = true;
}

trace
astats adapt_wavelet (scalar * slist,       // list of scalars
		      double * max,         // tolerance for each scalar
		      int maxlevel,         // maximum level of refinement
		      int minlevel = 1,     // minimum level of refinement
		      scalar * list = all)  // list of fields to update
{
  if (adapt_needs_cpu (slist, list == NULL ? all : list))
    return adapt_wavelet_cpu (slist, max, maxlevel, minlevel, list);

  scalar * ilist = list;
  if (is_constant(cm)) {
    if (list == NULL || list == all)
      list = list_copy (all);
    boundary (list);
    restriction (slist);
  }
  else {
    if (list == NULL || list == all) {
      list = list_copy ({cm, fm});
      for (scalar s in all)
	list = list_add (list, s);
    }
    boundary (list);
    scalar * listr = list_concat (slist, {cm});
    restriction (listr);
    free (listr);
  }
  scalar * listc = NULL;
  for (scalar s in list)
    listc = list_add_depend (listc, s);

  astats st = {0, 0};
  if (minlevel < 1)
    minlevel = 1;
  if (maxlevel > TREE_MAX_DEPTH)
    maxlevel = TREE_MAX_DEPTH;

  scalar decision = new scalar;
  int i = 0;
  for (scalar s in slist) {
    for (int l = depth() - 1; l >= 0; l--)
      adapt_error (s, decision, l, i == 0, max[i], maxlevel, minlevel);
    i++;
  }

  /**
  All the fields go to the card: also those which are not in the list, as their
  values on the CPU are not those of the new mesh. */

  tree_to_card();
  for (scalar s in baseblock)
    if (s.gpu.stored > 0)
      field_to_card (s), s.gpu.stored = 0;

  int changes = card_decisions (_tree, decision.i, maxlevel);
  delete ({decision});

  if (changes) {
    st.nf = card_refine (_tree);
    if (st.nf) {
      adapt_grid();
      card_new_cells();
      for (scalar s in baseblock)
	s.gpu.stored = -1;
      adapt_fill (listc);
    }
    adapt_restriction (listc);
    st.nc = card_coarsen (_tree);
    _cells_dirty = true;
    const TreeLinks * d = card_links();
    grid->n = grid->tn = d->nleaves;
    grid->depth = TREE_MAX_DEPTH;
    while (grid->depth > 0 &&
	   d->activestart[grid->depth + 1] == d->activestart[grid->depth])
      grid->depth--;
    grid->maxdepth = grid->depth;
    if (st.nf || st.nc)
      mpi_boundary_update (list);
  }

  free (listc);
  if (list != ilist)
    free (list);
  return st;
}

/**
# Renumbering

New cells take the ids of deleted ones, anywhere: after many adaptations
neighbours are far apart in memory. This gives the best order again: by level,
then along a z-order curve. All the fields are moved, on the card. Any program can
call it between two loops: see [renumbering-event.h](renumbering-event.h).

Returns false if there was nothing to do. */

trace
bool gpu_renumber (void)
{
  if (!_card_ready || on_cpu || depth() == 0)
    return false;
  fields_on_card (baseblock);
  if (!card_renumber (_tree, datasize/sizeof(real)))
    return false;
  for (scalar s in baseblock)     /* the values on the CPU are in the old order */
    s.gpu.stored = -1;
  return true;
}
