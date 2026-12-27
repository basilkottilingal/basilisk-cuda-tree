/**
# Does the order of the ids matter?

The same mesh with its families numbered in several ways, and the time of the
kernels for each. The mesh is refined around a sphere, which moves for a while
so that the ids are first those of a real run.

usage: bench-ids DEPTH RADIUS STEPS     (the size of the box is 8)

With STEPS < 0 the ids become older for - STEPS steps, and are compared with
new ones on the way: "aged" and "new". The cost of gpu_renumber() comes last.

In a temporary folder, with D the folder of tree.c:

  gcc -std=c99 -O2 -fopenmp -Ddimension=3 -c $D/{nano-vdb,family-pool,tree}.c
  nvcc -arch=sm_86 -O2 -Ddimension=3 -I$D $D/test/bench-ids.cu *.o -lgomp \
    -o bench-ids

A column is the time in ms, and how much slower than z-order by level.

The last ones are the edge cut: how many of the neighbours of the leaves are in
another block of ids, for blocks of 8, 512, 32768 and 524288 ids, in %. With
double precision the last one is 4 MB, about the size of the L2 cache. */

#include <algorithm>
#include <random>
#include "tree-gpu.cu"
#include "renumber.cuh"

static const double L0 = 8.;

/* 1 inside the sphere, 0 outside, on the leaves */
struct Sphere {
  Real * s; Real x0, radius, width;
  __device__ void operator() (const Point & p) const
  {
    Real r = 0;
    for (int d = 0; d < dimension; d++) {
      Real x = - Real (L0)/2 + (p.index (d) - GHOSTS + Real (0.5))*p.Delta;
      if (d == 0)
        x -= x0;
      r += x*x;
    }
    s [p.id] = (1 - tanh ((sqrt (r) - radius)/width))/2;
  }
};

/**
## Renumbering

to [id] is the new id of cell id. The lists keep their order: they are sorted
again afterwards by gpu_update_lists(), or not. */

typedef std::vector<int> Ids;

template <typename T> static T * permute (const T * a, const Ids & to, int max)
{
  T * b = (T *) calloc (max, sizeof (T));
  for (size_t i = 0; i < to.size (); i++)
    b [to [i]] = a [i];
  return b;
}

static int * permute_ids (const int * a, const Ids & to, int max)
{
  int * b = permute (a, to, max);
  for (int i = 0; i < max; i++)
    if (b [i] >= 0)
      b [i] = to [b [i]];
  return b;
}

static int * map_list (const int * a, const Ids & to, int n)
{
  int * b = (int *) malloc ((n + 1)*sizeof (int));
  for (int i = 0; i < n; i++)
    b [i] = to [a [i]];
  return b;
}

/* siblings: they are still together */
static TreeLinks renumber (const TreeLinks * h, const Ids & to, bool siblings)
{
  TreeLinks g = *h;
  int nroot = h->start [1], nf = (h->n - nroot)/TREE_NCHILDREN;
  g.max = h->n;
  g.flags = permute (h->flags, to, h->n);
  g.level = permute (h->level, to, h->n);
  g.parent = permute_ids (h->parent, to, h->n);
  g.child = permute_ids (h->child, to, h->n);
  for (int i = 0; i < dimension; i++) {
    g.x [i] = permute (h->x [i], to, h->n);
    g.faces [i] = map_list (h->faces [i], to, h->nfaces [i]);
  }
  for (int i = 0; i < 2*dimension; i++)
    g.nbr [i] = permute_ids (h->nbr [i], to, h->n);
  for (int i = 0; i < TREE_NGROUPS; i++) {
    g.group [i] = (int *) calloc (nf + 1, sizeof (int));
    for (int f = 0; f < nf && siblings; f++) {
      int first = h->group [i][f];
      g.group [i][(to [nroot + f*TREE_NCHILDREN] - nroot)/TREE_NCHILDREN] =
        first < 0 ? -1 : to [first];
    }
  }
  g.leaves = map_list (h->leaves, to, h->nleaves);
  g.active = map_list (h->active, to, h->nactive);
  for (int k = 0; k < TREE_NEDGES; k++) {
    HyperEdges & a = g.edges [k];
    a.target = map_list (h->edges [k].target, to, a.n);
    a.max = a.n;
    for (int w = 0; w < a.width; w++)
      a.source [w] = map_list (h->edges [k].source [w], to, a.n);
  }
  g.halo = g.edges [TREE_PROLONGATION].target;
  return g;
}

static void free_links (TreeLinks * g)
{
  free (g->flags), free (g->level), free (g->parent), free (g->child);
  free (g->leaves), free (g->active);
  for (int i = 0; i < dimension; i++)
    free (g->x [i]), free (g->faces [i]);
  for (int i = 0; i < 2*dimension; i++)
    free (g->nbr [i]);
  for (int i = 0; i < TREE_NGROUPS; i++)
    free (g->group [i]);
  for (int k = 0; k < TREE_NEDGES; k++) {
    free (g->edges [k].target);
    for (int w = 0; w < g->edges [k].width; w++)
      free (g->edges [k].source [w]);
  }
}

/* new ids from a list of families, given by their first cell. The families
   which are not in use come last */
static Ids from_families (const TreeLinks * h, const Ids & families)
{
  int nroot = h->start [1], next = nroot;
  Ids to (h->n, -1);
  for (int i = 0; i < nroot; i++)
    to [i] = i;
  for (int first : families)
    for (int c = 0; c < TREE_NCHILDREN; c++)
      to [first + c] = next++;
  for (int & i : to)
    if (i < 0)
      i = next++;
  return to;
}

/* parents before children, one level after the other, or not */
static Ids zorder (const TreeLinks * h, bool bylevel)
{
  Ids list, stack;
  for (int i = bylevel ? 0 : h->start [1] - 1;
       bylevel ? i < h->start [1] : i >= 0; i += bylevel ? 1 : -1)
    if (h->child [i] >= 0)
      (bylevel ? list : stack).push_back (h->child [i]);
  if (bylevel)
    for (size_t i = 0; i < list.size (); i++)
      for (int c = 0; c < TREE_NCHILDREN; c++) {
        if (h->child [list [i] + c] >= 0)
          list.push_back (h->child [list [i] + c]);
      }
  else
    while (!stack.empty ()) {
      int first = stack.back ();
      stack.pop_back ();
      list.push_back (first);
      for (int c = TREE_NCHILDREN - 1; c >= 0; c--)
        if (h->child [first + c] >= 0)
          stack.push_back (h->child [first + c]);
    }
  return list;
}

/**
## Timing */

enum { LAPLACIAN, FLUX, BOUNDARY, POISSON, NKERNEL };

template <class F> static double best_time (F f, int repeat)
{
  double best = 1e30;
  for (int i = 0; i < 6; i++) {
    AdaptTimer timer (true);
    double ms = 0;
    for (int j = 0; j < repeat; j++)
      f ();
    timer.step (&ms);
    best = std::min (best, ms/repeat);
  }
  return best;
}

/* the edge cut in %, for blocks of size ids */
static double edge_cut (const TreeLinks * d, int size)
{
  Ids leaves (d->nleaves), nbr (d->n);
  CUDA (cudaMemcpy (leaves.data (), d->leaves, d->nleaves*sizeof (int),
                    cudaMemcpyDeviceToHost));
  long cut = 0, total = 0;
  for (int i = 0; i < 2*dimension; i++) {
    CUDA (cudaMemcpy (nbr.data (), d->nbr [i], d->n*sizeof (int),
                      cudaMemcpyDeviceToHost));
    for (int id : leaves)
      if (nbr [id] >= d->start [1] && id >= d->start [1]) {
        total++;
        cut += (nbr [id] - d->start [1])/size != (id - d->start [1])/size;
      }
  }
  return 100.*cut/total;
}

static double reference [NKERNEL];

static void measure (const char * name, const TreeLinks * h, const Ids & to,
                     bool siblings, bool sort, Sphere sphere)
{
  TreeLinks g = renumber (h, to, siblings), d = {};
  gpu_links_upload (&d, &g);
  free_links (&g);
  if (sort && siblings)
    gpu_update_lists (&d);
  TreeField a = tree_field_new (&d), b = tree_field_new (&d);
  TreeField r = tree_field_new (&d);
  for (int i = 0; i < 2*dimension; i++)
    b.bc [i] = tree_dirichlet (0);
  sphere.s = a.s;
  foreach_leaf (&d, L0, sphere);
  double t [NKERNEL] = {0};
  int repeat = std::max (2, (int) (4e7/d.n));
  if (siblings)
    gpu_boundary (&d, a.s, a.bc, L0);
  t [LAPLACIAN] = best_time ([&] { gpu_laplacian (&d, a.s, b.s, L0); }, repeat);
  int iterations = 0;
  if (siblings) {
    FaceField f = gpu_face_new (d.max);
    t [FLUX] = best_time ([&] {
        gpu_face_gradient (&d, a.s, f, L0);
        gpu_flux_matching (&d, f);
        gpu_divergence (&d, f, b.s, L0);
      }, repeat);
    gpu_face_free (&f);
    t [BOUNDARY] = best_time ([&] { gpu_boundary (&d, a.s, a.bc, L0); },
                              repeat);
    t [POISSON] = best_time ([&] {
        CUDA (cudaMemset (r.s, 0, d.n*sizeof (Real)));
        iterations = gpu_poisson (&d, r.s, b.s, b.bc, 0., 1e-3, 4, L0).i;
      }, 1);
  }
  printf ("  %-30s", name);
  for (int k = 0; k < NKERNEL; k++) {
    if (!reference [k])
      reference [k] = t [k];
    if (t [k])
      printf (" %9.3f x%.2f", t [k], t [k]/reference [k]);
    else
      printf (" %9s      ", "-");
  }
  for (int size : {8, 512, 32768, 524288})
    printf (" %5.1f", edge_cut (&d, size));
  printf ("  %d\n", iterations);
  fflush (stdout);
  tree_field_free (&a), tree_field_free (&b), tree_field_free (&r);
  gpu_links_free (&d);
}

int main (int argc, char * argv [])
{
  int depth = argc > 1 ? atoi (argv [1]) : 7;
  double radius = argc > 2 ? atof (argv [2]) : 2.;
  int steps = argc > 3 ? atoi (argv [3]) : 40;
  bool ageing = steps < 0;
  steps = abs (steps);
  double Delta = L0/(1 << depth), x0 = 0, tolerance = 1e-2;
  Tree * t = tree_new (3, 0);
  TreeLinks d = {};
  gpu_links_upload (&d, &t->links);
  TreeField a = tree_field_new (&d);
  Sphere sphere = { a.s, 0, Real (radius), 0 };
  auto adapt = [&] (int maxlevel) {
    /* wide enough to be seen by the coarse meshes */
    sphere.s = a.s, sphere.x0 = x0, sphere.width = 2*L0/(1 << maxlevel);
    foreach_leaf (&d, L0, sphere);
    adapt_wavelet (t, &d, {&a}, {tolerance}, maxlevel, 1, {&a}, L0);
  };
  for (int l = 4; l <= depth; l++)
    for (int i = 0; i < 3; i++)
      adapt (l);
  /* back and forth, by at most 100 cells */
  int cells = 0;
  for (int i = 0, dir = 1; i < steps; i++) {
    if (abs (i % 200 - 100) == 100 && i)
      dir = 1;
    if (i % 200 == 100)
      dir = -1;
    cells += dir, x0 = cells*Delta;
    adapt (depth);
    if (ageing && (i == 1 || i == 4 || i == 9 || i == 19 || i == 39 ||
                   i == 79 || i == 159 || i == 319 || i == steps - 1)) {
      tree_update (t);
      const TreeLinks * h = &t->links;
      Ids same (h->n);
      for (int id = 0; id < h->n; id++)
        same [id] = id;
      Sphere now = sphere;
      now.x0 = x0, now.width = 2*Delta;
      char name [40];
      memset (reference, 0, sizeof (reference));
      snprintf (name, sizeof (name), "%d steps: new", i + 1);
      measure (name, h, from_families (h, zorder (h, true)), true, true, now);
      snprintf (name, sizeof (name), "%d steps: aged", i + 1);
      measure (name, h, same, true, true, now);
    }
  }
  sphere.x0 = x0, sphere.width = 2*Delta;
  if (ageing) {
    /* the ids are old only the first time, so this is done once. The memory of
       the CPU is touched before, as in a long run */
    TreeField b = tree_field_new (&d), e = b;
    e.s = gpu_field_new (d.max);
    RenumberTimes r = {};
    AdaptTimer total (true);
    double ms = 0, again = 0;
    gpu_renumber (t, &d, {&a}, &r);
    total.step (&ms);
    printf ("  gpu_renumber, one field: %.1f ms: order %.1f, links %.1f, field "
            "%.2f, CPU %.1f, lists %.1f\n", ms, r.order, r.links, r.fields,
            r.cpu, r.lists);
    adapt (depth);
    tree_update (t);
    AdaptTimer timer (true);
    gpu_renumber (t, &d, {&a});
    timer.step (&again);
    ms = 0;
    AdaptTimer three (true);
    gpu_renumber (t, &d, {&a, &b, &e});
    three.step (&ms);
    printf ("  without waiting after each step: %.1f ms, with 3 fields "
            "%.1f ms\n", again, ms);
    tree_field_free (&b), tree_field_free (&e), tree_field_free (&a);
    gpu_links_free (&d);
    adapt_free ();
    tree_free (t);
    return 0;
  }
  tree_field_free (&a);
  gpu_links_free (&d);
  adapt_free ();
  tree_update (t);
  const TreeLinks * h = &t->links;
  printf ("depth %d, radius %g: %d leaves, %.1f million ids (%.0f MB for a "
          "field), %.0f%% in use\n", depth, radius, h->nleaves, h->n/1e6,
          h->n*sizeof (Real)/1e6,
          100.*family_used (t->pool)/family_end (t->pool));
  printf ("  %-30s %15s %15s %15s %15s  edge cut, %%\n", "", "laplacian", "flux",
          "boundary", "poisson");

  std::mt19937 random (1);
  Ids families = zorder (h, true), same (h->n), cells_only (h->n);
  Ids mixed = families;
  for (int i = 0; i < h->n; i++)
    same [i] = cells_only [i] = i;
  std::shuffle (mixed.begin (), mixed.end (), random);
  std::shuffle (cells_only.begin () + t->nroot, cells_only.end (), random);

  Ids bylevel = from_families (h, families);
  char name [40];
  snprintf (name, sizeof (name), "as they are, after %d steps", steps);
  measure ("z-order, by level", h, bylevel, true, true, sphere);
  measure ("z-order, all levels", h, from_families (h, zorder (h, false)),
           true, true, sphere);
  measure (name, h, same, true, true, sphere);
  measure ("random families", h, from_families (h, mixed), true, true, sphere);

  /* The lists of a mesh in z-order, then random ids: so the threads which are
     together are close in space, but not their ids */
  TreeLinks z = renumber (h, bylevel, true), dz = {};
  gpu_links_upload (&dz, &z);
  gpu_update_lists (&dz);
  auto download = [] (int * to, const int * from, int n) {
    CUDA (cudaMemcpy (to, from, n*sizeof (int), cudaMemcpyDeviceToHost));
  };
  download (z.leaves, dz.leaves, z.nleaves);
  download (z.active, dz.active, z.nactive);
  for (int i = 0; i < dimension; i++)
    download (z.faces [i], dz.faces [i], z.nfaces [i]);
  for (int k = 0; k < TREE_NEDGES; k++) {
    download (z.edges [k].target, dz.edges [k].target, z.edges [k].n);
    for (int w = 0; w < z.edges [k].width; w++)
      download (z.edges [k].source [w], dz.edges [k].source [w],
                z.edges [k].n);
    if (z.edges [k].side) {
      z.edges [k].side = (uint8_t *) malloc (z.edges [k].n + 1);
      CUDA (cudaMemcpy (z.edges [k].side, dz.edges [k].side, z.edges [k].n,
                        cudaMemcpyDeviceToHost));
    }
  }
  gpu_links_free (&dz);
  Ids mix (z.n);
  for (int i = 0; i < z.n; i++)
    mix [i] = i;
  {
    Ids first;
    for (int id = t->nroot; id < z.n; id += TREE_NCHILDREN)
      first.push_back (id);
    std::shuffle (first.begin (), first.end (), random);
    mix = from_families (&z, first);
  }
  measure ("random families, z-order lists", &z, mix, true, false, sphere);
  measure ("random cells (not possible)", h, cells_only, false, false, sphere);
  links_free ();
  tree_free (t);
  return 0;
}
