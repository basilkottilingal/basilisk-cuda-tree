/* See test-adapt.h */
#include "tree-gpu.cu"
#include "renumber.cuh"
#include "test-adapt.h"

struct Card {
  Tree * t;
  TreeLinks d;
  std::vector<TreeField> f;
  double L0;
};

void * our_card (void * our, int nfield, double L0)
{
  Card * c = new Card ();
  c->t = (Tree *) our;
  c->L0 = L0;
  gpu_links_upload (&c->d, &c->t->links);
  for (int i = 0; i < nfield; i++)
    c->f.push_back (tree_field_new (&c->d));
  return c;
}

void our_card_free (void * card)
{
  Card * c = (Card *) card;
  for (TreeField & f : c->f)
    tree_field_free (&f);
  gpu_links_free (&c->d);
  adapt_free ();
  delete c;
}

void our_bc (void * card, int field, const TreeBC * bc)
{
  memcpy (((Card *) card)->f [field].bc, bc, 2*dimension*sizeof (TreeBC));
}

void our_set (void * card, int field, const Real * values)
{
  Card * c = (Card *) card;
  gpu_field_upload (c->f [field].s, values, c->d.n);
}

void our_get_field (void * card, int field, Real * values)
{
  Card * c = (Card *) card;
  gpu_field_download (values, c->f [field].s, c->d.n);
}

void our_adapt (void * card, int nslist, const double * max, int maxlevel,
                int minlevel, int * n, double * ms)
{
  Card * c = (Card *) card;
  TreeFields slist, list;
  for (TreeField & f : c->f) {
    if ((int) slist.size () < nslist)
      slist.push_back (&f);
    list.push_back (&f);
  }
  AdaptTimes times = {};
  AdaptStats st = adapt_wavelet (c->t, &c->d, slist,
                                 std::vector<double> (max, max + nslist),
                                 maxlevel, minlevel, list, c->L0,
                                 ms ? &times : NULL);
  n [0] = st.nf, n [1] = st.nc;
  if (ms)
    memcpy (ms, &times, sizeof (times));
}

/* The same values for the ids in use? The others are never read, and can be
   different. nchildren: cells for one value */
template <typename T> static int used_differ (const Card * c, const char * name,
                                              const T * d, const T * h,
                                              int nchildren)
{
  int nroot = c->t->nroot, n = c->d.n, bad = 0;
  if (nchildren > 1)
    n = (n - nroot)/nchildren;
  std::vector<T> a (n + 1);
  CUDA (cudaMemcpy (a.data (), d, n*sizeof (T), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; i++) {
    int id = nchildren > 1 ? nroot + i*nchildren : i;
    bad += c->t->links.flags [id] && a [i] != h [i];
  }
  if (bad)
    printf ("  %s: %d values are not those of the CPU\n", name, bad);
  return bad;
}

/* The links and lists which were found by the card, against those of
   tree_update(). The lists must be in the same order. */
int our_links_differ (void * card)
{
  Card * c = (Card *) card;
  TreeLinks * d = &c->d;
  tree_update (c->t);
  const TreeLinks * h = &c->t->links;
  if (d->n != h->n || d->nleaves != h->nleaves || d->nactive != h->nactive ||
      d->nhalo != h->nhalo ||
      memcmp (d->start, h->start, sizeof (h->start)) ||
      memcmp (d->leafstart, h->leafstart, sizeof (h->leafstart)) ||
      memcmp (d->activestart, h->activestart, sizeof (h->activestart)) ||
      memcmp (d->halostart, h->halostart, sizeof (h->halostart))) {
    printf ("  the lists do not have the same length\n");
    return 1;
  }
  /* the flags also for the ids which are not in use: zero */
  int bad = differ (d->flags, h->flags, h->n);
  bad += used_differ (c, "level", d->level, h->level, 1);
  bad += used_differ (c, "parent", d->parent, h->parent, 1);
  bad += used_differ (c, "child", d->child, h->child, 1);
  for (int i = 0; i < dimension; i++)
    bad += used_differ (c, "x", d->x [i], h->x [i], 1);
  for (int i = 0; i < 2*dimension; i++)
    bad += used_differ (c, "nbr", d->nbr [i], h->nbr [i], 1);
  for (int i = 0; i < TREE_NGROUPS; i++)
    bad += used_differ (c, "group", d->group [i], h->group [i],
                        TREE_NCHILDREN);
  bad += differ (d->leaves, h->leaves, h->nleaves);
  bad += differ (d->active, h->active, h->nactive);
  bad += differ (d->halo, h->halo, h->nhalo);
  for (int i = 0; i < dimension; i++)
    bad += d->nfaces [i] != h->nfaces [i] ||
      differ (d->faces [i], h->faces [i], h->nfaces [i]);
  for (int i = 0; i < TREE_NEDGES; i++)
    bad += edges_differ (&d->edges [i], &h->edges [i]);
  return bad;
}

/* many random changes at once, which adapt_wavelet() never does: several
   levels, cells which come and go. If n is zero everything is coarsened: only
   one cell is left. Returns the number of families changed */
int our_random_changes (void * card, int n, int maxlevel)
{
  Card * c = (Card *) card;
  Tree * t = c->t;
  static unsigned long long seed = 1;
  for (int i = 0; i < n; i++) {
    int id = t->root, coarsen = seed >> 40 & 1;
    for (;;) {
      seed = seed*6364136223846793005ULL + 1442695040888963407ULL;
      if (!tree_is_refined (t->links.flags [id]))
        break;
      int next = t->links.child [id] + (seed >> 33) % TREE_NCHILDREN;
      if (coarsen && !tree_is_refined (t->links.flags [next]))
        break;
      id = next;
    }
    if (coarsen)
      tree_coarsen (t, id);
    else if (t->links.level [id] < maxlevel)
      tree_refine (t, id);
  }
  if (n == 0)
    for (int l = TREE_MAX_DEPTH; l >= 0; l--)
      for (int id = 0; id < c->d.n; id++)
        if (t->links.flags [id] && t->links.level [id] == l)
          tree_coarsen (t, id);
  int changed = tree_changes (t, NULL, NULL);
  gpu_update_links (&c->d, t);
  gpu_update_lists (&c->d);
  tree_commit (t);
  for (TreeField & f : c->f)
    tree_field_resize (&c->d, &f);
  return changed;
}

int our_renumber (void * card)
{
  Card * c = (Card *) card;
  Tree * t = c->t;
  int n = family_used (t->pool), nroot = t->nroot, bad = 0;
  std::vector<int> order (n + 1);
  if (tree_order (t, order.data ()) != n)
    return 1;
  std::vector<std::vector<Real>> old;
  TreeFields list;
  for (TreeField & f : c->f) {
    old.emplace_back (c->d.n);
    gpu_field_download (old.back ().data (), f.s, c->d.n);
    list.push_back (&f);
  }
  gpu_renumber (t, &c->d, list);
  bad += family_added (t->pool, NULL) || family_end (t->pool) != n || c->d.n != nroot + n*TREE_NCHILDREN;
  for (size_t i = 0; i < old.size (); i++) {
    std::vector<Real> s (c->d.n);
    gpu_field_download (s.data (), c->f [i].s, c->d.n);
    for (int id = 0; id < c->d.n; id++) {
      int f = (id - nroot)/TREE_NCHILDREN;
      Real a = old [i][id < nroot ? id : id + (order [f] - f)*TREE_NCHILDREN];
      bad += memcmp (&a, &s [id], sizeof (Real)) != 0;
    }
  }
  return bad;
}

/* 1 inside a sphere, 0 outside, on the leaves */
struct Front {
  Real * s; Real origin, x0, radius, width;
  __device__ void operator() (const Point & p) const
  {
    Real r = 0;
    for (int d = 0; d < dimension; d++) {
      Real x = origin + (p.index (d) - GHOSTS + Real (0.5))*p.Delta;
      if (d == 0)
        x -= x0;
      r += x*x;
    }
    s [p.id] = (1 - tanh ((sqrt (r) - radius)/width))/2;
  }
};

void our_front (void * card, int field, double x0, double radius, double width)
{
  Card * c = (Card *) card;
  Front front = { c->f [field].s, Real (- c->L0/2), Real (x0), Real (radius),
                  Real (width) };
  foreach_leaf (&c->d, c->L0, front);
}

double our_laplacian_time (void * card)
{
  Card * c = (Card *) card;
  TreeField lap = tree_field_new (&c->d);
  double best = 1e30;
  for (int i = 0; i < 10; i++) {
    AdaptTimer timer (true);
    double ms = 0;
    for (int j = 0; j < 20; j++)
      gpu_laplacian (&c->d, c->f [0].s, lap.s, c->L0);
    timer.step (&ms);
    best = ms/20 < best ? ms/20 : best;
  }
  tree_field_free (&lap);
  return best;
}

double our_used (const void * our)
{
  const Tree * t = (const Tree *) our;
  return family_used (t->pool)/(double) family_end (t->pool);
}
