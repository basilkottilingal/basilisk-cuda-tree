/**
# A sample multigrid solver on the GPU

Solves

  div (grad a) + lambda*a = b

This is [poisson.h](/src/poisson.h) of Basilisk, step by step, with alpha = 1
and lambda constant. It shows that the grid has all that the solver needs. It
is made to be thrown away: once qcc writes the kernels, poisson.h itself will
run on the CPU as it is, and its loops on the card.

* the loop bodies below are what qcc has to generate,
* mg_cycle() and mg_solve() are plain control code, and stay on the CPU,
* the rest is in loops-cuda.h, boundary-cuda.h and faces-cuda.h. */

#ifndef _POISSON_CUDA_H_
#define _POISSON_CUDA_H_

#include "loops-cuda.h"
#include "faces-cuda.h"

/**
## The bodies of the loops */

/* foreach_level_or_leaf (l) s[] = 0.; */
struct SetZero {
  Real * s;
  __device__ void operator() (const Point & p) const { s [p.id] = 0; }
};

/* foreach_level (l) s[] = bilinear (point, s); */
struct Bilinear {
  Real * s;
  __device__ void operator() (const Point & p) const
  {
    int parent = tree_parent (p.t, p.id), o [3] = {0, 0, 0};
    Real sum = 0;
    for (int w = 0; w < TREE_NCHILDREN; w++) {
      Real weight = 1;
      for (int d = 0; d < dimension; d++) {
        o [d] = w & (1 << d) ? (p.half (d) ? 1 : -1) : 0;
        weight *= w & (1 << d) ? Real (0.25) : Real (0.75);
      }
#if dimension == 1
      sum += weight*s [tree_neighbor (p.t, parent, o [0])];
#elif dimension == 2
      sum += weight*s [tree_neighbor (p.t, parent, o [0], o [1])];
#else
      sum += weight*s [tree_neighbor (p.t, parent, o [0], o [1], o [2])];
#endif
    }
    s [p.id] = sum;
  }
};

/* foreach() s[] += ds[]; */
struct Add {
  Real * s; const Real * ds;
  __device__ void operator() (const Point & p) const
  {
    s [p.id] += ds [p.id];
  }
};

/* The loop of relax(). Red/black: a cell only reads cells of the other colour,
   which nobody writes meanwhile, so the order of the threads has no effect.
   The colour is that of i + j + k: only their last bits count. */
struct Relax {
  Real * a; const Real * b; Real lambda; int parity;
  __device__ void operator() (const Point & p) const
  {
    int colour = parity;
    for (int d = 0; d < dimension; d++)
      colour += p.half (d);
    if (p.level > 0 && colour % 2 == 0)
      return;
    Real n = - p.Delta*p.Delta*b [p.id], c = - lambda*p.Delta*p.Delta;
    for (int d = 0; d < dimension; d++) {
      n += a [p.right (d)] + a [p.left (d)];
      c += 2;
    }
    a [p.id] = n/c;
  }
};

/* The second loop of residual(). g is the gradient of a, on the faces */
struct Residual {
  Real * res; const Real * a, * b; FaceField g; Real lambda;
  __device__ void operator() (const Point & p) const
  {
    Real r = b [p.id] - lambda*a [p.id];
    for (int d = 0; d < dimension; d++)
      r -= (g.x [d][p.right (d)] - g.x [d][p.id])/p.Delta;
    res [p.id] = r;
  }
};

/**
## relax() and residual() */

struct Poisson { const TreeBC * bc; double lambda, L0; FaceField g; };

static void relax (const TreeLinks * d, Real * da, const Real * res, int l,
                   void * data)
{
  Poisson * p = (Poisson *) data;
  for (int parity = 0; parity < 2; parity++)
    foreach_level_or_leaf (d, l, p->L0,
                           Relax { da, res, (Real) p->lambda, parity });
}

static double residual (const TreeLinks * d, Real * a, const Real * b,
                        Real * res, void * data)
{
  Poisson * p = (Poisson *) data;
  gpu_boundary (d, a, p->bc, p->L0);  /* these two are automatic in Basilisk */
  gpu_face_gradient (d, a, p->g, p->L0);
  gpu_flux_matching (d, p->g);
  foreach_leaf (d, p->L0, Residual { res, a, b, p->g, (Real) p->lambda });
  return reduce_max (d, res);
}

/**
## The multigrid solver

Copied from poisson.h. It knows nothing about the equation. */

typedef void   (* RelaxFunction)    (const TreeLinks *, Real * da,
                                     const Real * res, int l, void * data);
typedef double (* ResidualFunction) (const TreeLinks *, Real * a,
                                     const Real * b, Real * res, void * data);

static void mg_cycle (const TreeLinks * d, Real * a, Real * res, Real * da,
                      const TreeBC * homogeneous, RelaxFunction relax,
                      void * data, int nrelax, int minlevel, int maxlevel,
                      double L0)
{
  gpu_restriction (d, res);
  if (minlevel > maxlevel)
    minlevel = maxlevel;
  for (int l = minlevel; l <= maxlevel; l++) {
    if (l == minlevel)
      foreach_level_or_leaf (d, l, L0, SetZero { da });
    else {
      gpu_boundary_level (d, da, homogeneous, L0, l - 1);
      foreach_level (d, l, L0, Bilinear { da });
    }
    for (int i = 0; i < nrelax; i++) {
      gpu_boundary_level (d, da, homogeneous, L0, l);
      relax (d, da, res, l, data);
    }
  }
  foreach_leaf (d, L0, Add { a, da });
}

static TreeMgStats mg_solve (const TreeLinks * d, Real * a, const Real * b,
                             const TreeBC * bc, ResidualFunction residual,
                             RelaxFunction relax, void * data, int nrelax,
                             int minlevel, double tolerance, double L0)
{
  const int nitermax = 100, nitermin = 1;
  Real * da = gpu_field_new (d->max), * res = gpu_field_new (d->max);

  TreeBC homogeneous [2*dimension];
  for (int i = 0; i < 2*dimension; i++)
    homogeneous [i] = TreeBC { bc [i].a, 0, 0 };

  TreeMgStats s = {0};
  s.sum = reduce_sum (d, b);
  s.nrelax = nrelax > 0 ? nrelax : 4;
  double resb = s.resb = s.resa = residual (d, a, b, res, data);

  for (s.i = 0;
       s.i < nitermax && (s.i < nitermin || s.resa > tolerance);
       s.i++) {
    mg_cycle (d, a, res, da, homogeneous, relax, data, s.nrelax, minlevel,
              tree_depth (d), L0);
    s.resa = residual (d, a, b, res, data);
    if (s.resa > tolerance) {
      if (resb/s.resa < 1.2 && s.nrelax < 100)
        s.nrelax++;
      else if (resb/s.resa > 10 && s.nrelax > 2)
        s.nrelax--;
    }
    resb = s.resa;
  }
  if (s.resa > tolerance)
    fprintf (stderr, "poisson-cuda.h: warning: convergence not reached after %d "
             "iterations\n  res: %g sum: %g nrelax: %d tolerance: %g\n",
             s.i, s.resa, s.sum, s.nrelax, tolerance);

  gpu_field_free (da);
  gpu_field_free (res);
  return s;
}

/**
## User interface */

TreeMgStats gpu_poisson (const TreeLinks * d, Real * a, const Real * b,
                         const TreeBC * bc, double lambda, double tolerance,
                         int nrelax, double L0)
{
  Poisson p = { bc, lambda, L0, gpu_face_new (d->max) };
  TreeMgStats s = mg_solve (d, a, b, bc, residual, relax, &p, nrelax, 1,
                            tolerance, L0);
  gpu_face_free (&p.g);
  return s;
}

#endif
