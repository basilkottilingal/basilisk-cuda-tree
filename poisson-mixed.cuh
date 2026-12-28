/**
# Multigrid in mixed precision

Solves the same equation as [poisson.cuh](poisson.cuh), with the same steps

  div (grad a) + lambda*a = b

but with two types of numbers:

  repeat:
    res = b - L(a)         computed in Real (double), stored in float
    da  = one cycle        float: restriction, relaxation, prolongation
    a   = a + da           Real

This is "iterative refinement". da only has to be roughly right: the next
residual is exact enough to see its errors, and the next cycle corrects them.
The accuracy is thus that of the residual, double, while most of the work is in
float. Float alone is not enough: L(a) subtracts values of a which are nearly
the same and divides by Delta^2, so its residual cannot go below about
6e-8*|a|/Delta^2.

Storing res in float loses nothing: it keeps 7 digits of a number which
becomes smaller and smaller, and has no large part which cancels.

The fluxes stay in Real. The residual is the difference of the fluxes of
opposite faces, so these need all their digits.

## References

* D. Goeddeke, R. Strzodka, S. Turek, "Performance and accuracy of
  hardware-oriented native-, emulated- and mixed-precision solvers in FEM
  simulations", Int. J. Parallel, Emergent and Distributed Systems 22(4),
  221-256, 2007. doi:10.1080/17445760601122076. The method, for multigrid.
* D. Goeddeke, R. Strzodka, "Cyclic reduction tridiagonal solvers on GPUs
  applied to mixed-precision multigrid", IEEE Trans. Parallel and Distributed
  Systems 22(1), 22-32, 2011. All of it on the card.
* E. Carson, N. J. Higham, "Accelerating the solution of linear systems by
  iterative refinement in three precisions", SIAM J. Sci. Comput. 40(2),
  A817-A847, 2018. doi:10.1137/17M1140819. Why it converges.
* M. Kronbichler, K. Ljungkvist, "Multigrid for matrix-free high-order finite
  element computations on graphics processors", ACM Trans. Parallel Computing 6,
  2019. doi:10.1145/3322813. A cycle in float in a solver in double.
* S. F. McCormick, J. Benzaken, R. Tamstorf, "Algebraic error analysis for
  mixed-precision multigrid solvers", SIAM J. Sci. Comput. 43(5), S392-S419,
  2021. doi:10.1137/20M1348571. How precise each level has to be. */

#ifndef _POISSON_MIXED_CUH_
#define _POISSON_MIXED_CUH_

#include "loops.cuh"
#include "faces.cuh"

/**
## The correction, in float

These are SetZero, Bilinear and Relax of poisson.cuh. PointOf<float> gives
Delta in float, so there is no operation in double. */

typedef PointOf<float> PointFloat;

struct MixedSetZero {
  float * s;
  __device__ void operator() (const PointFloat & p) const { s [p.id] = 0; }
};

struct MixedBilinear {
  float * s;
  __device__ void operator() (const PointFloat & p) const
  {
    int parent = tree_parent (p.t, p.id), o [3] = {0, 0, 0};
    float sum = 0;
    for (int w = 0; w < TREE_NCHILDREN; w++) {
      float weight = 1;
      for (int d = 0; d < dimension; d++) {
        o [d] = w & (1 << d) ? (p.half (d) ? 1 : -1) : 0;
        weight *= w & (1 << d) ? 0.25f : 0.75f;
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

/* red/black, see Relax in poisson.cuh */
struct MixedRelax {
  float * a; const float * b; float lambda; int parity;
  __device__ void operator() (const PointFloat & p) const
  {
    int colour = parity;
    for (int d = 0; d < dimension; d++)
      colour += p.half (d);
    if (p.level > 0 && colour % 2 == 0)
      return;
    float n = - p.Delta*p.Delta*b [p.id], c = - lambda*p.Delta*p.Delta;
    for (int d = 0; d < dimension; d++) {
      n += a [p.right (d)] + a [p.left (d)];
      c += 2;
    }
    a [p.id] = n/c;
  }
};

/**
## Between the two precisions

The only two loops which use both types. */

/* All in Real, then rounded once */
struct MixedResidual {
  float * res; const Real * a, * b; FaceField g; Real lambda;
  __device__ void operator() (const Point & p) const
  {
    Real r = b [p.id] - lambda*a [p.id];
    for (int d = 0; d < dimension; d++)
      r -= (g.x [d][p.right (d)] - g.x [d][p.id])/p.Delta;
    res [p.id] = (float) r;
  }
};

struct MixedAdd {
  Real * a; const float * da;
  __device__ void operator() (const PointFloat & p) const
  {
    a [p.id] += da [p.id];
  }
};

/**
## The solver */

struct MixedSolver {
  const TreeBC * bc;                 /* of a */
  TreeBC homogeneous [2*dimension];  /* of da: the same, with zero on the right */
  double lambda, L0;
  FaceField g;                       /* Real: gradient of a */
  float * res, * da;
};

static double mixed_residual (const TreeLinks * d, Real * a, const Real * b,
                              const MixedSolver * m)
{
  gpu_boundary (d, a, m->bc, m->L0);
  gpu_face_gradient (d, a, m->g, m->L0);
  gpu_flux_matching (d, m->g);
  foreach_leaf (d, m->L0,
                MixedResidual { m->res, a, b, m->g, (Real) m->lambda });
  return reduce_max (d, m->res);
}

static void mixed_cycle (const TreeLinks * d, Real * a, const MixedSolver * m,
                         int nrelax, int minlevel, int maxlevel)
{
  float * da = m->da, * res = m->res;
  restriction_all (d, res);
  if (minlevel > maxlevel)
    minlevel = maxlevel;
  for (int l = minlevel; l <= maxlevel; l++) {
    if (l == minlevel)
      foreach_level_or_leaf<float> (d, l, m->L0, MixedSetZero { da });
    else {
      boundary_level (d, da, m->homogeneous, m->L0, l - 1);
      foreach_level<float> (d, l, m->L0, MixedBilinear { da });
    }
    for (int i = 0; i < nrelax; i++) {
      boundary_level (d, da, m->homogeneous, m->L0, l);
      for (int parity = 0; parity < 2; parity++)
        foreach_level_or_leaf<float> (d, l, m->L0,
                         MixedRelax { da, res, (float) m->lambda, parity });
    }
  }
  foreach_leaf<float> (d, m->L0, MixedAdd { a, da });
}

static MixedSolver mixed_new (const TreeLinks * d, const TreeBC * bc,
                              double lambda, double L0)
{
  MixedSolver m = {};
  m.bc = bc, m.lambda = lambda, m.L0 = L0;
  for (int i = 0; i < 2*dimension; i++)
    m.homogeneous [i] = TreeBC { bc [i].a, 0, 0 };
  m.g = gpu_face_new (d->max);
  for (float ** f : { &m.res, &m.da }) {
    renew (f, d->max);
    CUDA (cudaMemset (*f, 0, d->max*sizeof (float)));
  }
  return m;
}

static void mixed_free (MixedSolver * m)
{
  gpu_face_free (&m->g);
  CUDA (cudaFree (m->res));
  CUDA (cudaFree (m->da));
}

/* The control is that of mg_solve(): same number of relaxations, same end */
TreeMgStats gpu_poisson_mixed (const TreeLinks * d, Real * a, const Real * b,
                               const TreeBC * bc, double lambda,
                               double tolerance, int nrelax, double L0)
{
  const int nitermax = 100, nitermin = 1, minlevel = 1;
  MixedSolver m = mixed_new (d, bc, lambda, L0);
  TreeMgStats s = {0};
  s.sum = reduce_sum (d, b);
  s.nrelax = nrelax > 0 ? nrelax : 4;
  double resb = s.resb = s.resa = mixed_residual (d, a, b, &m);

  for (s.i = 0;
       s.i < nitermax && (s.i < nitermin || s.resa > tolerance);
       s.i++) {
    mixed_cycle (d, a, &m, s.nrelax, minlevel, tree_depth (d));
    s.resa = mixed_residual (d, a, b, &m);
    if (s.resa > tolerance) {
      if (resb/s.resa < 1.2 && s.nrelax < 100)
        s.nrelax++;
      else if (resb/s.resa > 10 && s.nrelax > 2)
        s.nrelax--;
    }
    resb = s.resa;
  }
  if (s.resa > tolerance)
    fprintf (stderr, "poisson-mixed.cuh: warning: convergence not reached after "
             "%d iterations\n  res: %g sum: %g nrelax: %d tolerance: %g\n",
             s.i, s.resa, s.sum, s.nrelax, tolerance);
  mixed_free (&m);
  return s;
}

#endif
