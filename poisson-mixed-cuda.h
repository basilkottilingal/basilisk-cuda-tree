/**
# Multigrid in mixed precision

Solves the equation of [poisson-cuda.h](poisson-cuda.h), with the same steps, and with
variable coefficients. poisson-mixed.h does it for Basilisk.

  div (alpha*grad a) + lambda*a = b

but with two types of numbers:

  repeat:
    res = b - L(a)         computed in double, stored in float
    da  = one cycle        float: restriction, relaxation, prolongation
    a   = a + da           double

The types are written out, float and double, never Real: the solver is the same
with and without SINGLE_PRECISION, and a and b are always in double.

This is "iterative refinement". da only has to be roughly right: the next
residual is exact enough to see its errors, and the next cycle corrects them.
The accuracy is thus that of the residual, double, while most of the work is in
float. Float alone is not enough: L(a) subtracts values of a which are nearly
the same and divides by Delta^2, so its residual cannot go below about
6e-8*|a|/Delta^2.

Storing res in float loses nothing: it keeps 7 digits of a number which
becomes smaller and smaller, and has no large part which cancels.

The fluxes stay in double. The residual is the difference of the fluxes of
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

#ifndef _POISSON_MIXED_CUDA_H_
#define _POISSON_MIXED_CUDA_H_

#include "loops-cuda.h"
#include "faces-cuda.h"

/**
## The correction, in float

These are SetZero, Bilinear and Relax of poisson-cuda.h. PointOf<float> gives
Delta in float, so there is no operation in double. */

typedef PointOf<float> PointFloat;

/* alpha and lambda: a field, or a constant if it is NULL. T is the type of the
   calculation, not the one of the field */
template <typename T> struct Coefficients {
  const Real * falpha [dimension], * flambda;
  T calpha [dimension], clambda;
  __device__ T alpha (int d, int id) const
  { return falpha [d] ? (T) falpha [d][id] : calpha [d]; }
  __device__ T lambda (int id) const
  { return flambda ? (T) flambda [id] : clambda; }
};

template <typename T>
static Coefficients<T> coefficients (const TreePoisson * p)
{
  Coefficients<T> c;
  for (int d = 0; d < dimension; d++)
    c.falpha [d] = p->alpha [d], c.calpha [d] = (T) p->alphac [d];
  c.flambda = p->lambda, c.clambda = (T) p->lambdac;
  return c;
}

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

/* red/black, see Relax in poisson-cuda.h */
struct MixedRelax {
  float * a; const float * b; Coefficients<float> k; int parity;
  __device__ void operator() (const PointFloat & p) const
  {
    int colour = parity;
    for (int d = 0; d < dimension; d++)
      colour += p.half (d);
    if (p.level > 0 && colour % 2 == 0)
      return;
    float n = - p.Delta*p.Delta*b [p.id], c = - k.lambda (p.id)*p.Delta*p.Delta;
    for (int d = 0; d < dimension; d++) {
      int right = p.right (d);
      float al = k.alpha (d, p.id), ar = k.alpha (d, right);
      n += ar*a [right] + al*a [p.left (d)];
      c += ar + al;
    }
    a [p.id] = n/c;
  }
};

/**
## Between the two precisions

The only loops which use both types. */

/* The flux alpha*grad a along axis d, on the faces of the leaves: face_gradient()
   of faces-cuda.h in double, times the field alpha */
__global__ void mixed_flux (TreeLinks t, int d, const double * a, double * g,
                            const Real * alpha, double L0)
{
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i < t.nfaces [d]) {
    int id = t.faces [d][i], left = tree_beside (&t, id, d, 0);
    g [id] = (double) alpha [id]*
      ((a [id] - a [left])*((1 << tree_level (&t, id))/L0));
  }
}

/* All in double, then rounded once */
struct MixedResidual {
  float * res; const double * a, * b; double * g [dimension];
  Coefficients<double> k;
  __device__ void operator() (const PointOf<double> & p) const
  {
    double r = b [p.id] - k.lambda (p.id)*a [p.id];
    for (int d = 0; d < dimension; d++)
      r -= (g [d][p.right (d)] - g [d][p.id])/p.Delta;
    res [p.id] = (float) r;
  }
};

struct MixedAdd {
  double * a; const float * da;
  __device__ void operator() (const PointFloat & p) const
  {
    a [p.id] += da [p.id];
  }
};

/**
## The solver */

struct MixedSolver {
  TreePoisson p;
  TreeBC homogeneous [2*dimension];  /* bc of da: zero on the right */
  double L0;
  double * g [dimension];            /* flux of a, on the faces */
  float * res, * da;
};

static double mixed_residual (const TreeLinks * d, double * a,
                              const double * b, const MixedSolver * m)
{
  if (m->p.bc)
    boundary_all (d, a, m->p.bc, m->L0);
  else
    boundary_all (d, a, m->p.factor, m->L0);
  Coefficients<double> k = coefficients<double> (&m->p);
  /* a constant alpha is put in L0: one more product in double, on each face, makes
     this function 1.7 times slower */
  for (int i = 0; i < dimension; i++)
    if (d->nfaces [i] > 0) {
      if (m->p.alpha [i])
        mixed_flux<<<BLOCKS (d->nfaces [i]), THREADS>>>
          (*d, i, a, m->g [i], m->p.alpha [i], m->L0);
      else
        face_gradient<<<BLOCKS (d->nfaces [i]), THREADS>>>
          (*d, i, (const double *) a, m->g [i], m->L0/m->p.alphac [i]);
    }
  CUDA (cudaGetLastError());
  flux_matching_all (d, m->g);
  MixedResidual body = { m->res, a, b, {}, k };
  for (int i = 0; i < dimension; i++)
    body.g [i] = m->g [i];
  foreach_leaf<double> (d, m->L0, body);
  return reduce_max (d, m->res);
}

/* boundary_level(), with the conditions of the correction */
static void mixed_boundary (const TreeLinks * d, const MixedSolver * m, int l)
{
  if (m->p.bc)
    boundary_level (d, m->da, m->homogeneous, m->L0, l);
  else
    boundary_level (d, m->da, m->p.factor, m->L0, l);
}

static void mixed_cycle (const TreeLinks * d, double * a,
                         const MixedSolver * m, int nrelax, int minlevel,
                         int maxlevel)
{
  float * da = m->da, * res = m->res;
  Coefficients<float> k = coefficients<float> (&m->p);
  restriction_all (d, res);
  if (minlevel > maxlevel)
    minlevel = maxlevel;
  for (int l = minlevel; l <= maxlevel; l++) {
    if (l == minlevel)
      foreach_level_or_leaf<float> (d, l, m->L0, MixedSetZero { da });
    else {
      mixed_boundary (d, m, l - 1);
      foreach_level<float> (d, l, m->L0, MixedBilinear { da });
    }
    for (int i = 0; i < nrelax; i++) {
      mixed_boundary (d, m, l);
      for (int parity = 0; parity < 2; parity++)
        foreach_level_or_leaf<float> (d, l, m->L0,
                         MixedRelax { da, res, k, parity });
    }
  }
  foreach_leaf<float> (d, m->L0, MixedAdd { a, da });
}

static MixedSolver mixed_new (const TreeLinks * d, const TreePoisson * p,
                              double L0)
{
  MixedSolver m = {};
  m.p = *p, m.L0 = L0;
  for (int i = 0; p->bc && i < 2*dimension; i++)
    m.homogeneous [i] = TreeBC { p->bc [i].a, 0, 0 };
  for (int i = 0; i < dimension; i++)
    m.g [i] = zeros<double> (d->max);
  m.res = zeros<float> (d->max), m.da = zeros<float> (d->max);
  return m;
}

static void mixed_free (MixedSolver * m)
{
  for (int i = 0; i < dimension; i++)
    CUDA (cudaFree (m->g [i]));
  CUDA (cudaFree (m->res));
  CUDA (cudaFree (m->da));
}

/* The control is that of mg_solve(): same number of relaxations, same end */
TreeMgStats gpu_poisson_mixed_general (const TreeLinks * d, double * a,
                                       const double * b, const TreePoisson * p,
                                       double tolerance, int nrelax, double L0)
{
  MixedSolver m = mixed_new (d, p, L0);
  TreeMgStats s = {0};
  s.sum = reduce_sum (d, b);
  s.nrelax = nrelax > 0 ? nrelax : 4;
  double resb = s.resb = s.resa = mixed_residual (d, a, b, &m);

  for (s.i = 0;
       s.i < p->nitermax && (s.i < p->nitermin || s.resa > tolerance);
       s.i++) {
    mixed_cycle (d, a, &m, s.nrelax, p->minlevel, tree_depth (d));
    s.resa = mixed_residual (d, a, b, &m);
    if (s.resa > tolerance) {
      if (resb/s.resa < 1.2 && s.nrelax < 100)
        s.nrelax++;
      else if (resb/s.resa > 10 && s.nrelax > 2)
        s.nrelax--;
    }
    resb = s.resa;
  }
  if (!(s.resa <= tolerance))                                /* also if NaN */
    fprintf (stderr, "poisson-mixed-cuda.h: warning: convergence not reached after "
             "%d iterations\n  res: %g sum: %g nrelax: %d tolerance: %g\n",
             s.i, s.resa, s.sum, s.nrelax, tolerance);
  mixed_free (&m);
  return s;
}

/* alpha = 1 and lambda constant */
static TreePoisson mixed_constant (const TreeBC * bc, double lambda)
{
  TreePoisson p = {};
  for (int i = 0; i < dimension; i++)
    p.alphac [i] = 1;
  p.lambdac = lambda, p.bc = bc;
  p.minlevel = 1, p.nitermin = 1, p.nitermax = 100;
  return p;
}

TreeMgStats gpu_poisson_mixed (const TreeLinks * d, double * a,
                               const double * b, const TreeBC * bc,
                               double lambda, double tolerance, int nrelax,
                               double L0)
{
  TreePoisson p = mixed_constant (bc, lambda);
  return gpu_poisson_mixed_general (d, a, b, &p, tolerance, nrelax, L0);
}

#endif
