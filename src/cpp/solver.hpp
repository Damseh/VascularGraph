// Solver for one contraction step. Every step solves a least-squares system for x, y and z together:
//   min  | pd*(D/S - I) X |^2 + | pm*(R/M - I) X |^2 + | sp*(X - X0) |^2
// D/S averages the neighbours weighted by link length, R/M averages them weighted by radius, and
// sp (the speed term) holds a node near its present position X0.
//
// Method: conjugate gradients on the normal equations with a diagonal preconditioner, in single precision,
// solving for the displacement X - X0. That is exact, because both averaging terms ignore a common shift;
// it starts from a good guess and keeps the numbers small, which is what makes single precision safe.
// Stop rule: every eigenvalue of the normal matrix is at least min(sp)^2, so
//   rms error <= rms residual / min(sp)^2.   The rule therefore bounds the error directly in voxels.
#pragma once
static const double solveTol = .0005;
static const int solveMaxIt = 2000;  // solveTol: bound on the rms error, in voxels
struct System {
  const G& g;
  const vector<double>&d, &S, &M, &sp;
  double pd, pm;
};
typedef float F4 __attribute__((vector_size(16)));  // x, y, z and one unused lane
static inline F4 all(float a) {
  return F4{a, a, a, a};
}
struct Applied {  // single-precision copy of the system, scaled so that each sweep only needs link lengths
  I n;
  const L* o;
  const I* a;
  vector<float> d, iS, iM, r, sp2, dg;
  float pd, pm;
  int T;
  Applied(const System& s)
      : n(s.g.n()),
        o(s.g.o.data()),
        a(s.g.a.data()),
        d(s.d.size()),
        iS(n),
        iM(n),
        r(n),
        sp2(n),
        dg(n),
        pd(s.pd),
        pm(s.pm),
        T(n > 4000 ? omp_get_max_threads() : 1) {
#pragma omp parallel for num_threads(T) schedule(static)
    for (I i = 0; i < n; i++) {
      iS[i] = s.pd / s.S[i];
      iM[i] = s.pm / s.M[i];
      r[i] = s.g.r[i];
      sp2[i] = s.sp[i] * s.sp[i];
      for (L k = o[i]; k < o[i + 1]; k++) d[k] = s.d[k];
    }
#pragma omp parallel for num_threads(T) schedule(static)
    for (I j = 0; j < n; j++) {
      double t = s.pd * s.pd + s.pm * s.pm + sp2[j];
      for (L k = o[j]; k < o[j + 1]; k++) {
        double x = d[k] * iS[a[k]], y = r[j] * iM[a[k]];
        t += x * x + y * y;
      }
      dg[j] = 1 / t;
    }
  }
  // q = A x for the two averaging rows, already multiplied by the row scale needed on the way back
  template <class V>
  void rows(const V& x, vector<F4>& u1, vector<F4>& u2) const {
#pragma omp for schedule(static)
    for (I i = 0; i < n; i++) {
      F4 t1{}, t2{};
      for (L k = o[i]; k < o[i + 1]; k++) {
        I j = a[k];
        t1 += d[k] * x[j];
        t2 += r[j] * x[j];
      }
      u1[i] = iS[i] * t1 - pd * x[i];
      u2[i] = iM[i] * t2 - pm * x[i];
    }
  }
  F4 back(I j, const vector<F4>& u1, const vector<F4>& u2) const {
    F4 t1{}, t2{};
    for (L k = o[j]; k < o[j + 1]; k++) {
      I i = a[k];
      t1 += (d[k] * iS[i]) * u1[i];
      t2 += iM[i] * u2[i];
    }
    return t1 - pd * u1[j] + r[j] * t2 - pm * u2[j];
  }
};
static int cg3(const System& s, vector<P>& X, double tol, int maxit) {
  Applied A(s);
  const I n = A.n;
  vector<F4> u1(n), u2(n), x(n, F4{}), r(n), p(n), q(n), x0(n);
  double c[3] = {0, 0, 0}, lo = 1e30;
  for (I i = 0; i < n; i++) {
    for (int e = 0; e < 3; e++) c[e] += s.g.x[i][e] / n;
    lo = min(lo, (double)A.sp2[i]);
  }
  double rz[3] = {0, 0, 0}, pq[3], nz[3], rr = 0;
  float al[4] = {0}, bt[4] = {0};
  int it = 0;
  bool stop = false;
  const double lim = tol * lo * sqrt((double)n);
  double a0, a1, a2, a3;
  a0 = a1 = a2 = a3 = 0;
#pragma omp parallel num_threads(A.T)
  {
#pragma omp for schedule(static)
    for (I i = 0; i < n; i++) x0[i] = F4{(float)(s.g.x[i][0] - c[0]), (float)(s.g.x[i][1] - c[1]), (float)(s.g.x[i][2] - c[2]), 0};
    A.rows(x0, u1, u2);
#pragma omp for schedule(static) reduction(+ : a0, a1, a2, a3)
    for (I i = 0; i < n; i++) {
      r[i] = -A.back(i, u1, u2);
      p[i] = A.dg[i] * r[i];
      F4 z = p[i] * r[i], w = r[i] * r[i];
      a0 += z[0];
      a1 += z[1];
      a2 += z[2];
      a3 += w[0] + w[1] + w[2];
    }
#pragma omp single
    {
      rz[0] = a0;
      rz[1] = a1;
      rz[2] = a2;
      rr = a3;
      stop = sqrt(rr) <= lim;
    }
    while (!stop) {
      A.rows(p, u1, u2);
#pragma omp single
      {
        a0 = a1 = a2 = a3 = 0;
        it++;
      }
#pragma omp for schedule(static) reduction(+ : a0, a1, a2)
      for (I i = 0; i < n; i++) {
        q[i] = A.back(i, u1, u2) + A.sp2[i] * p[i];
        F4 z = p[i] * q[i];
        a0 += z[0];
        a1 += z[1];
        a2 += z[2];
      }
#pragma omp single
      {
        pq[0] = a0;
        pq[1] = a1;
        pq[2] = a2;
        for (int e = 0; e < 3; e++) al[e] = pq[e] > 0 ? rz[e] / pq[e] : 0;
        a0 = a1 = a2 = a3 = 0;
      }
      F4 va = {al[0], al[1], al[2], 0};
#pragma omp for schedule(static) reduction(+ : a0, a1, a2, a3)
      for (I i = 0; i < n; i++) {
        x[i] += va * p[i];
        r[i] -= va * q[i];
        F4 w = r[i] * r[i], z = A.dg[i] * w;
        a0 += z[0];
        a1 += z[1];
        a2 += z[2];
        a3 += w[0] + w[1] + w[2];
      }
#pragma omp single
      {
        nz[0] = a0;
        nz[1] = a1;
        nz[2] = a2;
        rr = a3;
        for (int e = 0; e < 3; e++) {
          bt[e] = rz[e] > 0 ? nz[e] / rz[e] : 0;
          rz[e] = nz[e];
        }
        stop = sqrt(rr) <= lim || it >= maxit;
      }
      F4 vb = {bt[0], bt[1], bt[2], 0};
#pragma omp for schedule(static)
      for (I i = 0; i < n; i++) p[i] = A.dg[i] * r[i] + vb * p[i];
    }
  }
  X.resize(n);
  for (I i = 0; i < n; i++)
    for (int e = 0; e < 3; e++) X[i][e] = s.g.x[i][e] + x[i][e];
  return it;
}
