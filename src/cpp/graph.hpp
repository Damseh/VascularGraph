// Vessel graph in compressed row form, the contraction steps and the refinement of small polygons.
#pragma once
#include "platform.hpp"
struct G {
  vector<P> x;
  vector<double> r;
  vector<L> o;
  vector<I> a;
  I n() const { return x.size(); }
};
static void csr(G& g, vector<pair<I, I>>& e) {  // directed pairs both ways, unsorted
  parallelSort(e.begin(), e.end());
  e.erase(unique(e.begin(), e.end()), e.end());
  I n = g.n();
  g.o.assign(n + 1, 0);
  g.a.resize(e.size());
  for (auto& p : e) g.o[p.first + 1]++;
  for (I i = 0; i < n; i++) g.o[i + 1] += g.o[i];
#pragma omp parallel for
  for (L k = 0; k < (L)e.size(); k++) g.a[k] = e[k].second;
}
static void dropiso(G& g, vector<I>* map = nullptr) {
  I n = g.n(), m = 0;
  vector<I> id(n, -1);
  for (I i = 0; i < n; i++)
    if (g.o[i + 1] > g.o[i]) id[i] = m++;
  if (map) *map = id;
  if (m == n) return;
  vector<L> o(1, 0);
  for (I i = 0; i < n; i++)
    if (id[i] >= 0) {
      g.x[id[i]] = g.x[i];
      g.r[id[i]] = g.r[i];
      o.push_back(g.o[i + 1]);
    }
  for (auto& v : g.a) v = id[v];
  g.x.resize(m);
  g.r.resize(m);
  g.o = o;
}
// Merge cell of a coordinate. The small offset settles exact ties: a symmetric pair of nodes ends at x.5 - e and x.5 + e,
// which plain rounding would keep apart for ever (or merge by chance, depending on solver rounding errors).
static double tieOffset = .003;
static inline int cell(double x) {
  return (int)nearbyint(x + tieOffset);
}
static void merge(G& g, const vector<char>& proc, vector<I>* map = nullptr) {  // cluster nodes by rounded position; others stay
  I n = g.n();
  struct K {
    int a, b, c;
    I i;
    bool operator<(const K& k) const { return tie(a, b, c, i) < tie(k.a, k.b, k.c, k.i); }
  };
  vector<K> k;
  k.reserve(n);
  vector<I> m(n);
  G h;
  for (I i = 0; i < n; i++) {
    if (proc[i])
      k.push_back({cell(g.x[i][0]), cell(g.x[i][1]), cell(g.x[i][2]), i});
    else {
      m[i] = h.x.size();
      h.x.push_back(g.x[i]);
      h.r.push_back(g.r[i]);
    }
  }
  parallelSort(k.begin(), k.end());
  for (size_t s = 0; s < k.size();) {
    size_t t = s;
    P c = {0, 0, 0};
    double r = 0;
    while (t < k.size() && k[t].a == k[s].a && k[t].b == k[s].b && k[t].c == k[s].c) {
      I i = k[t].i;
      for (int d = 0; d < 3; d++) c[d] += g.x[i][d];
      r = max(r, g.r[i]);
      m[i] = h.x.size();
      t++;
    }
    for (auto& d : c) d /= t - s;
    h.x.push_back(c);
    h.r.push_back(r);
    s = t;
  }
  vector<vector<pair<I, I>>> E(omp_get_max_threads());
#pragma omp parallel for
  for (I i = 0; i < n; i++)
    for (L q = g.o[i]; q < g.o[i + 1]; q++) {
      I u = m[i], v = m[g.a[q]];
      if (u != v) E[omp_get_thread_num()].push_back({u, v});
    }
  vector<pair<I, I>> e;
  for (auto& q : E) e.insert(e.end(), q.begin(), q.end());
  csr(h, e);
  swap(g, h);
  if (map) map->swap(m);
}
static bool skeletal(const G& g, I i, double thr) {
  L s = g.o[i], t = g.o[i + 1];
  if (t - s < 2) return false;
  auto D = [&](L q) {
    P d;
    for (int c = 0; c < 3; c++) d[c] = g.x[g.a[q]][c] - g.x[i][c];
    return d;
  };
  P p = D(s);
  double n1 = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
  for (L q = s + 1; q < t; q++) {
    P u = D(q);
    double n2 = sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]), c = 1;
    if (n1 > 0 && n2 > 0) c = (p[0] * u[0] + p[1] * u[1] + p[2] * u[2]) / (n1 * n2);
    if (c < -1 || c > 1) c = 0;
    double a = acos(c) * 180 / M_PI;
    if (a > thr && a < 180 - thr) return false;
  }
  return true;
}
#include "solver.hpp"
static int moveStep(G& g, double speed, double pd, double pm, double thr,
                    vector<char>& pr) {  // solve for the new positions; pr marks the nodes that may be merged afterwards
  I n = g.n();
  pr.assign(n, 0);
  vector<double> d(g.a.size()), S(n), M(n), sp(n);
#pragma omp parallel for
  for (I i = 0; i < n; i++) {
    bool k = skeletal(g, i, thr);
    pr[i] = !k;
    sp[i] = k ? 10 * speed : speed;
    double a = 0, b = 0;
    for (L q = g.o[i]; q < g.o[i + 1]; q++) {
      double t = 0;
      for (int e = 0; e < 3; e++) {
        double z = g.x[g.a[q]][e] - g.x[i][e];
        t += z * z;
      }
      d[q] = sqrt(t);
      a += d[q];
      b += g.r[g.a[q]];
    }
    S[i] = a ? a : 1;
    M[i] = b;
  }
  System sy{g, d, S, M, sp, pd, pm};
  vector<P> x;
  int it = cg3(sy, x, solveTol, solveMaxIt);
  g.x.swap(x);
  return it;
}
static void contract(G& g, double speed, double pd, double pm, double thr, int& li, vector<I>* map = nullptr, double* ts = nullptr,
                     double* tm = nullptr) {  // one contraction step
  vector<char> pr;
  double t = now();
  li += moveStep(g, speed, pd, pm, thr, pr);
  if (ts) *ts += now() - t;
  t = now();
  merge(g, pr, map);
  if (tm) *tm += now() - t;
}
#include "startgraph.hpp"
#include "recentre.hpp"
#include "detail.hpp"
template <class F>
static void cycles(const G& g, size_t mx, F f) {  // NetworkX cycle_basis order-of-visit, dropping cycles longer than mx
  I n = g.n();
  vector<I> pr(n, -1);
  vector<char> us(n, 0);
  vector<vector<I>> U(n);
  vector<I> st, cy;
  for (I r = 0; r < n; r++) {
    if (us[r]) continue;
    st = {r};
    pr[r] = r;
    us[r] = 1;
    while (!st.empty()) {
      I z = st.back();
      st.pop_back();
      for (L q = g.o[z]; q < g.o[z + 1]; q++) {
        I b = g.a[q];
        if (!us[b]) {
          pr[b] = z;
          st.push_back(b);
          us[b] = 1;
          U[b] = {z};
        } else if (find(U[z].begin(), U[z].end(), b) == U[z].end()) {
          auto& pn = U[b];
          cy = {b, z};
          I p = pr[z];
          bool ok = true;
          while (find(pn.begin(), pn.end(), p) == pn.end()) {
            cy.push_back(p);
            if (cy.size() >= mx) {
              ok = false;
              break;
            }
            p = pr[p];
          }
          if (ok) {
            cy.push_back(p);
            f(cy);
          }
          U[b].push_back(z);
        }
      }
    }
  }
}
static double area(const G& g, const vector<I>& c) {
  double a = 0, b = 0, d = 0;
  for (size_t i = 0; i < c.size(); i++) {
    const P &p = g.x[c[i]], &q = g.x[c[(i + 1) % c.size()]];
    a += p[1] * q[2] - p[2] * q[1];
    b += p[2] * q[0] - p[0] * q[2];
    d += p[0] * q[1] - p[1] * q[0];
  }
  return .5 * sqrt(a * a + b * b + d * d);
}
struct Params {
  double speed, pd, pm, thr, stop;
  int nf;
  double ap;
  size_t pp;
};
struct RunTimes {
  double solve = 0, merge = 0, check = 0, refine = 0;
  int iters = 0, lsqr = 0, rounds = 0;
};
static void contractLoop(
    G& g, const Params& p, L vox, RunTimes& T,
    int done = 0) {  // contraction steps until the small loops left have little area; `done` counts steps already taken
  int it = done;
  while (1) {
    it++;
    dropiso(g);
    contract(g, p.speed, p.pd, p.pm, p.thr, T.lsqr, nullptr, &T.solve, &T.merge);
    T.iters++;
    if (it >= p.nf) {
      double t = now(), a = 0;
      cycles(g, 9, [&](vector<I>& y) {
        if (y.size() > 2 && y.size() < 10) a += area(g, y);
      });
      T.check += now() - t;
      if (!(a > vox * p.stop) || it > 200) break;
    }
  }
}
static void uniteCoincident(G& g, double eps = .01) {  // linked nodes at the same place (solver ties, copies from two blocks) become one
  I n = g.n(), m = 0;
  vector<I> up(n), id(n, -1);
  iota(up.begin(), up.end(), 0);
  auto root = [&](I a) {
    while (up[a] != a) a = up[a] = up[up[a]];
    return a;
  };
  bool any = false;
  for (I i = 0; i < n; i++)
    for (L k = g.o[i]; k < g.o[i + 1]; k++) {
      I j = g.a[k];
      double d = 0;
      for (int e = 0; e < 3; e++) d += (g.x[i][e] - g.x[j][e]) * (g.x[i][e] - g.x[j][e]);
      if (j > i && d < eps * eps) {
        I a = root(i), b = root(j);
        if (a != b) {
          up[max(a, b)] = min(a, b);
          any = true;
        }
      }
    }
  if (!any) return;
  G h;
  for (I i = 0; i < n; i++) {
    I a = root(i);
    if (id[a] < 0) {
      id[a] = m++;
      h.x.push_back(g.x[a]);
      h.r.push_back(0);
    }
    id[i] = id[a];
    h.r[id[a]] = max(h.r[id[a]], g.r[i]);
  }
  vector<pair<I, I>> e;
  for (I i = 0; i < n; i++)
    for (L k = g.o[i]; k < g.o[i + 1]; k++)
      if (id[i] != id[g.a[k]]) e.push_back({id[i], id[g.a[k]]});
  csr(h, e);
  swap(g, h);
  dropiso(g);
}
static void refineLoop(G& g, const Params& p, RunTimes& T) {  // collapse the small polygons that remain
  double t = now();
  uniteCoincident(g);
  mt19937 rng(0);
  while (1) {
    vector<vector<I>> cy;
    cycles(g, p.pp - 1, [&](vector<I>& y) {
      if (y.size() < p.pp && area(g, y) < p.ap) cy.push_back(y);
    });
    if (cy.empty()) break;
    T.rounds++;
    unordered_map<I, vector<P>> mv;
    for (auto& y : cy) {
      P m = {0, 0, 0};
      for (I i : y)
        for (int e = 0; e < 3; e++) m[e] += g.x[i][e] / y.size();
      for (I i : y) {
        P q;
        for (int e = 0; e < 3; e++) q[e] = .5 * (g.x[i][e] - m[e]);
        mv[i].push_back(q);
      }
    }
    vector<char> pr(g.n(), 0);
    for (auto& q : mv) {
      pr[q.first] = 1;
      P& m = q.second[q.second.size() > 1 ? rng() % 2 : 0];
      for (int e = 0; e < 3; e++) g.x[q.first][e] -= m[e];
    }
    merge(g, pr);
  }
  T.refine = now() - t;
}
