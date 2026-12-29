// Final step added after refinement: put the graph back on the vessel middle and restore free ends.
//
// Contraction pulls the graph off the true middle in two places. A side branch drags the thick vessel
// it joins towards itself, and free ends shrink inwards. Both effects grow with vessel radius.
//   1. depth: 3D distance from each vessel voxel to the background, largest on the vessel middle;
//   2. recentre: each node climbs the depth gradient, only across the vessel (the part along the vessel
//      is removed), while a weak pull to its neighbours keeps the path smooth. Junctions climb freely;
//   3. extend: a free end grows along its direction while the depth stays at `keep` or more of the
//      depth further back, or within half a voxel of it, so it stops where the vessel closes or at the edge of the volume.
// No link is removed and new nodes only prolong free ends, so junctions, loops and parts stay the same.
#pragma once
struct CentreOptions {
  int steps = 60;
  double climb = .5, smooth = .1, keep = .9;
  double slack = .5;  // voxels: in thin vessels the depth itself varies by this much along the axis
};
// In block processing, `hold` marks nodes that must not move and `own` the nodes this block is responsible for.
struct CentreTimes {
  double depth = 0, move = 0, extend = 0;
  int added = 0;
};
static void depth3(const uint8_t* s, int A, int B, int C,
                   vector<float>& D) {  // squared distances pass by pass, each run of vessel voxels on its own
  const L pl = (L)B * C;
  const double INF = 1e12;
#pragma omp parallel
  {
    int mx = max(A, max(B, C));
    vector<int> v(mx + 3);
    vector<double> z(mx + 4), f(mx), d(mx);
    vector<float> t((size_t)A * C);
    auto line = [&](int n) {
      for (int a = 0; a < n;) {
        if (f[a] == 0) {
          d[a] = 0;
          a++;
          continue;
        }
        int e = a;
        while (e < n && f[e] != 0) e++;
        int lo = max(a - 1, 0), hi = min(e + 1, n), k = -1;
        for (int q = lo; q < hi; q++) {
          double fq = f[q] + (double)q * q, x = -1e20;
          while (k >= 0) {
            x = (fq - (f[v[k]] + (double)v[k] * v[k])) / (2.0 * (q - v[k]));
            if (x <= z[k])
              k--;
            else
              break;
          }
          if (k < 0) x = -1e20;
          k++;
          v[k] = q;
          z[k] = x;
          z[k + 1] = 1e20;
        }
        k = 0;
        for (int q = a; q < e; q++) {
          while (z[k + 1] < q) k++;
          d[q] = (double)(q - v[k]) * (q - v[k]) + f[v[k]];
        }
        a = e;
      }
    };
#pragma omp for schedule(dynamic)
    for (int i = 0; i < A; i++) {
      for (int j = 0; j < B; j++) {
        const uint8_t* q = s + i * pl + (L)j * C;
        float* o = &D[i * pl + (L)j * C];
        if (!memchr(q, 1, C)) {
          fill(o, o + C, 0.f);
          continue;
        }
        for (int k = 0; k < C; k++) f[k] = q[k] ? INF : 0;
        line(C);
        for (int k = 0; k < C; k++) o[k] = d[k];
      }
      for (int k = 0; k < C; k++) {
        bool any = false;
        for (int j = 0; j < B; j++) {
          f[j] = D[i * pl + (L)j * C + k];
          any |= f[j] != 0;
        }
        if (!any) continue;
        line(B);
        for (int j = 0; j < B; j++) D[i * pl + (L)j * C + k] = d[j];
      }
    }
#pragma omp for schedule(dynamic)
    for (int j = 0; j < B; j++) {
      for (int i = 0; i < A; i++)
        for (int k = 0; k < C; k++) t[(size_t)k * A + i] = D[i * pl + (L)j * C + k];
      for (int k = 0; k < C; k++) {
        bool any = false;
        for (int i = 0; i < A; i++) {
          f[i] = t[(size_t)k * A + i];
          any |= f[i] != 0;
        }
        if (!any) continue;
        line(A);
        for (int i = 0; i < A; i++) t[(size_t)k * A + i] = sqrt(d[i]);
      }
      for (int i = 0; i < A; i++)
        for (int k = 0; k < C; k++) D[i * pl + (L)j * C + k] = t[(size_t)k * A + i];
    }
  }
}
static void recentre(const uint8_t* vol, int A, int B, int C, const CentreOptions& o, G& g, CentreTimes& T,
                     const vector<char>* hold = nullptr, const vector<char>* own = nullptr, vector<pair<I, vector<P>>>* grown = nullptr,
                     vector<float>* keepDepth = nullptr) {
  double t0 = now();
  vector<float> D((size_t)A * B * C);
  depth3(vol, A, B, C, D);
  T.depth = now() - t0;
  t0 = now();
  const int N[3] = {A, B, C};
  auto cl = [&](int x, int e) { return min(max(x, 0), N[e] - 1); };
  auto grad = [&](const P& p) {
    const int R = 3;
    int c[3];
    double w[3][2 * R + 1], u[3][2 * R + 1];
    for (int e = 0; e < 3; e++) {
      c[e] = (int)lround(p[e]);
      double s = 0;
      for (int a = -R; a <= R; a++) {
        double x = c[e] + a - p[e];
        s += w[e][a + R] = exp(-.5 * x * x);
      }
      for (int a = -R; a <= R; a++) {
        w[e][a + R] /= s;
        u[e][a + R] = w[e][a + R] * (c[e] + a - p[e]);
      }
    }
    P q{0, 0, 0};
    int kk[2 * R + 1];
    for (int a = 0; a <= 2 * R; a++) kk[a] = cl(c[2] + a - R, 2);
    for (int a = 0; a <= 2 * R; a++)
      for (int b = 0; b <= 2 * R; b++) {
        const float* r = &D[((L)cl(c[0] + a - R, 0) * B + cl(c[1] + b - R, 1)) * C];
        double s = 0, h = 0;
        for (int k = 0; k <= 2 * R; k++) {
          double v = r[kk[k]];
          s += v * w[2][k];
          h += v * u[2][k];
        }
        q[0] += u[0][a] * w[1][b] * s;
        q[1] += w[0][a] * u[1][b] * s;
        q[2] += w[0][a] * w[1][b] * h;
      }
    return q;
  };  // gradient of the depth, smoothed with a Gaussian of one voxel
  auto depth = [&](const P& p) {
    int c[3];
    double f[3];
    for (int e = 0; e < 3; e++) {
      double x = min(max(p[e], 0.), N[e] - 1.);
      c[e] = min((int)x, max(0, N[e] - 2));
      f[e] = x - c[e];
    }
    double s = 0;
    for (int a = 0; a < 2; a++)
      for (int b = 0; b < 2; b++)
        for (int k = 0; k < 2; k++)
          s += (a ? f[0] : 1 - f[0]) * (b ? f[1] : 1 - f[1]) * (k ? f[2] : 1 - f[2]) *
               D[((L)cl(c[0] + a, 0) * B + cl(c[1] + b, 1)) * C + cl(c[2] + k, 2)];
    return s;
  };
  auto across = [](P v, const P& t) {
    double s = v[0] * t[0] + v[1] * t[1] + v[2] * t[2];
    for (int e = 0; e < 3; e++) v[e] -= s * t[e];
    return v;
  };
  auto unit = [](P v) {
    double s = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (s > 1e-9)
      for (auto& x : v) x /= s;
    return v;
  };
  const I n = g.n();
  vector<P> y(n);
  for (int s = 0; s < o.steps; s++) {
#pragma omp parallel for schedule(static) if (n > 200)
    for (I i = 0; i < n; i++) {
      if (hold && (*hold)[i]) {
        y[i] = g.x[i];
        continue;
      }
      L a = g.o[i], m = g.o[i + 1] - a;
      P q = grad(g.x[i]);
      if (m == 1 || m == 2) {
        const P &u = g.x[g.a[a]], &w = m == 2 ? g.x[g.a[a + 1]] : g.x[i];
        q = across(q, unit({u[0] - w[0], u[1] - w[1], u[2] - w[2]}));
      }
      for (int e = 0; e < 3; e++) {
        double c = 0;
        if (m > 1) {
          for (L k = a; k < a + m; k++) c += g.x[g.a[k]][e];
          c = c / m - g.x[i][e];
        }
        y[i][e] = g.x[i][e] + o.climb * q[e] + o.smooth * c;
        y[i][e] = min(max(y[i][e], 0.), N[e] - 1.);
      }
    }  // a vessel cut by the edge of the volume may be deepest outside it
    swap(y, g.x);
  }
  T.move = now() - t0;
  t0 = now();
  vector<I> ends;
  for (I i = 0; i < n; i++)
    if (g.o[i + 1] - g.o[i] == 1 && (!own || (*own)[i])) ends.push_back(i);
  vector<vector<P>> add(ends.size());
#pragma omp parallel for schedule(dynamic)
  for (L q = 0; q < (L)ends.size(); q++) {
    I e = ends[q];
    const P s = g.x[e];
    double back = max(4., depth(s));
    vector<double> dp{depth(s)};
    I pv = -1, at = e;
    while (dp.size() < 200 && (at == e || g.o[at + 1] - g.o[at] == 2)) {
      I nx = g.a[g.o[at]];
      if (nx == pv) nx = g.a[g.o[at] + 1];
      pv = at;
      at = nx;
      const P& x = g.x[at];
      dp.push_back(depth(x));
      if (hypot(x[0] - s[0], x[1] - s[1], x[2] - s[2]) > back) break;
    }
    P t{s[0] - g.x[at][0], s[1] - g.x[at][1], s[2] - g.x[at][2]};
    if (hypot(t[0], t[1], t[2]) < 1e-6) continue;
    t = unit(t);
    nth_element(dp.begin(), dp.begin() + dp.size() / 2, dp.end());
    double ref = dp[dp.size() / 2];
    if (ref < 1) continue;
    P p = s;
    for (int k = 0; k < 3 * ref + 5; k++) {
      P x;
      bool in = true;
      for (int c = 0; c < 3; c++) {
        x[c] = p[c] + t[c];
        in &= x[c] >= 0 && x[c] <= N[c] - 1;
      }
      if (!in) break;
      P h = across(grad(x), t);
      for (int c = 0; c < 3; c++) x[c] += o.climb * h[c];
      double d = depth(x);
      if (d < min(o.keep * ref, ref - o.slack) || d > 1.3 * ref + .5) break;  // the vessel closed, or this end met a wider vessel
      P v = unit({x[0] - p[0], x[1] - p[1], x[2] - p[2]});
      for (int c = 0; c < 3; c++) t[c] = .7 * t[c] + .3 * v[c];
      t = unit(t);
      add[q].push_back(x);
      p = x;
    }
  }
  if (keepDepth) keepDepth->swap(D);
  if (grown) {
    for (size_t q = 0; q < ends.size(); q++)
      if (!add[q].empty()) grown->push_back({ends[q], std::move(add[q])});
    return;
  }
  vector<pair<I, I>> E;
  for (I i = 0; i < n; i++)
    for (L k = g.o[i]; k < g.o[i + 1]; k++) E.push_back({i, g.a[k]});
  for (size_t q = 0; q < ends.size(); q++) {
    I last = ends[q];
    for (auto& p : add[q]) {
      I m = g.x.size();
      g.x.push_back(p);
      g.r.push_back(g.r[ends[q]]);
      E.push_back({last, m});
      E.push_back({m, last});
      last = m;
      T.added++;
    }
  }
  csr(g, E);
  T.extend = now() - t0;
}
