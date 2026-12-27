// Accuracy steps that follow recentring: radius from the vessel cross-section, and corrected branch points.
//
//   sectionRadius   radius of the circle with the same area as the cross-section normal to the vessel
//   recoverBranches short branches that contraction absorbed are found as vessel voxels the graph does not explain
//   pruneSpurs      free branches that do not reach past the wall of the vessel they leave are removed
//   placeJunctions  a side branch joins where its own axis meets the axis of the vessel it leaves
//   joinCrossings   where four or more vessels meet, contraction can leave two linked branch points; they become one
//
// Lengths are in voxels of the (cubic) working grid. None of the steps opens or closes a loop, or joins or splits parts.
#pragma once
struct DetailOptions {
  bool radius = true, recover = true, prune = true, place = true;
  int rays = 32;
  double clip = 1.35;                    // a ray longer than clip * median is taken to run into a side branch
  double coverGrow = 1.1, coverAdd = 1;  // a graph node explains the voxels within coverGrow * radius + coverAdd
  double minOwn = .5, minAdd = 2;        // a recovered branch must stand out by minOwn * its radius + minAdd,
  double minThin = 5;                    // and further when it is under 2 voxels in radius, where rough walls look like branches
  double spurOwn = .7, spurAdd = 1;      // a free branch must stand out by spurOwn * its radius + spurAdd
  double joint = 1;                      // a joint reaches joint * radius + 1 from its branch point
  // Linked branch points closer than crossing * radius are one crossing. In test volumes the two halves of a true crossing were
  // at most .43 radii apart, and branches that leave .75 radii apart or more gave gaps of at least .59.
  double crossing = .5;
};
static inline double len(const P& a) {
  return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}
static inline P sub(const P& a, const P& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
static inline double dot(const P& a, const P& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
static inline P cross(const P& a, const P& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
static inline P unitv(P a) {
  double s = len(a);
  if (s > 1e-9)
    for (auto& x : a) x /= s;
  return a;
}
static inline P axpy(const P& a, double s, const P& b) {
  return {a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]};
}
struct Grid {
  const uint8_t* s;
  int N[3];
  uint8_t at(int i, int j, int k) const {
    i = min(max(i, 0), N[0] - 1);
    j = min(max(j, 0), N[1] - 1);
    k = min(max(k, 0), N[2] - 1);
    return s[((L)i * N[1] + j) * N[2] + k];
  }
  bool in(const P& p) const {
    for (int e = 0; e < 3; e++)
      if (p[e] < -.5 || p[e] > N[e] - .5) return false;
    return true;
  }
  double fill(const P& p) const {
    int c[3];
    double f[3];
    for (int e = 0; e < 3; e++) {
      c[e] = (int)floor(p[e]);
      f[e] = p[e] - c[e];
    }
    double q = 0;
    for (int a = 0; a < 8; a++)
      q += ((a & 4) ? f[0] : 1 - f[0]) * ((a & 2) ? f[1] : 1 - f[1]) * ((a & 1) ? f[2] : 1 - f[2]) *
           at(c[0] + (a >> 2), c[1] + ((a >> 1) & 1), c[2] + (a & 1));
    return q;
  }
};
static void walkFrom(const G& g, I at, I next, double far,
                     vector<I>& path) {  // nodes from `at` through `next`, up to a branch point, an end or `far` away
  path.assign(1, at);
  I pv = at, c = next;
  double l = 0;
  while (true) {
    l += len(sub(g.x[c], g.x[pv]));
    path.push_back(c);
    if (l >= far || g.o[c + 1] - g.o[c] != 2) return;
    I nx = g.a[g.o[c]] == pv ? g.a[g.o[c] + 1] : g.a[g.o[c]];
    if (nx == at) return;
    pv = c;
    c = nx;
  }
}
static double sectionAt(const Grid& V, const P& x, const P& t, double limit, const DetailOptions& o,
                        double* wide = nullptr) {  // -1 when the section cannot be measured
  P u = unitv(cross(t, fabs(t[0]) < .7 ? P{1, 0, 0} : P{0, 1, 0})), w = cross(t, u);
  vector<double> R, ray(o.rays, -1);
  if (V.fill(x) < .5) return -1;
  for (int k = 0; k < o.rays; k++) {
    double a = 2 * M_PI * k / o.rays;
    P d;
    for (int e = 0; e < 3; e++) d[e] = cos(a) * u[e] + sin(a) * w[e];
    double pv = 1, s = 0;
    bool out = false;
    while (s < limit) {
      s += .5;
      P p = axpy(x, s, d);
      if (!V.in(p)) {
        out = true;
        break;
      }
      double v = V.fill(p);
      if (v < .5) {
        s -= .5 * (.5 - v) / max(pv - v, 1e-9);
        break;
      }
      pv = v;
    }
    if (!out) R.push_back(s);
    ray[k] = s;
  }  // rays that leave the volume say nothing about the wall
  if (wide) {
    *wide = 0;
    for (int k = 0; k < o.rays / 2; k++) *wide = max(*wide, min(ray[k], ray[k + o.rays / 2]));
  }  // half width of a flat vessel: counted only where both sides reach as far, so a side branch does not add to it
  if ((int)R.size() < o.rays / 3) return -1;
  vector<double> q = R;
  nth_element(q.begin(), q.begin() + q.size() / 2, q.end());
  double m = q[q.size() / 2], a = 0;
  for (double r : R) {
    r = min(r, o.clip * m);
    a += r * r;
  }
  return sqrt(a / R.size());
}
static void sectionRadius(const Grid& V, const vector<float>& D, const G& g, const DetailOptions& o, vector<double>& out,
                          const vector<char>* own = nullptr, vector<double>* wide = nullptr) {
  const I n = g.n();
  out.assign(n, -1);
  if (wide) wide->assign(n, 0);
#pragma omp parallel
  {
    vector<I> a, b;
#pragma omp for schedule(dynamic, 64)
    for (I i = 0; i < n; i++) {
      if (own && !(*own)[i]) continue;
      L m = g.o[i + 1] - g.o[i];
      int c[3];
      for (int e = 0; e < 3; e++) c[e] = min(max((int)lround(g.x[i][e]), 0), V.N[e] - 1);
      double d = D[((L)c[0] * V.N[1] + c[1]) * V.N[2] + c[2]];
      double best = -1;
      if (m == 1 || m == 2) {
        double far = max(1.5, .5 * d);
        walkFrom(g, i, g.a[g.o[i]], far, a);
        P p = g.x[a.back()], q = g.x[i];
        if (m == 2) {
          walkFrom(g, i, g.a[g.o[i] + 1], far, b);
          q = g.x[b.back()];
        }
        P t = sub(p, q);
        if (len(t) > 1e-6) best = sectionAt(V, g.x[i], unitv(t), 4 * d + 6, o, wide ? &(*wide)[i] : nullptr);
      }
      out[i] = best > 0 ? best : -max(.5, d);
    }
  }
}  // negative: only the depth is known; settled along the vessel afterwards
// Near a branch point the section runs into the other vessel, so the radius there is carried in along each branch
// from the first nodes outside the joint. A branch point takes the largest radius of its branches.
static void settleRadius(G& g, const vector<double>& raw) {
  const I n = g.n();
  vector<double> r(n);
  for (I i = 0; i < n; i++) r[i] = fabs(raw[i]);
  vector<double> q = r;
  auto dg = [&](I i) { return g.o[i + 1] - g.o[i]; };
  for (I i = 0; i < n; i++)
    if (dg(i) == 2) {
      vector<double> v{r[i]};
      for (L k = g.o[i]; k < g.o[i + 1]; k++) {
        I pv = i, c = g.a[k];
        for (int s = 0; s < 2; s++) {
          if (dg(c) > 2) break;
          v.push_back(r[c]);
          if (dg(c) != 2) break;
          I nx = g.a[g.o[c]] == pv ? g.a[g.o[c] + 1] : g.a[g.o[c]];
          pv = c;
          c = nx;
        }
      }
      sort(v.begin(), v.end());
      q[i] = v.size() % 2 ? v[v.size() / 2] : .5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    }
  vector<double> z = q, joint(n, -1);
  vector<I> p;
  for (I h = 0; h < n; h++)
    if (dg(h) > 2) joint[h] = fabs(raw[h]);  // depth at the branch point is the radius of the ball that fits there
  vector<double> w(n, 1e30);
  for (I h = 0; h < n; h++)
    if (dg(h) > 2)
      for (L k = g.o[h]; k < g.o[h + 1]; k++) {
        walkFrom(g, h, g.a[k], 1e9, p);
        double l = 0;
        vector<double> s(p.size(), 0);
        for (size_t i = 1; i < p.size(); i++) s[i] = l += len(sub(g.x[p[i]], g.x[p[i - 1]]));
        bool two = dg(p.back()) > 2;
        double zone = 1.3 * joint[h] + 1, other = two ? 1.3 * joint[p.back()] + 1 : 0;
        vector<double> c;
        for (size_t i = 1; i < p.size() && c.size() < 5; i++)
          if (dg(p[i]) <= 2 && s[i] > zone && l - s[i] >= other) c.push_back(q[p[i]]);
        if (c.empty()) {
          for (size_t i = 1; i < p.size(); i++)
            if (dg(p[i]) <= 2) c.push_back(min(q[p[i]], 1.15 * joint[h]));
          if (c.empty()) continue;
          sort(c.begin(), c.end());
          c.resize(max<size_t>(1, c.size() / 2));
        }  // no node clear of the joint: the slimmer half of the branch
        sort(c.begin(), c.end());
        double v = c[c.size() / 2];
        z[h] = w[h] == 1e30 ? v : max(z[h], v);
        w[h] = 0;
        for (size_t i = 1; i < p.size() && s[i] <= zone; i++)
          if (dg(p[i]) <= 2 && s[i] < w[p[i]]) {
            w[p[i]] = s[i];
            z[p[i]] = v;
          }
      }
  g.r = z;
}
// Vessel voxels that no node explains form patches. A patch that stands out far enough from the explained part is a branch
// the graph lost. Its path runs from its tip to the graph along the middle of the vessel.
static void recoverBranches(const Grid& V, const vector<float>& D, G& g, const DetailOptions& o, const function<bool(const P&)>& mine,
                            vector<pair<I, vector<P>>>& found, int rounds = 3) {
  const int A = V.N[0], B = V.N[1], C = V.N[2];
  const L NN = (L)A * B * C;
  vector<uint8_t> cov(NN);
  for (L i = 0; i < NN; i++) cov[i] = !V.s[i];
  vector<double> r, wide;
  sectionRadius(V, D, g, o, r, nullptr, &wide);
  {
    G h = g;
    settleRadius(h, r);
    r = h.r;
  }
  {  // the half width, smoothed along the vessel, replaces the radius where the vessel is flat
    vector<double> w = wide;
    for (I i = 0; i < g.n(); i++)
      if (g.o[i + 1] - g.o[i] == 2) {
        double a = wide[g.a[g.o[i]]], b = wide[g.a[g.o[i] + 1]], c = wide[i];
        w[i] = max(min(a, b), min(max(a, b), c));
      }
    for (I i = 0; i < g.n(); i++) r[i] = max(r[i], w[i]);
  }
  auto paint = [&](const P& p, double rad) {
    int lo[3], hi[3];
    for (int e = 0; e < 3; e++) {
      lo[e] = max(0, (int)ceil(p[e] - rad));
      hi[e] = min(V.N[e] - 1, (int)floor(p[e] + rad));
    }
    for (int i = lo[0]; i <= hi[0]; i++)
      for (int j = lo[1]; j <= hi[1]; j++) {
        double z = rad * rad - (i - p[0]) * (i - p[0]) - (j - p[1]) * (j - p[1]);
        if (z < 0) continue;
        int h = (int)sqrt(z) + 1;
        for (int k = max(lo[2], (int)p[2] - h); k <= min(hi[2], (int)p[2] + h + 1); k++)
          if ((k - p[2]) * (k - p[2]) <= z) cov[((L)i * B + j) * C + k] = 1;
      }
  };
  auto reach = [&](double q) { return o.coverGrow * q + o.coverAdd; };
  for (I i = 0; i < g.n(); i++) {
    paint(g.x[i], reach(r[i]));
    for (L k = g.o[i]; k < g.o[i + 1]; k++) {
      I j = g.a[k];
      if (j < i) continue;
      double l = len(sub(g.x[j], g.x[i]));
      int m = (int)(l / 1.);
      for (int s = 1; s <= m; s++) {
        double f = s / (m + 1.);
        paint(axpy(g.x[i], f, sub(g.x[j], g.x[i])), reach(r[i] * (1 - f) + r[j] * f));
      }
    }
  }
  unordered_map<L, I> nodeAt;
  auto vox = [&](const P& p) {
    int c[3];
    for (int e = 0; e < 3; e++) c[e] = min(max((int)lround(p[e]), 0), V.N[e] - 1);
    return ((L)c[0] * B + c[1]) * C + c[2];
  };
  for (I i = 0; i < g.n(); i++) nodeAt.emplace(vox(g.x[i]), i);
  typedef pair<double, L> Q;
  auto each = [&](L q, auto f) {
    int i = q / ((L)B * C), j = q / C % B, k = q % C;
    for (int a = -1; a < 2; a++)
      for (int b = -1; b < 2; b++)
        for (int d = -1; d < 2; d++) {
          if (!a && !b && !d) continue;
          int x = i + a, y = j + b, z = k + d;
          if (x < 0 || y < 0 || z < 0 || x >= A || y >= B || z >= C) continue;
          f(((L)x * B + y) * C + z, sqrt(a * a + b * b + d * d));
        }
  };
  for (int round = 0; round < rounds; round++) {
    vector<uint8_t> seen(cov);
    bool any = false;
    vector<pair<double, pair<L, double>>> cand;
    for (L q0 = 0; q0 < NN; q0++)
      if (!seen[q0]) {
        vector<L> c{q0};
        seen[q0] = 1;
        for (size_t h = 0; h < c.size(); h++)
          each(c[h], [&](L q, double) {
            if (!seen[q]) {
              seen[q] = 1;
              c.push_back(q);
            }
          });
        if (c.size() < 6) continue;
        unordered_map<L, double> d;
        priority_queue<Q, vector<Q>, greater<Q>> pq;
        double w = 0;
        for (L q : c) {
          w = max(w, (double)D[q]);
          bool t = false;
          each(q, [&](L u, double) { t |= V.s[u] && cov[u]; });
          d[q] = t ? 1 : 1e30;
          if (t) pq.push({1, q});
        }
        if (pq.empty()) continue;
        double out = 0;
        L tip = -1;
        while (!pq.empty()) {
          const double l = pq.top().first;
          const L q = pq.top().second;
          pq.pop();
          if (l > d[q]) continue;
          if (l > out) {
            out = l;
            tip = q;
          }
          each(q, [&](L u, double s) {
            auto f = d.find(u);
            if (f != d.end() && l + s < f->second) {
              f->second = l + s;
              pq.push({l + s, u});
            }
          });
        }
        if (out >= o.minOwn * w + o.minAdd + o.minThin * max(0., 2 - w)) cand.push_back({w, {tip, out}});
      }
    for (auto& cd : cand) {
      L tip = cd.second.first;
      P tp{(double)(tip / ((L)B * C)), (double)(tip / C % B), (double)(tip % C)};
      if (mine && !mine(tp)) continue;
      unordered_map<L, pair<double, L>> d;
      priority_queue<Q, vector<Q>, greater<Q>> pq;
      d[tip] = {0, -1};
      pq.push({0, tip});
      L hit = -1;
      while (!pq.empty()) {
        const double l = pq.top().first;
        const L q = pq.top().second;
        pq.pop();
        if (l > d[q].first) continue;
        if (nodeAt.count(q)) {
          hit = q;
          break;
        }
        each(q, [&](L u, double s) {
          if (!V.s[u]) return;
          double c = D[u], n = l + s / (c * c);
          auto f = d.find(u);
          if (f == d.end() || n < f->second.first) {
            d[u] = {n, q};
            pq.push({n, u});
          }
        });
      }
      if (hit < 0) continue;
      vector<P> pt;
      vector<double> dp;
      for (L q = d[hit].second; q >= 0; q = d[q].second) {
        pt.push_back({(double)(q / ((L)B * C)), (double)(q / C % B), (double)(q % C)});
        dp.push_back(D[q]);
      }
      while (pt.size() > 1 && dp.back() < .8 * cd.first) {
        pt.pop_back();
        dp.pop_back();
      }  // the tip voxel lies on the wall; the axis ends one radius earlier
      if (pt.empty()) continue;
      for (int s = 0; s < 4; s++) {
        vector<P> y = pt;
        for (size_t i = 0; i + 1 < pt.size(); i++) {
          const P& a = i ? pt[i - 1] : g.x[nodeAt[hit]];
          for (int e = 0; e < 3; e++) y[i][e] = .5 * pt[i][e] + .25 * (a[e] + pt[i + 1][e]);
        }
        pt.swap(y);
      }
      I at = nodeAt[hit];
      {  // a patch ahead of a free end is the rest of that vessel, not a branch beside it
        vector<I> w;
        double bd = 2.5 * r[at] + 2;
        I end = -1;
        P dir{};
        if (g.o[at + 1] - g.o[at] <= 2)
          for (L k = g.o[at]; k < g.o[at + 1]; k++) {
            walkFrom(g, at, g.a[k], bd, w);
            I e = w.back();
            if (g.o[e + 1] - g.o[e] == 1) {
              end = e;
              break;
            }
          }
        if (g.o[at + 1] - g.o[at] == 1) end = at;
        if (end >= 0) {
          walkFrom(g, end, g.a[g.o[end]], r[end] + 2, w);
          dir = unitv(sub(g.x[end], g.x[w.back()]));
          P v = sub(pt.back(), g.x[end]);
          if (dot(unitv(v), dir) > .6) {
            size_t c = 0;
            while (c + 1 < pt.size() && dot(sub(pt[c], g.x[end]), dir) < .5) c++;
            pt.erase(pt.begin(), pt.begin() + c);
            at = end;
          }
        }
      }
      for (size_t i = 0; i < pt.size(); i++) paint(pt[i], reach(max(cd.first, 1.)));
      found.push_back({at, pt});
      any = true;
    }
    if (!any) break;
  }
}
static void addPaths(G& g, const vector<pair<I, vector<P>>>& w) {
  if (w.empty()) return;
  vector<pair<I, I>> E;
  for (I i = 0; i < g.n(); i++)
    for (L k = g.o[i]; k < g.o[i + 1]; k++) E.push_back({i, g.a[k]});
  for (auto& f : w) {
    I last = f.first;
    double r = g.r[last];
    for (auto& p : f.second) {
      I m = g.n();
      g.x.push_back(p);
      g.r.push_back(r);
      E.push_back({last, m});
      E.push_back({m, last});
      last = m;
    }
  }
  csr(g, E);
}
static int pruneSpurs(
    G& g, const DetailOptions& o,
    vector<double>* raw = nullptr) {  // g.r must hold section radii. Shortest first; a branch point that loses a spur may stop being one
  int removed = 0;
  while (true) {
    struct Spur {
      double out;
      vector<I> p;
    };
    vector<Spur> sp;
    vector<I> p;
    for (I e = 0; e < g.n(); e++)
      if (g.o[e + 1] - g.o[e] == 1) {
        walkFrom(g, e, g.a[g.o[e]], 1e9, p);
        I h = p.back();
        if (g.o[h + 1] - g.o[h] < 3) continue;
        vector<double> c;
        for (size_t i = 0; i + 1 < p.size(); i++) c.push_back(g.r[p[i]]);
        sort(c.begin(), c.end());
        double rc = c[c.size() / 2];
        double best = 1e30;
        for (L k = g.o[h]; k < g.o[h + 1]; k++) {
          I n1 = g.a[k];
          if (n1 == p[p.size() - 2]) continue;
          vector<I> q;
          walkFrom(g, h, n1, 3 * g.r[h] + 3, q);
          for (size_t i = 0; i < q.size(); i++) best = min(best, len(sub(g.x[e], g.x[q[i]])) - g.r[q[i]]);
        }
        double out = best + rc;  // how far the cap of the branch stands out of the wall of the vessel it leaves
        if (out < o.spurOwn * rc + o.spurAdd) sp.push_back({out, p});
      }
    if (sp.empty()) return removed;
    sort(sp.begin(), sp.end(), [](const Spur& a, const Spur& b) { return a.out < b.out; });
    vector<char> del(g.n(), 0), busy(g.n(), 0);
    for (auto& s : sp) {
      I h = s.p.back();
      if (busy[h]) continue;
      busy[h] = 1;
      for (size_t i = 0; i + 1 < s.p.size(); i++) del[s.p[i]] = 1;
      removed++;
    }
    G n;
    vector<double> keep;
    vector<I> id(g.n(), -1);
    for (I i = 0; i < g.n(); i++)
      if (!del[i]) {
        id[i] = n.n();
        n.x.push_back(g.x[i]);
        n.r.push_back(g.r[i]);
        if (raw) keep.push_back((*raw)[i]);
      }
    if (raw) raw->swap(keep);
    vector<pair<I, I>> E;
    for (I i = 0; i < g.n(); i++)
      if (!del[i])
        for (L k = g.o[i]; k < g.o[i + 1]; k++)
          if (!del[g.a[k]]) E.push_back({id[i], id[g.a[k]]});
    csr(n, E);
    swap(g, n);
  }
}
static int placeJunctions(G& g, const DetailOptions& o) {  // g.r must hold section radii
  int moved = 0;
  vector<I> hub;
  for (I i = 0; i < g.n(); i++)
    if (g.o[i + 1] - g.o[i] == 3) hub.push_back(i);
  vector<set<I>> A(g.n());
  for (I i = 0; i < g.n(); i++) A[i].insert(g.a.begin() + g.o[i], g.a.begin() + g.o[i + 1]);
  vector<char> dead(g.n(), 0), used(g.n(), 0);
  for (I h : hub) {
    if (g.o[h + 1] - g.o[h] != 3) continue;
    vector<I> arm[3];
    P dir[3], far[3];
    double rad[3];
    bool ok = true;
    double R = g.r[h];
    for (int a = 0; a < 3; a++) {
      walkFrom(g, h, g.a[g.o[h] + a], 1e9, arm[a]);
      double l = 0;
      size_t i = 1;
      for (; i < arm[a].size(); i++) {
        l += len(sub(g.x[arm[a][i]], g.x[arm[a][i - 1]]));
        if (l >= o.joint * R + 1) break;
      }
      if (i >= arm[a].size()) i = arm[a].size() - 1;
      size_t j = i;
      double m = 0;
      while (j + 1 < arm[a].size() && m < R + 2) {
        m += len(sub(g.x[arm[a][j + 1]], g.x[arm[a][j]]));
        j++;
      }
      far[a] = g.x[arm[a][i]];
      dir[a] = m > 1.5 ? unitv(sub(g.x[arm[a][i]], g.x[arm[a][j]])) : unitv(sub(g.x[h], g.x[arm[a][i]]));
      rad[a] = g.r[arm[a][i]];
    }
    // the vessel that carries on is the straightest and thickest pair; the third arm is the side branch
    int c = -1;
    double best = -1e30;
    for (int a = 0; a < 3; a++) {
      int u = (a + 1) % 3, v = (a + 2) % 3;
      double s = -dot(dir[u], dir[v]) + .5 * (min(rad[u], rad[v]) - rad[a]) / max(R, 1.);
      if (s > best) {
        best = s;
        c = a;
      }
    }
    int u = (c + 1) % 3, v = (c + 2) % 3;
    for (int a = 0; a < 3; a++)
      for (I i : arm[a])
        if (used[i]) ok = false;
    if (!ok) continue;
    if (arm[c].size() < 3) continue;
    double lim = 1.5 * R + 2;
    I to = h;
    double bd = 1e30;
    auto gap = [&](const P& p) {
      P w = sub(p, far[c]);
      double s = max(0., dot(w, dir[c]));
      return len(sub(w, {s * dir[c][0], s * dir[c][1], s * dir[c][2]}));
    };
    auto look = [&](const vector<I>& q) {
      for (size_t i = 0; i < q.size(); i++) {
        if (i && (g.o[q[i] + 1] - g.o[q[i]] != 2)) break;
        if (len(sub(g.x[q[i]], g.x[h])) > lim) break;
        double d = gap(g.x[q[i]]) + .02 * len(sub(g.x[q[i]], g.x[h]));
        if (d < bd) {
          bd = d;
          to = q[i];
        }
      }
    };
    look(arm[u]);
    look(arm[v]);
    if (to == h) continue;  // re-attach the side branch: its nodes inside the joint move onto a straight line to the new branch point
    size_t i = 1;
    double l = 0;
    for (; i + 1 < arm[c].size(); i++) {
      l += len(sub(g.x[arm[c][i]], g.x[arm[c][i - 1]]));
      if (l >= o.joint * R + 1) break;
    }
    if (arm[c][i] == to) continue;
    I f = arm[c][i];
    if (f == arm[c].back() && g.o[f + 1] - g.o[f] > 2) continue;
    A[h].erase(arm[c][1]);
    A[arm[c][1]].erase(h);
    if (i == 1) {
      A[to].insert(f);
      A[f].insert(to);
    } else {
      A[to].insert(arm[c][1]);
      A[arm[c][1]].insert(to);
      for (size_t k = 1; k < i; k++) {
        double w = (double)k / i;
        for (int e = 0; e < 3; e++) g.x[arm[c][k]][e] = (1 - w) * g.x[to][e] + w * g.x[f][e];
      }
    }
    for (int a = 0; a < 3; a++)
      for (size_t k = 0; k < arm[a].size(); k++) {
        if (len(sub(g.x[arm[a][k]], g.x[h])) > lim) break;
        used[arm[a][k]] = 1;
      }
    moved++;
  }
  vector<pair<I, I>> E;
  for (I i = 0; i < g.n(); i++)
    for (I j : A[i]) E.push_back({i, j});
  csr(g, E);
  return moved;
}
static int joinCrossings(G& g, const DetailOptions& o) {
  vector<set<I>> A(g.n());
  auto branches = [&](I i) { return A[i].size() > 2; };
  auto gap = [&](I i, I j) { return len(sub(g.x[i], g.x[j])); };
  auto close = [&](I i, I j) { return branches(i) && branches(j) && gap(i, j) <= o.crossing * (g.r[i] + g.r[j]) / 2; };
  auto loop = [&](I i, I j) {  // a node linked to both is a small loop, which must stay
    for (I k : A[i])
      if (A[j].count(k)) return true;
    return false;
  };
  for (I i = 0; i < g.n(); i++) A[i].insert(g.a.begin() + g.o[i], g.a.begin() + g.o[i + 1]);
  set<tuple<double, I, I>> todo;  // nearest first
  for (I i = 0; i < g.n(); i++)
    for (I j : A[i])
      if (i < j && close(i, j)) todo.insert({gap(i, j), i, j});
  vector<int> parts(g.n(), 1);
  int joined = 0;
  while (!todo.empty()) {
    const auto [d, i, j] = *todo.begin();
    todo.erase(todo.begin());
    if (!A[i].count(j) || !close(i, j) || d != gap(i, j) || loop(i, j)) continue;  // changed since it was listed
    for (int e = 0; e < 3; e++) g.x[i][e] = (parts[i] * g.x[i][e] + parts[j] * g.x[j][e]) / (parts[i] + parts[j]);
    parts[i] += parts[j];
    g.r[i] = max(g.r[i], g.r[j]);
    for (I k : A[j]) {
      A[k].erase(j);
      if (k != i) {
        A[k].insert(i);
        A[i].insert(k);
      }
    }
    A[j].clear();
    joined++;
    for (I k : A[i])
      if (close(i, k)) todo.insert({gap(i, k), min(i, k), max(i, k)});
  }
  if (!joined) return 0;
  vector<pair<I, I>> e;
  for (I i = 0; i < g.n(); i++)
    for (I j : A[i]) e.push_back({i, j});
  csr(g, e);
  dropiso(g);
  return joined;
}
