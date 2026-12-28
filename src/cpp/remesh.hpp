// Makes the raw triangles of a vessel wall even: sides of about the same length, set by the local vessel radius, and
// no thin or folded triangles. Every step keeps the surface closed, with two triangles at each edge.
//
// A piece of a larger surface can be worked on alone. The points on its open border stay as they are, so the pieces
// still fit together afterwards.
#pragma once
#include "crossings.hpp"
#include "surface.hpp"

class Remesh {
 public:
  typedef array<int32_t, 3> Tri;
  static constexpr float WIDEST = 1.1f;  // longest sides, as a share of the radius, that still give a round vessel
  static constexpr float DEEPEST = .3f;  // how far the middle of a triangle may be from the wall, as a share of the radius

  Remesh(const Surface& s, vector<F3> points, vector<Tri> triangles, float detail)
      : p(std::move(points)), tri(std::move(triangles)), grid(s), detail(min(detail, WIDEST)) {
    const size_t n = p.size();
    around.resize(n);
    for (size_t t = 0; t < tri.size(); t++)
      for (int32_t v : tri[t]) around[v].push_back((int32_t)t);
    locked.assign(n, 0);
    size.resize(n);
    vector<int32_t> ends;
    for (size_t v = 0; v < n; v++) {
      size[v] = wanted(p[v], grid.look(p[v]));
      // each neighbour of a point inside is the next corner of one triangle and the last corner of another
      ends.clear();
      for (int32_t t : around[v]) ends.push_back(tri[t][0] == (int32_t)v ? tri[t][1] : tri[t][1] == (int32_t)v ? tri[t][2] : tri[t][0]);
      const size_t half_ = ends.size();
      for (int32_t t : around[v]) ends.push_back(tri[t][0] == (int32_t)v ? tri[t][2] : tri[t][1] == (int32_t)v ? tri[t][0] : tri[t][1]);
      sort(ends.begin(), ends.begin() + half_);
      sort(ends.begin() + half_, ends.end());
      locked[v] = !equal(ends.begin(), ends.begin() + half_, ends.begin() + half_);
    }
  }

  // Leaves the points in these balls (centre and radius) as they are.
  void hold(const vector<pair<F3, float>>& balls) {
    for (size_t v = 0; v < p.size() && !balls.empty(); v++)
      for (const auto& b : balls)
        if (norm3(p[v] - b.first) < b.second) {
          locked[v] = 1;
          break;
        }
  }

  void run(int rounds) {
    for (int k = 0; k < rounds; k++) {
      grade();
      forEdges([&](int32_t a, int32_t b) {
        if (norm3(p[a] - p[b]) > 1.4f * min(size[a], size[b])) divide(a, b);
      });
      for (int again = 0; again < (k ? 1 : 3); again++)
        forEdges([&](int32_t a, int32_t b) {
          if (norm3(p[a] - p[b]) < .75f * min(size[a], size[b])) collapse(a, b, 1.4f);
        });
      forEdges([&](int32_t a, int32_t b) { flip(a, b); });
      relax();
      forEdges([&](int32_t a, int32_t b) { flip(a, b); });
    }
    for (int k = 0; k < 3; k++) {  // what is still thin
      forEdges([&](int32_t a, int32_t b) {
        int32_t two[2];
        if (sharing(a, b, two) != 2) return;
        if (min(quality(corners(two[0])), quality(corners(two[1]))) > .35f) return;
        const float l = norm3(p[a] - p[b]);
        if (!flip(a, b) && l < .6f * max(size[a], size[b])) collapse(a, b, 1.8f);
      });
      relax();
    }
    for (int k = 0; k < 6 && mend(); k++) relax();
  }

  // The mesh without the points that are no longer used. from: the number of a locked point before, or -1.
  void take(vector<F3>& points, vector<Tri>& triangles, vector<int32_t>& from) const {
    vector<int32_t> now(p.size(), -1);
    for (const Tri& t : tri) {
      if (t[0] < 0) continue;
      Tri o;
      for (int k = 0; k < 3; k++) {
        if (now[t[k]] < 0) {
          now[t[k]] = (int32_t)points.size();
          points.push_back(p[t[k]]);
          from.push_back(locked[t[k]] ? t[k] : -1);
        }
        o[k] = now[t[k]];
      }
      triangles.push_back(o);
    }
  }

 private:
  typedef array<F3, 3> Corners;
  vector<F3> p;
  vector<Tri> tri;  // removed ones start with -1
  vector<vector<int32_t>> around;
  vector<char> locked;
  vector<float> size;  // wanted length of the sides at each point
  Surface::Grid grid;
  float detail;
  vector<int32_t> nearA, nearB;
  bool mending = false;  // compare numbers of bad triangles only

  // Small triangles beside a narrow gap, so that the walls do not touch across it.
  float wanted(F3 x, const Surface::Found& f) {
    const float l = detail * max(.25f, f.radius), out = .6f * l, d = grid.look(x + f.n * out).d;
    return d > .9f * out ? l : max(.25f * l, min(l, .8f * (out + d)));
  }
  static F3 cross3(F3 a, F3 b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
  static F3 normal(const Corners& c) { return cross3(c[1] - c[0], c[2] - c[0]); }
  // 1 for equal sides, 0 for a triangle without area
  static float quality(const Corners& c) {
    const F3 a = c[1] - c[0], b = c[2] - c[1], d = c[0] - c[2];
    return 3.4641016f * norm3(cross3(a, b)) / max(1e-20f, dot3(a, a) + dot3(b, b) + dot3(d, d));
  }
  Corners corners(int32_t t) const { return {p[tri[t][0]], p[tri[t][1]], p[tri[t][2]]}; }
  bool has(int32_t t, int32_t v) const { return tri[t][0] == v || tri[t][1] == v || tri[t][2] == v; }

  int sharing(int32_t a, int32_t b, int32_t* two) const {
    int n = 0;
    for (int32_t t : around[a])
      if (has(t, b)) {
        if (n < 2) two[n] = t;
        n++;
      }
    return n;
  }
  bool linked(int32_t a, int32_t b) const {
    for (int32_t t : around[a])
      if (has(t, b)) return true;
    return false;
  }
  void neighbours(int32_t v, vector<int32_t>& out) const {
    out.clear();
    for (int32_t t : around[v])
      for (int32_t w : tri[t])
        if (w != v) out.push_back(w);
    sort(out.begin(), out.end());
    out.erase(unique(out.begin(), out.end()), out.end());
  }

  F3 onSurface(F3 x, float most, Surface::Found& f) {
    for (int k = 0; k < 3; k++) {
      f = grid.look(x);
      if (fabs(f.d) < 1e-4f * f.radius || fabs(f.d) > most) break;
      x = x - f.n * f.d;
    }
    return x;
  }

  // Whether a triangle cuts through the vessel instead of lying along its wall. Its corners are on the wall, but a
  // large triangle at the end of a thin vessel can have its middle deep inside, and then the end gets lost.
  bool cuts(const Corners& c) {
    const Surface::Found f = grid.look((c[0] + c[1] + c[2]) * (1 / 3.f));
    return fabs(f.d) > DEEPEST * f.radius;
  }

  // A new shape for a triangle: not folded over, facing out of the vessel, and along the wall.
  bool fits(const Corners& before, const Corners& after) {
    const F3 m = normal(after);
    const float l = norm3(m);
    if (l < 1e-12f || (cuts(after) && !cuts(before))) return false;
    const F3 o = normal(before);
    if (quality(before) > .15f) {
      const float same = dot3(m, o), both = l * norm3(o);
      if (same < .3f * both) return false;
      if (same > .9f * both) return true;
    }
    return dot3(m, grid.look((after[0] + after[1] + after[2]) * (1 / 3.f)).n) > .25f * l;
  }

  template <class F>
  void forEdges(F f) {
    const size_t n = tri.size();
    for (size_t t = 0; t < n; t++)
      for (int k = 0; k < 3; k++) {
        if (tri[t][0] < 0) break;
        const int32_t a = tri[t][k], b = tri[t][(k + 1) % 3];
        if (a < b) f(a, b);
      }
  }

  // The wanted length changes slowly along the surface.
  void grade() {
    for (int again = 0; again < 2; again++)
      forEdges([&](int32_t a, int32_t b) {
        const float l = .35f * norm3(p[a] - p[b]);
        size[a] = min(size[a], size[b] + l);
        size[b] = min(size[b], size[a] + l);
      });
  }

  void divide(int32_t a, int32_t b) {
    int32_t two[2];
    if (sharing(a, b, two) != 2) return;
    Surface::Found f;
    const float l = norm3(p[a] - p[b]);
    F3 x = onSurface((p[a] + p[b]) * .5f, .3f * l, f);
    Corners made[4];
    for (int side = 0; side < 2; side++) {
      const Corners c = corners(two[side]);
      for (int k = 0; k < 2; k++) {
        made[2 * side + k] = c;
        for (int i = 0; i < 3; i++)
          if (tri[two[side]][i] == (k ? a : b)) made[2 * side + k][i] = x;
      }
      if (!fits(c, made[2 * side]) || !fits(c, made[2 * side + 1])) return;
    }
    const int32_t v = (int32_t)p.size();
    p.push_back(x);
    size.push_back(min(wanted(x, f), .5f * (size[a] + size[b])));
    locked.push_back(0);
    around.emplace_back();
    for (int32_t t : two) {
      const int32_t fresh = (int32_t)tri.size();
      Tri other = tri[t];
      for (int i = 0; i < 3; i++) {
        if (other[i] == a) other[i] = v;
        if (tri[t][i] == b) tri[t][i] = v;
      }
      tri.push_back(other);
      auto& old = around[b];
      *find(old.begin(), old.end(), t) = fresh;
      for (int32_t w : other)
        if (w != v && w != b) around[w].push_back(fresh);
      around[v].push_back(t);
      around[v].push_back(fresh);
    }
  }

  bool collapse(int32_t a, int32_t b, float longest) {
    if (locked[a] && locked[b]) return false;
    if (locked[a]) swap(a, b);
    int32_t two[2];
    if (sharing(a, b, two) != 2) return false;
    neighbours(a, nearA);
    neighbours(b, nearB);
    int common = 0;
    for (int32_t v : nearA)
      if (binary_search(nearB.begin(), nearB.end(), v)) {
        common++;
        if (!locked[v] && around[v].size() < 4) return false;
      } else if (v != b && locked[b] && locked[v])
        return false;  // the next piece may have an edge there
    if (common != 2 || nearA.size() + nearB.size() < 8) return false;
    Surface::Found f;
    F3 x = p[b];
    if (!locked[b]) {
      x = onSurface((p[a] + p[b]) * .5f, max(size[a], size[b]), f);
      if (norm3(x - (p[a] + p[b]) * .5f) > .5f * max(size[a], size[b])) return false;
    }
    float worst = 1, now = 1;
    int less = 0;
    for (int side = 0; side < 2; side++)
      for (int32_t t : around[side ? b : a]) {
        const Corners c = corners(t);
        worst = min(worst, quality(c));
        if (t == two[0] || t == two[1]) continue;
        Corners d = c;
        for (int i = 0; i < 3; i++) {
          const int32_t v = tri[t][i];
          if (v == (side ? b : a))
            d[i] = x;
          else if (norm3(p[v] - x) > longest * max(size[v], .5f * (size[a] + size[b])))
            return false;
        }
        if (mending) {
          less += bad(c) - bad(d);
          continue;
        }
        now = min(now, quality(d));
        if (now < .3f && now < worst) return false;
        if (!fits(c, d)) return false;
      }
    if (mending) {
      for (int32_t t : two) less += bad(corners(t));
      if (less <= 0) return false;
    }
    for (int32_t t : two) {
      for (int32_t v : tri[t])
        if (v != a) around[v].erase(find(around[v].begin(), around[v].end(), t));
      tri[t] = {-1, -1, -1};
    }
    for (int32_t t : around[a]) {
      if (tri[t][0] < 0) continue;
      for (int32_t& v : tri[t])
        if (v == a) v = b;
      around[b].push_back(t);
    }
    around[a].clear();
    p[b] = x;
    if (!locked[b]) size[b] = min(wanted(x, f), max(size[a], size[b]));
    return true;
  }

  // Exchange the edge between two triangles for the one between their other corners, if that makes them better.
  bool flip(int32_t a, int32_t b) {
    int32_t two[2];
    if (sharing(a, b, two) != 2) return false;
    int32_t c = -1, d = -1;
    // first a, b, c, then b, a, d
    for (int k = 0; k < 3; k++)
      if (tri[two[0]][k] == b && tri[two[0]][(k + 1) % 3] == a) {
        swap(two[0], two[1]);
        break;
      }
    for (int32_t v : tri[two[0]])
      if (v != a && v != b) c = v;
    for (int32_t v : tri[two[1]])
      if (v != a && v != b) d = v;
    if ((locked[c] && locked[d]) || (!locked[a] && around[a].size() < 5) || (!locked[b] && around[b].size() < 5)) return false;
    const Corners one{p[a], p[d], p[c]}, other{p[d], p[b], p[c]};
    const float before = min(quality(corners(two[0])), quality(corners(two[1])));
    if (min(quality(one), quality(other)) < before + .02f || linked(c, d)) return false;
    const F3 whole = unit3(normal(corners(two[0])) + normal(corners(two[1]))), m = unit3(normal(one)), n = unit3(normal(other));
    if (dot3(m, whole) < .75f || dot3(n, whole) < .75f) return false;
    if ((cuts(one) || cuts(other)) && !cuts(corners(two[0])) && !cuts(corners(two[1]))) return false;
    // an edge across the vessel would cut a corner off
    if (before > .1f && fabs(grid.look((p[c] + p[d]) * .5f).d) > fabs(grid.look((p[a] + p[b]) * .5f).d) + .06f * size[a]) return false;
    tri[two[0]] = {a, d, c};
    tri[two[1]] = {d, b, c};
    around[b].erase(find(around[b].begin(), around[b].end(), two[0]));
    around[a].erase(find(around[a].begin(), around[a].end(), two[1]));
    around[c].push_back(two[1]);
    around[d].push_back(two[0]);
    return true;
  }

  // thin, through the vessel, or facing into it
  bool bad(const Corners& c) {
    if (quality(c) < .12f || cuts(c)) return true;
    const F3 m = normal(c);
    return dot3(m, grid.look((c[0] + c[1] + c[2]) * (1 / 3.f)).n) < .1f * norm3(m);
  }

  // Take out small folds and spikes: points at bad triangles are moved or merged with a neighbour, whatever makes
  // fewer bad ones. Says whether there were any.
  bool mend() {
    vector<int32_t> at;
    for (size_t t = 0; t < tri.size(); t++)
      if (tri[t][0] >= 0 && bad(corners((int32_t)t)))
        for (int32_t v : tri[t]) at.push_back(v);
    sort(at.begin(), at.end());
    at.erase(unique(at.begin(), at.end()), at.end());
    vector<int32_t> ring;
    for (int32_t v : at) {
      if (locked[v] || around[v].empty()) continue;
      int before = 0;
      for (int32_t t : around[v]) before += bad(corners(t));
      if (!before) continue;
      neighbours(v, ring);
      F3 mean{0, 0, 0};
      for (int32_t w : ring) mean = mean + p[w] * (1.f / ring.size());
      Surface::Found f;
      const F3 x = onSurface(mean, 2 * size[v], f);
      int after = 0;
      for (int32_t t : around[v]) {
        Corners c = corners(t);
        for (int i = 0; i < 3; i++)
          if (tri[t][i] == v) c[i] = x;
        after += bad(c);
      }
      if (after < before) p[v] = x;
      if (!after) continue;
      mending = true;
      for (int32_t w : ring)
        if (norm3(p[v] - p[w]) < size[v] && collapse(v, w, 2)) break;
      mending = false;
    }
    return !at.empty();
  }

  // Move each point to the middle of its neighbours, along the surface.
  void relax() {
    for (size_t v = 0; v < p.size(); v++) {
      if (locked[v] || around[v].empty()) continue;
      F3 sum{0, 0, 0};
      float all = 0;
      for (int32_t t : around[v]) {
        const Corners c = corners(t);
        const float w = norm3(normal(c));
        sum = sum + (c[0] + c[1] + c[2]) * (w / 3);
        all += w;
      }
      if (all <= 0) continue;
      Surface::Found f = grid.look(p[v]);
      F3 go = sum * (1 / all) - p[v];
      go = go - f.n * dot3(go, f.n);
      for (int k = 0; k < 3; k++, go = go * .4f) {
        const F3 x = onSurface(p[v] + go, size[v], f);
        if (norm3(x - p[v]) > .8f * size[v]) continue;
        float worst = 1, now = 1;
        bool good = true;
        for (int32_t t : around[v]) {
          const Corners c = corners(t);
          Corners d = c;
          for (int i = 0; i < 3; i++)
            if (tri[t][i] == (int32_t)v) d[i] = x;
          worst = min(worst, quality(c));
          now = min(now, quality(d));
          if (!fits(c, d)) {
            good = false;
            break;
          }
        }
        if (!good || (now < worst && now < .4f)) continue;
        p[v] = x;
        size[v] = wanted(x, f);
        break;
      }
    }
  }
};

// Even triangles for a piece that does not cross itself, so that the result does not cross itself either. from: the
// number before of each point that did not move, or -1.
static void makeEven(const Surface& s, vector<F3>& p, vector<array<int32_t, 3>>& tri, vector<int32_t>& from, float detail, int rounds) {
  vector<pair<F3, float>> keep;  // where the triangles stay as they were, because new ones crossed there
  for (int again = 0; again < 7; again++) {
    Remesh work(s, p, tri, detail);
    work.hold(keep);
    work.run(rounds);
    vector<F3> q;
    vector<array<int32_t, 3>> made;
    from.clear();
    work.take(q, made, from);
    const auto hit = Crossings(q, made).find(true);
    if (hit.empty()) {
      p = std::move(q);
      tri = std::move(made);
      return;
    }
    for (int32_t t : hit) {
      const F3 a = q[made[t][0]], b = q[made[t][1]], c = q[made[t][2]];
      keep.push_back({(a + b + c) * (1 / 3.f), max({norm3(a - b), norm3(b - c), norm3(c - a)}) * (1.5f + again)});
    }
  }
  from.resize(p.size());
  iota(from.begin(), from.end(), 0);
}

// Normal, radius and vessel of each point. border marks points that another piece shares; their normals come from
// the place alone, so that both pieces have the same ones.
static void describePoints(const Surface& s, Mesh& m) {
  const L n = m.p.size();
  vector<F3> flat(n, F3{0, 0, 0}), smooth(n);
  for (const auto& t : m.tri) {
    const F3 a = m.p[t[1]] - m.p[t[0]], b = m.p[t[2]] - m.p[t[0]];
    const F3 c{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
    for (int32_t v : t) flat[v] = flat[v] + c;
  }
  m.radius.resize(n), m.vessel.resize(n);
#pragma omp parallel
  {
    Surface::Grid grid(s);
#pragma omp for schedule(static)
    for (L v = 0; v < n; v++) {
      const auto f = grid.look(m.p[v]);
      const F3 u = unit3(flat[v]);
      smooth[v] = (m.border.size() && m.border[v]) || dot3(u, f.n) > .85f ? f.n : u;  // at a crease the nearest vessel changes
      m.radius[v] = f.radius;
      m.vessel[v] = f.piece < 0 ? 0 : (uint32_t)s.strands().vessel[f.piece];
    }
  }
  // the colours change gently where a thin vessel leaves a wide one
  vector<float> sum(n), count(n);
  for (int again = 0; again < 3; again++) {
    fill(sum.begin(), sum.end(), 0.f), fill(count.begin(), count.end(), 0.f);
    for (const auto& t : m.tri)
      for (int k = 0; k < 3; k++) sum[t[k]] += m.radius[t[(k + 1) % 3]], count[t[k]]++;
    for (L v = 0; v < n; v++)
      if (count[v] > 0 && !(m.border.size() && m.border[v])) m.radius[v] = .5f * m.radius[v] + .5f * sum[v] / count[v];
  }
  m.normal.resize(4 * n);
  for (L v = 0; v < n; v++)
    for (int e = 0; e < 4; e++) m.normal[4 * v + e] = e < 3 ? (int8_t)lround(smooth[v][e] * 127) : 0;
}

// Flat triangles between points on a round wall lie inside it, so the vessel would be too thin. This moves the points
// outwards until the wall is on average at the right distance, which keeps the volume and the cross-sections.
static void keepVolume(const Surface& s, vector<F3>& p, const vector<array<int32_t, 3>>& tri) {
  const L n = p.size(), T = tri.size();
  const vector<F3> start = p;
  vector<float> gap(T), weight(T);
  vector<F3> out(n);
#pragma omp parallel
  {
    Surface::Grid grid(s);
    for (int again = 0; again < 3; again++) {
#pragma omp for schedule(static)
      for (L t = 0; t < T; t++) {
        const F3 a = p[tri[t][0]], b = p[tri[t][1]], c = p[tri[t][2]], u = b - a, v = c - a;
        gap[t] = (grid.look((a + b) * .5f).d + grid.look((b + c) * .5f).d + grid.look((c + a) * .5f).d) / 3;
        weight[t] = norm3(F3{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]}) + 1e-12f;
      }
#pragma omp for schedule(static)
      for (L v = 0; v < n; v++) {
        const auto f = grid.look(p[v]);
        out[v] = f.n * -1;
      }
#pragma omp single
      {
        vector<float> sum(n, 0), all(n, 0);
        for (L t = 0; t < T; t++)
          for (int32_t v : tri[t]) sum[v] += gap[t] * weight[t], all[v] += weight[t];
        for (L v = 0; v < n; v++)
          if (all[v] > 0) {
            const F3 to = p[v] + out[v] * (sum[v] / all[v]);
            p[v] = to;
          }
      }
    }
  }
  // not where a triangle would turn over
  for (const auto& t : tri) {
    auto turn = [&](const vector<F3>& q) {
      const F3 u = q[t[1]] - q[t[0]], v = q[t[2]] - q[t[0]];
      return F3{u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
    };
    const F3 a = turn(start), b = turn(p);
    if (dot3(a, b) < .5f * norm3(a) * norm3(b))
      for (int32_t v : t) p[v] = start[v];
  }
  // nor where walls would cross
  for (int again = 0; again < 20; again++) {
    const auto hit = Crossings(p, tri).find();
    if (hit.empty()) break;
    vector<char> back(n, 0);
    for (int32_t t : hit)
      for (int32_t v : tri[t]) back[v] = 1;
    for (int ring = 0; ring < again; ring++) {
      const vector<char> now = back;
      for (const auto& t : tri)
        if (now[t[0]] || now[t[1]] || now[t[2]]) back[t[0]] = back[t[1]] = back[t[2]] = 1;
    }
    for (L v = 0; v < n; v++)
      if (back[v]) p[v] = start[v];
  }
}
