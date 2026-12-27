// A smooth surface around the vessels, for display and for 3D files. The graph itself is not changed.
//
// Vessels that run straight on through a junction are joined into strands. Each strand gets a smooth centreline
// and a smooth radius. The surface is where the distance to the nearest strand equals its radius, with a fillet
// where strands of one junction meet. It is cut into triangles by dual contouring on cells that follow the local
// radius, so thin and thick vessels get the same number of triangles around them, and the mesh has no gaps.
// All lengths count voxels.
#pragma once
#include "platform.hpp"
#include <unordered_map>

typedef array<float, 3> F3;
static inline F3 operator+(F3 a, F3 b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
static inline F3 operator-(F3 a, F3 b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
static inline F3 operator*(F3 a, float s) { return {a[0] * s, a[1] * s, a[2] * s}; }
static inline float dot3(F3 a, F3 b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline float norm3(F3 a) { return sqrt(dot3(a, a)); }
static inline F3 unit3(F3 a) {
  float n = norm3(a);
  return n > 1e-12f ? a * (1 / n) : F3{0, 0, 1};
}

struct Strands {
  vector<F3> p;               // points along the strands, one strand after the other
  vector<float> r;            // radius at each point
  vector<L> from;             // first point of each strand, and the end
  vector<int32_t> joint;      // junction whose fillet reaches the point, or -1
  vector<float> reach;        // strength of that fillet, 0 to 1
  vector<int32_t> vessel;     // vessel of the piece that starts at each point
  vector<F3> nodeP;           // the nodes of the graph on the smooth lines
  vector<float> nodeR;
};

// Gaussian mean along points at equal distances. Beyond an open end the line continues as its own mirror image:
// through the end point for places, so that the end stays, and unturned for radii.
template <class T, class Mirror>
static void alongLine(const vector<T>& v, const vector<float>& sigma, bool closed, vector<T>& out, Mirror mirror) {
  const L n = v.size();
  out.resize(n);
  for (L i = 0; i < n; i++) {
    const float s = sigma[i];
    const L w = min<L>((L)ceil(3 * s), n - 1);
    if (s < .2f || w < 1) {
      out[i] = v[i];
      continue;
    }
    T sum = v[i];
    float all = 1;
    for (L k = 1; k <= w; k++) {
      const float g = exp(-.5f * k * k / (s * s));
      for (L j : {i - k, i + k}) {
        T x;
        if (closed)
          x = v[((j % (n - 1)) + (n - 1)) % (n - 1)];
        else if (j < 0)
          x = mirror(v[0], v[-j]);
        else if (j >= n)
          x = mirror(v[n - 1], v[2 * (n - 1) - j]);
        else
          x = v[j];
        sum = sum + x * g;
        all += g;
      }
    }
    out[i] = sum * (1 / all);
  }
}

// vesselOf gives the vessel of each link, as numbered by the caller. amount 0 keeps the lines as they are.
static Strands makeStrands(const double* pos, const double* rad, I n, const int32_t* edges, L m, const uint32_t* vesselOf, float amount) {
  auto at = [&](I i) { return F3{(float)pos[3 * i], (float)pos[3 * i + 1], (float)pos[3 * i + 2]}; };
  vector<L> first(n + 1, 0);
  for (L e = 0; e < 2 * m; e++) first[edges[e] + 1]++;
  for (I i = 0; i < n; i++) first[i + 1] += first[i];
  vector<pair<I, L>> near_(2 * m);  // neighbour and link
  {
    vector<L> fill(first.begin(), first.end() - 1);
    for (L e = 0; e < m; e++) {
      const I a = edges[2 * e], b = edges[2 * e + 1];
      near_[fill[a]++] = {b, e};
      near_[fill[b]++] = {a, e};
    }
  }
  auto degree = [&](I i) { return first[i + 1] - first[i]; };

  // at each junction, the pairs of links that continue each other best
  auto heading = [&](I i, pair<I, L> go) {  // direction and radius a little way along the vessel
    const float far_ = 2.5f * max(1.f, (float)rad[i]);
    float walked = 0;
    I before = i, here = go.first;
    L link = go.second;
    for (int k = 0; k < 200; k++) {
      walked += norm3(at(here) - at(before));
      if (walked >= far_ || degree(here) != 2) break;
      const auto next = near_[first[here]].second == link ? near_[first[here] + 1] : near_[first[here]];
      before = here;
      here = next.first;
      link = next.second;
    }
    return make_pair(unit3(at(here) - at(i)), max(1e-3f, (float)rad[here]));
  };
  vector<L> onward(2 * m, -1);  // the link that continues each link, at its first and at its second node
  auto end_ = [&](I i, L e) -> L& { return onward[2 * e + (edges[2 * e] == i ? 0 : 1)]; };
  auto join = [&](I i, L a, L b) { end_(i, a) = b, end_(i, b) = a; };
#pragma omp parallel for schedule(dynamic, 1024)
  for (I i = 0; i < n; i++) {
    if (degree(i) == 2 && near_[first[i]].second != near_[first[i] + 1].second) join(i, near_[first[i]].second, near_[first[i] + 1].second);
    if (degree(i) < 3) continue;
    vector<pair<F3, float>> h;
    for (L k = first[i]; k < first[i + 1]; k++) h.push_back(heading(i, near_[k]));
    vector<char> taken(h.size(), 0);
    while (true) {
      float best = .3f;
      size_t p = 0, q = 0;
      for (size_t a = 0; a < h.size(); a++)
        for (size_t b = a + 1; b < h.size(); b++) {
          const float straight = -dot3(h[a].first, h[b].first) - .4f * fabs(log(h[a].second / h[b].second));
          if (!taken[a] && !taken[b] && near_[first[i] + a].second != near_[first[i] + b].second && straight > best) best = straight, p = a, q = b;
        }
      if (p == q) break;
      taken[p] = taken[q] = 1;
      join(i, near_[first[i] + p].second, near_[first[i] + q].second);
    }
  }

  vector<vector<I>> lines;
  vector<vector<L>> links;
  vector<char> used(m, 0);
  auto walk = [&](I start, L link) {
    vector<I> line{start};
    vector<L> own;
    I here = start;
    while (link >= 0 && !used[link]) {
      used[link] = 1;
      own.push_back(link);
      here = edges[2 * link] == here ? edges[2 * link + 1] : edges[2 * link];
      line.push_back(here);
      link = end_(here, link);
    }
    lines.push_back(std::move(line));
    links.push_back(std::move(own));
  };
  for (I i = 0; i < n; i++)
    for (L k = first[i]; k < first[i + 1]; k++) {
      const L e = near_[k].second;
      if (!used[e] && end_(i, e) < 0) walk(i, e);
    }
  for (L e = 0; e < m; e++)
    if (!used[e]) walk(edges[2 * e], e);  // closed loops

  Strands S;
  S.nodeP.resize(n);
  S.nodeR.resize(n);
  for (I i = 0; i < n; i++) S.nodeP[i] = at(i), S.nodeR[i] = (float)rad[i];
  const L count = lines.size();
  struct Line {
    vector<F3> p;
    vector<float> r, node;  // node: place of each graph node, as a point number
    float step;
    bool closed;
  };
  vector<Line> made(count);
  exception_ptr bad;
#pragma omp parallel for schedule(dynamic, 64)
  for (L l = 0; l < count; l++) {
    const auto& line = lines[l];
    Line& o = made[l];
    const size_t K = line.size();
    o.closed = K > 3 && line.front() == line.back() && end_(line[0], links[l].front()) == links[l].back();
    vector<double> s(K, 0);
    for (size_t k = 1; k < K; k++) s[k] = s[k - 1] + norm3(at(line[k]) - at(line[k - 1]));
    const double len = s.back();
    const L N = max<L>(2, (L)ceil(len / .5) + 1);
    o.step = (float)(len / (N - 1));
    o.p.resize(N);
    o.r.resize(N);
    o.node.resize(K);
    // the radius at a junction describes the junction, so take it from beyond the junction
    vector<float> R(K);
    for (size_t k = 0; k < K; k++) R[k] = (float)rad[line[k]];
    auto radiusAt = [&](double x) {
      const size_t j = min<size_t>(K - 1, max<L>(1, upper_bound(s.begin(), s.end(), x) - s.begin()));
      const double w = s[j] > s[j - 1] ? min(1., max(0., (x - s[j - 1]) / (s[j] - s[j - 1]))) : 0;
      return (float)(R[j - 1] * (1 - w) + R[j] * w);
    };
    vector<array<float, 4>> bridges;  // from, to, radius there
    if (amount > 0)
      for (size_t k = 0; k < K; k++) {
        if (degree(line[k]) < 3) continue;
        const double away = min(1.2 * R[k], len / 2), a = s[k] - away, b = s[k] + away;
        const bool left = a >= 0 && k > 0, right = b <= len && k + 1 < K;
        if (!left && !right) continue;
        const float ra = left ? radiusAt(a) : radiusAt(b), rb = right ? radiusAt(b) : radiusAt(a);
        bridges.push_back({(float)max(0., a), (float)min(len, b), min(ra, 1.5f * R[k]), min(rb, 1.5f * R[k])});
      }
    size_t j = 1;
    for (L i = 0; i < N; i++) {
      const double x = min(len, i * (double)o.step);
      while (j + 1 < K && s[j] < x) j++;
      const float w = s[j] > s[j - 1] ? (float)min(1., max(0., (x - s[j - 1]) / (s[j] - s[j - 1]))) : 0;
      o.p[i] = at(line[j - 1]) * (1 - w) + at(line[j]) * w;
      o.r[i] = R[j - 1] * (1 - w) + R[j] * w;
    }
    for (const auto& b : bridges)
      for (L i = max<L>(0, (L)ceil(b[0] / max(o.step, 1e-9f))); i < N && i * o.step <= b[1]; i++) {
        const float w = b[1] > b[0] ? (i * o.step - b[0]) / (b[1] - b[0]) : 0;
        o.r[i] = min(o.r[i], b[2] * (1 - w) + b[3] * w);
      }
    for (size_t k = 0; k < K; k++) o.node[k] = o.step > 0 ? (float)(s[k] / o.step) : 0;
    if (amount > 0 && len > 0) {
      vector<float> width(N), wide(N), r2;
      const float most = (float)len / 6 / o.step;
      auto same = [](float, float v) { return v; };
      for (L i = 0; i < N; i++) wide[i] = min(most, amount * max(2.f, 1.5f * o.r[i]) / o.step);
      alongLine(o.r, wide, o.closed, r2, same);
      for (L i = 0; i < N; i++) width[i] = min(most, amount * max(1.2f, .7f * r2[i]) / o.step);
      vector<F3> once, twice;
      auto turn = [](F3 end, F3 v) { return end * 2 - v; };
      alongLine(o.p, width, o.closed, once, turn);
      alongLine(once, width, o.closed, twice, turn);
      for (L i = 0; i < N; i++) o.p[i] = once[i] * 2 - twice[i];  // keeps the bends from shrinking
      o.r = std::move(r2);
    }
  }
  auto read = [&](const Line& o, float x) {
    const L i = min<L>(o.p.size() - 2, max<L>(0, (L)x));
    const float w = min(1.f, max(0.f, x - i));
    return make_pair(o.p[i] * (1 - w) + o.p[i + 1] * w, o.r[i] * (1 - w) + o.r[i + 1] * w);
  };
  for (L l = 0; l < count; l++)
    for (size_t k = made[l].closed ? 0 : 1; k + 1 < lines[l].size(); k++)
      tie(S.nodeP[lines[l][k]], S.nodeR[lines[l][k]]) = read(made[l], made[l].node[k]);
  for (L l = 0; l < count; l++)  // free ends
    for (size_t k : {(size_t)0, lines[l].size() - 1})
      if (degree(lines[l][k]) == 1) S.nodeR[lines[l][k]] = read(made[l], made[l].node[k]).second;

  // junctions closer together than their radius share one fillet
  vector<I> group(n);
  iota(group.begin(), group.end(), 0);
  function<I(I)> root = [&](I a) {
    while (group[a] != a) a = group[a] = group[group[a]];
    return a;
  };
  for (L l = 0; l < count; l++) {
    I last = -1;
    float lastAt = 0;
    for (size_t k = 0; k < lines[l].size(); k++) {
      const I i = lines[l][k];
      if (degree(i) < 3) continue;
      const float x = made[l].node[k] * made[l].step;
      if (last >= 0 && x - lastAt < max(S.nodeR[i], S.nodeR[last])) {
        const I a = root(i), b = root(last);
        group[max(a, b)] = min(a, b);
      }
      last = i;
      lastAt = x;
    }
  }

  vector<vector<L>> kept(count);
#pragma omp parallel for schedule(dynamic, 64)
  for (L l = 0; l < count; l++) {
    Line& o = made[l];
    const L N = o.p.size();
    // a branch follows the junction it ends in
    if (!o.closed)
      for (int side = 0; side < 2; side++) {
        const I i = side ? lines[l].back() : lines[l].front();
        const L e = side ? N - 1 : 0;
        const F3 move = S.nodeP[i] - o.p[e];
        const float over = max(1.f, min(.5f * (N - 1), 4 * max(1.f, S.nodeR[i]) / max(o.step, 1e-6f)));
        for (L k = 0; k < N && k <= over; k++) {
          const float w = 1 - k / over;
          const L q = side ? N - 1 - k : k;
          o.p[q] = o.p[q] + move * (w * w * (3 - 2 * w));
        }
      }
    kept[l].push_back(0);  // fewer points on thick vessels
    for (L k = 1; k < N - 1; k++)
      if ((k - kept[l].back()) * o.step >= max(.95f, .5f * o.r[k])) kept[l].push_back(k);
    if (kept[l].size() > 1 && (N - 1 - kept[l].back()) * o.step < .25f * o.r[N - 1]) kept[l].pop_back();
    kept[l].push_back(N - 1);
  }
  S.from.push_back(0);
  for (auto& k : kept) S.from.push_back(S.from.back() + k.size());
  const L total = S.from.back();
  S.p.resize(total), S.r.resize(total), S.joint.assign(total, -1), S.reach.assign(total, 0), S.vessel.assign(total, 0);
#pragma omp parallel for schedule(dynamic, 64)
  for (L l = 0; l < count; l++) {
    const Line& o = made[l];
    const auto& line = lines[l];
    struct Mark {
      float at, far_;
      int32_t joint;
    };
    vector<Mark> marks;
    for (size_t k = 0; k < line.size(); k++)
      if (degree(line[k]) > 2) marks.push_back({o.node[k] * o.step, 5 * max(1.f, S.nodeR[line[k]]), (int32_t)root(line[k])});
    size_t link = 0, mk = 0;
    for (L q = S.from[l]; q < S.from[l + 1]; q++) {
      const L k = kept[l][q - S.from[l]];
      S.p[q] = o.p[k];
      S.r[q] = max(.25f, o.r[k]);  // thinner ones would need very small cells
      const L nextK = q + 1 < S.from[l + 1] ? kept[l][q + 1 - S.from[l]] : k;
      while (link + 1 < links[l].size() && o.node[link + 1] < .5f * (k + nextK)) link++;
      S.vessel[q] = (int32_t)vesselOf[links[l][link]];
      if (marks.empty()) continue;
      const float x = k * o.step;
      while (mk + 1 < marks.size() && fabs(marks[mk + 1].at - x) < fabs(marks[mk].at - x)) mk++;
      float far_ = marks[mk].far_;  // the fillet ends half way to the next junction
      if (mk > 0 && x < marks[mk].at && marks[mk - 1].joint != marks[mk].joint) far_ = min(far_, (marks[mk].at - marks[mk - 1].at) / 2);
      if (mk + 1 < marks.size() && x > marks[mk].at && marks[mk + 1].joint != marks[mk].joint)
        far_ = min(far_, (marks[mk + 1].at - marks[mk].at) / 2);
      const float w = max(0.f, 1 - fabs(x - marks[mk].at) / max(far_, 1e-6f));
      S.joint[q] = marks[mk].joint;
      S.reach[q] = w * w * (3 - 2 * w);
    }
  }
  return S;
}

// The nodes of each vessel in order, from one junction or end to the next. from holds where each vessel starts, and the end.
static void vesselPaths(I n, const int32_t* edges, L m, vector<int32_t>& nodes, vector<L>& from) {
  vector<L> first(n + 1, 0), link(2 * m);
  for (L e = 0; e < 2 * m; e++) first[edges[e] + 1]++;
  for (I i = 0; i < n; i++) first[i + 1] += first[i];
  vector<L> fill(first.begin(), first.end() - 1);
  for (L e = 0; e < 2 * m; e++) link[fill[edges[e]]++] = e / 2;
  vector<char> used(m, 0);
  from.push_back(0);
  auto walk = [&](I here, L e) {
    nodes.push_back(here);
    while (true) {
      used[e] = 1;
      here = edges[2 * e] == here ? edges[2 * e + 1] : edges[2 * e];
      nodes.push_back(here);
      if (first[here + 1] - first[here] != 2) break;
      const L a = link[first[here]], b = link[first[here] + 1];
      e = a == e ? b : a;
      if (used[e]) break;
    }
    from.push_back((L)nodes.size());
  };
  for (int loops = 0; loops < 2; loops++)  // the second pass finds loops without a junction
    for (I i = 0; i < n; i++)
      if (loops || first[i + 1] - first[i] != 2)
        for (L k = first[i]; k < first[i + 1]; k++)
          if (!used[link[k]]) walk(i, link[k]);
}

struct Mesh {
  vector<float> p;         // x, y, z
  vector<int8_t> normal;   // x, y, z, 0 in 1/127
  vector<float> radius;
  vector<uint32_t> vessel;
  vector<uint64_t> cell;   // equal for the same point in two tiles
  vector<uint32_t> tri;
};

class Surface {
 public:
  static constexpr int ROOT = 64, DEPTH = 9;  // side of the largest cells; the smallest are 64 / 2^9

  Surface(Strands s, float fillet) : S(std::move(s)), fillet(fillet) {
    strandOf.resize(S.p.size());
    for (size_t l = 0; l + 1 < S.from.size(); l++)
      for (L q = S.from[l]; q < S.from[l + 1]; q++) strandOf[q] = (int32_t)l;
    for (L q = 0; q + 1 < (L)S.p.size(); q++) {
      if (strandOf[q] != strandOf[q + 1]) continue;
      const float r = max(S.r[q], S.r[q + 1]), w = r * (1 + fillet) + 1;
      array<int, 3> lo, hi;
      for (int e = 0; e < 3; e++) {
        lo[e] = (int)floor((min(S.p[q][e], S.p[q + 1][e]) - w) / ROOT);
        hi[e] = (int)floor((max(S.p[q][e], S.p[q + 1][e]) + w) / ROOT);
      }
      for (int z = lo[2]; z <= hi[2]; z++)
        for (int y = lo[1]; y <= hi[1]; y++)
          for (int x = lo[0]; x <= hi[0]; x++) roots[key({x, y, z}, 0)].push_back((int32_t)q);
    }
  }

  const Strands& strands() const { return S; }

  // The part of the surface in the box from lo to hi, given in cells of the largest size.
  Mesh mesh(array<int, 3> lo, array<int, 3> hi, float detail) const {
    Tile t{*this, detail};
    for (int z = lo[2]; z < hi[2]; z++)
      for (int y = lo[1]; y < hi[1]; y++)
        for (int x = lo[0]; x < hi[0]; x++)
          if (roots.count(key({x, y, z}, 0))) t.fill({x, y, z}, 0);
    return std::move(t.out);
  }

  // The boxes of side cells of the largest size that the surface may touch: x, y, z of each and its widest radius.
  pair<vector<int32_t>, vector<float>> tiles(int side) const {
    unordered_map<uint64_t, size_t> seen;
    pair<vector<int32_t>, vector<float>> out;
    for (const auto& [k, list] : roots) {
      array<int, 3> c;
      for (int e = 0; e < 3; e++) c[e] = (int)floor(((int)(k >> 20 * (2 - e) & 0xfffff) - (1 << 19)) / (double)side);
      float wide = 0;
      for (int32_t q : list) wide = max(wide, max(S.r[q], S.r[q + 1]));
      const auto [it, fresh] = seen.emplace(key(c, 0), out.second.size());
      if (fresh) {
        for (int e = 0; e < 3; e++) out.first.push_back(c[e]);
        out.second.push_back(wide);
      } else
        out.second[it->second] = max(out.second[it->second], wide);
    }
    return out;
  }

  float distance(F3 x) const {
    const auto it = roots.find(key({(int)floor(x[0] / ROOT), (int)floor(x[1] / ROOT), (int)floor(x[2] / ROOT)}, 0));
    return it == roots.end() ? 1e9f : look(x, it->second).d;
  }

 private:
  Strands S;
  float fillet;
  vector<int32_t> strandOf;
  unordered_map<uint64_t, vector<int32_t>> roots;

  struct Found {
    float d = 1e9f;
    F3 n{0, 0, 1};
    float radius = 1;
    int32_t piece = -1;
  };

  static uint64_t key(array<int, 3> c, int depth) {
    uint64_t k = depth;
    for (int e = 0; e < 3; e++) k = k << 20 | (uint32_t)((c[e] + (1 << 19)) & 0xfffff);
    return k;
  }

  // distance to a ball that rolls from one point to the next while its radius changes
  void piece(F3 x, int32_t q, float& d, F3& n, float& radius, float& t) const {
    const F3 a = S.p[q], ab = S.p[q + 1] - a, ax = x - a;
    const float ra = S.r[q], rb = S.r[q + 1], len = norm3(ab);
    if (len <= fabs(ra - rb) + 1e-6f)
      t = ra >= rb ? 0.f : 1.f;
    else {
      const float along = dot3(ax, ab) / len, s = (ra - rb) / len, c = sqrt(1 - s * s);
      const float up = sqrt(max(0.f, dot3(ax, ax) - along * along));
      t = min(1.f, max(0.f, (along - up * s / c) / len));
    }
    const F3 v = ax - ab * t;
    const float far_ = norm3(v);
    radius = ra + (rb - ra) * t;
    d = far_ - radius;
    n = far_ > 1e-9f ? v * (1 / far_) : F3{0, 0, 1};
  }

  Found look(F3 x, const vector<int32_t>& list) const {
    struct Near {
      int32_t strand, joint;
      float d, radius, reach;
      F3 n;
      int32_t piece;
    } all[12];
    int count = 0;
    for (int32_t q : list) {  // the pieces of a strand stand together in the list
      float d, radius, t;
      F3 n;
      piece(x, q, d, n, radius, t);
      const int32_t s = strandOf[q];
      int k = 0;
      while (k < count && all[k].strand != s) k++;
      if (k == count) {
        if (count < 12)
          count++;
        else {  // keep the nearest
          k = 0;
          for (int i = 1; i < 12; i++)
            if (all[i].d > all[k].d) k = i;
          if (all[k].d <= d) continue;
        }
      } else if (all[k].d <= d)
        continue;
      const bool same = S.joint[q] == S.joint[q + 1];
      const float w = same ? S.reach[q] * (1 - t) + S.reach[q + 1] * t : t < .5f ? S.reach[q] * (1 - 2 * t) : S.reach[q + 1] * (2 * t - 1);
      all[k] = {s, same || t < .5f ? S.joint[q] : S.joint[q + 1], d, radius, w, n, q};
    }
    Found f;
    int best = -1;
    for (int k = 0; k < count; k++)
      if (all[k].d < f.d) f.d = all[k].d, best = k;
    if (best < 0) return f;
    f.n = all[best].n;
    f.radius = all[best].radius;
    f.piece = all[best].piece;
    // a fillet only where two strands of a junction meet at an angle, so a vessel does not swell where it runs on
    float sum = 0;
    F3 turn{0, 0, 0};
    float wide = 0;
    const float least = f.d;
    for (int i = 0; i < count; i++)
      for (int j = i + 1; j < count; j++) {
        const Near &a = all[i], &b = all[j];
        if (a.joint < 0 || a.joint != b.joint) continue;
        const float k = fillet * min(a.radius, b.radius) * a.reach * b.reach * min(1.f, max(0.f, 1 - dot3(a.n, b.n)));
        const float h = k > 1e-6f ? 1 - fabs(a.d - b.d) / k : 0;
        if (h <= 0) continue;
        const float gain = least - (min(a.d, b.d) - h * h * k / 4);
        if (gain <= 0) continue;
        const float g4 = gain * gain * gain * gain, other = h / 2;  // share of the farther strand
        sum += g4;
        wide += (a.d < b.d ? a.radius * (1 - other) + b.radius * other : b.radius * (1 - other) + a.radius * other) * g4;
        turn = turn + (a.d < b.d ? a.n * (1 - other) + b.n * other : b.n * (1 - other) + a.n * other) * g4;
      }
    if (sum > 0) {
      f.d = least - sqrt(sqrt(sum));
      f.n = unit3(turn);
      f.radius = wide / sum;
    }
    return f;
  }

  struct Tile {
    const Surface& s;
    float detail;
    Mesh out;
    struct Cell {
      bool split = false;
      vector<int32_t> list;
      int64_t vertex = -1;
      bool full = false;
    };
    unordered_map<uint64_t, Cell> cells;

    static float side(int depth) { return (float)ROOT / (1 << depth); }

    // The cell at this place. It is split until it is empty or fine enough for the vessels in it.
    Cell& cell(array<int, 3> c, int depth) {
      const uint64_t k = key(c, depth);
      const auto it = cells.find(k);
      if (it != cells.end()) return it->second;
      const float w = side(depth), half_ = w * .8661f;
      const F3 mid{(c[0] + .5f) * w, (c[1] + .5f) * w, (c[2] + .5f) * w};
      Cell now;
      const vector<int32_t>* from = nullptr;
      if (depth == 0) {
        const auto r = s.roots.find(k);
        if (r != s.roots.end()) from = &r->second;
      } else
        from = &cell({c[0] >> 1, c[1] >> 1, c[2] >> 1}, depth - 1).list;
      float finest = 1e9f;
      if (from)
        for (int32_t q : *from) {
          float d, radius, t;
          F3 n;
          s.piece(mid, q, d, n, radius, t);
          if (d > 2.5f * half_ + s.fillet * radius) continue;
          now.list.push_back(q);
          if (fabs(d) < 1.3f * half_ + .3f * s.fillet * radius) finest = min(finest, radius);
        }
      if (finest < 1e9f) {
        const float d = s.look(mid, now.list).d;
        if (fabs(d) < 1.4f * half_ && w > detail * finest && depth < DEPTH)
          now.split = true;
        else
          now.full = fabs(d) < 1.4f * half_;
      }
      return cells.emplace(k, std::move(now)).first->second;
    }

    void fill(array<int, 3> c, int depth) {
      Cell& me = cell(c, depth);
      if (me.split) {
        for (int k = 0; k < 8; k++) fill({2 * c[0] + (k & 1), 2 * c[1] + (k >> 1 & 1), 2 * c[2] + (k >> 2)}, depth + 1);
        return;
      }
      if (me.full) faces(c, depth);
    }

    struct Place {
      array<int, 3> c;
      int depth;
      bool operator==(const Place& o) const { return c == o.c && depth == o.depth; }
    };

    // the cell that holds the middle of an edge, on one side of it; positions in halves of a cell of this depth
    Place find(array<int, 3> twice, array<int, 3> toward, int depth) {
      Place p;
      for (int e = 0; e < 3; e++) p.c[e] = (twice[e] + (toward[e] < 0 ? -1 : 0)) >> 1;
      p.depth = depth;
      // start from the largest cell and go down
      for (int d = 0; d < depth; d++) {
        const array<int, 3> up{p.c[0] >> (depth - d), p.c[1] >> (depth - d), p.c[2] >> (depth - d)};
        if (!cell(up, d).split) return {up, d};
      }
      if (cell(p.c, depth).split) p.depth = depth + 1;  // finer cells own this edge
      return p;
    }

    void faces(array<int, 3> c, int depth) {
      const float w = side(depth);
      float v[8];
      // unordered_map keeps references valid while it grows
      const vector<int32_t>& list = cell(c, depth).list;
      for (int k = 0; k < 8; k++) v[k] = s.look({(c[0] + (k & 1)) * w, (c[1] + (k >> 1 & 1)) * w, (c[2] + (k >> 2)) * w}, list).d;
      for (int axis = 0; axis < 3; axis++)
        for (int e = 0; e < 4; e++) {
          const int u = (axis + 1) % 3, t = (axis + 2) % 3;
          const int a = (e & 1) << u | (e >> 1) << t, b = a | 1 << axis;
          if ((v[a] < 0) == (v[b] < 0)) continue;
          array<int, 3> twice{2 * c[0], 2 * c[1], 2 * c[2]};
          twice[axis] += 1;
          twice[u] += 2 * (e & 1);
          twice[t] += 2 * (e >> 1);
          Place round[4];
          bool mine = true;
          for (int k = 0; k < 4 && mine; k++) {
            static const int go[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
            array<int, 3> toward{1, 1, 1};
            toward[u] = go[k][0];
            toward[t] = go[k][1];
            round[k] = find(twice, toward, depth);
            // the finest cells around an edge draw its face, and the first of them does it
            if (round[k].depth > depth || (round[k].depth == depth && round[k].c < c)) mine = false;
          }
          if (!mine) continue;
          int64_t q[4];
          for (int k = 0; k < 4; k++) q[k] = vertex(round[k]);
          if (v[a] >= 0) swap(q[1], q[3]);
          const bool other = gap(q[0], q[2]) > gap(q[1], q[3]);
          const int order[2][6] = {{0, 1, 2, 0, 2, 3}, {0, 1, 3, 1, 2, 3}};
          for (int k = 0; k < 6; k += 3) {
            const int64_t x = q[order[other][k]], y = q[order[other][k + 1]], z = q[order[other][k + 2]];
            if (x == y || y == z || z == x) continue;
            for (int64_t i : {x, y, z}) out.tri.push_back((uint32_t)i);
          }
        }
    }

    float gap(int64_t a, int64_t b) const {
      float d = 0;
      for (int e = 0; e < 3; e++) d += (out.p[3 * a + e] - out.p[3 * b + e]) * (out.p[3 * a + e] - out.p[3 * b + e]);
      return d;
    }

    int64_t vertex(const Place& at) {
      Cell& me = cell(at.c, at.depth);
      if (me.vertex >= 0) return me.vertex;
      const float w = side(at.depth);
      const F3 low{at.c[0] * w, at.c[1] * w, at.c[2] * w};
      float v[8];
      F3 corner[8];
      for (int k = 0; k < 8; k++) {
        corner[k] = low + F3{(k & 1) * w, (k >> 1 & 1) * w, (k >> 2) * w};
        v[k] = s.look(corner[k], me.list).d;
      }
      F3 sum{0, 0, 0};
      int hits = 0;
      for (int k = 0; k < 8; k++)
        for (int e = 0; e < 3; e++) {
          const int o = k | 1 << e;
          if (o == k || (v[k] < 0) == (v[o] < 0)) continue;
          sum = sum + corner[k] + (corner[o] - corner[k]) * (v[k] / (v[k] - v[o]));
          hits++;
        }
      F3 x = hits ? sum * (1.f / hits) : low + F3{w / 2, w / 2, w / 2};
      Found f;
      for (int k = 0; k < 4; k++) {  // move it onto the surface
        f = s.look(x, me.list);
        if (k == 3 || f.d > w) break;
        F3 to = x - f.n * f.d;
        for (int e = 0; e < 3; e++) to[e] = min(low[e] + w, max(low[e], to[e]));
        x = to;
      }
      me.vertex = (int64_t)out.radius.size();
      for (int e = 0; e < 3; e++) out.p.push_back(x[e]), out.normal.push_back((int8_t)lround(f.n[e] * 127));
      out.normal.push_back(0);
      out.radius.push_back(f.radius);
      out.vessel.push_back(f.piece < 0 ? 0 : (uint32_t)s.S.vessel[f.piece]);
      out.cell.push_back(key(at.c, at.depth));
      return me.vertex;
    }
  };
};
