// A smooth surface around the vessels, for display and for 3D files. The graph itself is not changed.
//
// Vessels that run straight on through a junction are joined into strands. Each strand gets a smooth centreline
// and a smooth radius. The surface is where the distance to the nearest strand equals its radius, with a fillet
// where strands of one junction meet. Grid cuts it into triangles: cubes that follow the local radius are divided into
// tetrahedra that fit together without gaps, and the surface crosses each of them in one flat piece. So it is always
// closed, every edge has two triangles, and it never crosses itself. remesh.hpp then makes the triangles even.
// All lengths count voxels.
#pragma once
#include "platform.hpp"
#include <unordered_map>

typedef array<float, 3> F3;
static inline F3 operator+(F3 a, F3 b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}
static inline F3 operator-(F3 a, F3 b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}
static inline F3 operator*(F3 a, float s) {
  return {a[0] * s, a[1] * s, a[2] * s};
}
static inline float dot3(F3 a, F3 b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
static inline float norm3(F3 a) {
  return sqrt(dot3(a, a));
}
static inline F3 unit3(F3 a) {
  float n = norm3(a);
  return n > 1e-12f ? a * (1 / n) : F3{0, 0, 1};
}

struct Strands {
  vector<F3> p;            // points along the strands, one strand after the other
  vector<float> r;         // radius at each point
  vector<L> from;          // first point of each strand, and the end
  vector<int32_t> joint;   // junction whose fillet reaches the point, or -1
  vector<float> reach;     // strength of that fillet, 0 to 1
  vector<int32_t> vessel;  // vessel of the piece that starts at each point
  vector<F3> nodeP;        // the nodes of the graph on the smooth lines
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

// Two vessels that pass close by, without a branch point there, can overlap when both are drawn round. That would make
// a connection that the graph does not have, so both become a little thinner there, which leaves a gap. When they
// overlap by far, they are most likely one vessel that was found twice, and stay together.
// meet holds the points of the strands at each junction.
static void keepApart(Strands& S, const vector<vector<L>>& meet) {
  const L n = S.p.size();
  const float CELL = 4, JOINED = .97f;  // JOINED: the share of the summed radii below which two vessels surely overlap
  auto cellOf = [&](F3 x, int e) { return (int)floor(x[e] / CELL); };
  auto key = [](L x, L y, L z) { return (uint64_t)(x & 0x1fffff) << 42 | (uint64_t)(y & 0x1fffff) << 21 | (uint64_t)(z & 0x1fffff); };
  unordered_map<uint64_t, vector<int32_t>> cells;
  for (L q = 0; q < n; q++) cells[key(cellOf(S.p[q], 0), cellOf(S.p[q], 1), cellOf(S.p[q], 2))].push_back((int32_t)q);
  vector<int32_t> strand(n);
  vector<float> along(n, 0);
  for (size_t l = 0; l + 1 < S.from.size(); l++)
    for (L q = S.from[l]; q < S.from[l + 1]; q++) {
      strand[q] = (int32_t)l;
      if (q > S.from[l]) along[q] = along[q - 1] + norm3(S.p[q] - S.p[q - 1]);
    }
  auto gapOf = [&](L a, L b) { return max(.25f, .25f * min(S.r[a], S.r[b])); };
  auto itself = [&](L a, L b) { return strand[a] == strand[b] && fabs(along[a] - along[b]) < 1.6f * (S.r[a] + S.r[b]) + 2; };

  struct Pair {
    int32_t a, b;  // a < b
    float share;   // distance over the sum of the radii
  };
  vector<Pair> pairs;
  const int threads = omp_get_max_threads();
  vector<vector<Pair>> part(threads);
#pragma omp parallel for schedule(dynamic, 256)
  for (L q = 0; q < n; q++) {
    auto& out = part[omp_get_thread_num()];
    const float far_ = 2 * S.r[q] + gapOf(q, q);
    int lo[3], hi[3];
    for (int e = 0; e < 3; e++) lo[e] = (int)floor((S.p[q][e] - far_) / CELL), hi[e] = (int)floor((S.p[q][e] + far_) / CELL);
    for (int z = lo[2]; z <= hi[2]; z++)
      for (int y = lo[1]; y <= hi[1]; y++)
        for (int x = lo[0]; x <= hi[0]; x++) {
          const auto it = cells.find(key(x, y, z));
          if (it == cells.end()) continue;
          for (int32_t o : it->second) {
            if (S.r[o] > S.r[q] || (S.r[o] == S.r[q] && o >= q)) continue;  // the wider of the two looks for the other
            float share = norm3(S.p[o] - S.p[q]) / (S.r[o] + S.r[q]);
            for (L k : {q - 1, q}) {  // points on wide vessels are far apart, so look between them too
              if (k < 0 || k + 1 >= n || strand[k] != strand[k + 1]) continue;
              const F3 ab = S.p[k + 1] - S.p[k];
              const float t = min(1.f, max(0.f, dot3(S.p[o] - S.p[k], ab) / max(1e-12f, dot3(ab, ab))));
              if (fabs(t - (k == q ? 0 : 1)) > .55f) continue;  // nearer to the other point
              share = min(share, norm3(S.p[o] - S.p[k] - ab * t) / (S.r[o] + S.r[k] * (1 - t) + S.r[k + 1] * t));
            }
            if (share * (S.r[o] + S.r[q]) < S.r[o] + S.r[q] + gapOf(o, q) && !itself(o, q))
              out.push_back({(int32_t)min<L>(o, q), (int32_t)max<L>(o, q), share});
          }
        }
  }
  for (auto& o : part) pairs.insert(pairs.end(), o.begin(), o.end());
  if (pairs.empty()) return;
  sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) { return make_pair(x.a, x.b) < make_pair(y.a, y.b); });

  // Overlapping pairs beside each other belong to one contact. Contacts that reach a branch point are the branches
  // parting there.
  vector<int32_t> group(pairs.size() + 1);
  iota(group.begin(), group.end(), 0);
  auto root = [&](int32_t a) {
    while (group[a] != a) a = group[a] = group[group[a]];
    return a;
  };
  const int32_t branch = (int32_t)pairs.size();
  unordered_map<L, vector<L>> also;
  for (const auto& m : meet)
    for (L a : m)
      for (L b : m)
        if (a != b) also[a].push_back(b);
  auto beside = [&](L q, vector<L>& out) {
    out.assign(1, q);
    if (q > 0 && strand[q - 1] == strand[q]) out.push_back(q - 1);
    if (q + 1 < n && strand[q + 1] == strand[q]) out.push_back(q + 1);
    const auto it = also.find(q);
    if (it != also.end()) out.insert(out.end(), it->second.begin(), it->second.end());
  };
  vector<L> as, bs;
  auto around = [&](size_t k, vector<int32_t>& out) {  // the pairs beside a pair
    out.clear();
    beside(pairs[k].a, as);
    beside(pairs[k].b, bs);
    for (L a : as)
      for (L b : bs) {
        if (a == b || itself(a, b)) {
          out.push_back(branch);
          continue;
        }
        const auto v = make_pair((int32_t)min(a, b), (int32_t)max(a, b));
        const auto it = lower_bound(pairs.begin(), pairs.end(), v,
                                    [](const Pair& p, const pair<int32_t, int32_t>& v) { return make_pair(p.a, p.b) < v; });
        if (it != pairs.end() && it->a == v.first && it->b == v.second) out.push_back((int32_t)(it - pairs.begin()));
      }
  };
  vector<int32_t> next;
  for (size_t k = 0; k < pairs.size(); k++) {
    if (pairs[k].share >= JOINED) continue;
    around(k, next);
    for (int32_t o : next)
      if (o == branch || pairs[o].share < JOINED) {
        const int32_t u = root((int32_t)k), v = root(o);
        if (u != v) group[min(u, v)] = max(u, v);  // the branch points have the highest number
      }
  }
  vector<float> deepest(pairs.size() + 1, 1e9f);
  for (size_t k = 0; k < pairs.size(); k++) deepest[root((int32_t)k)] = min(deepest[root((int32_t)k)], pairs[k].share);
  // steps from a place where the vessels are joined, up to 4: the gap opens gradually from there
  vector<int8_t> steps(pairs.size(), 4);
  for (size_t k = 0; k < pairs.size(); k++) {
    const int32_t g = root((int32_t)k);
    if (g == branch || deepest[g] < .6f) steps[k] = 0;
  }
  for (int now = 1; now < 4; now++)
    for (size_t k = 0; k < pairs.size(); k++) {
      if (steps[k] <= now) continue;
      around(k, next);
      for (int32_t o : next)
        if (o == branch || steps[o] == now - 1) {
          steps[k] = (int8_t)now;
          break;
        }
    }
  vector<float> thin(n, 1);
  for (size_t k = 0; k < pairs.size(); k++) {
    if (!steps[k]) continue;
    const auto& p = pairs[k];
    const float sum = S.r[p.a] + S.r[p.b], f = max(.4f, p.share - gapOf(p.a, p.b) * steps[k] / 4 / sum);
    thin[p.a] = min(thin[p.a], f);
    thin[p.b] = min(thin[p.b], f);
  }
  for (L q = 1; q < n; q++)  // narrows gently
    if (strand[q] == strand[q - 1]) thin[q] = min(thin[q], thin[q - 1] + .15f * (along[q] - along[q - 1]) / S.r[q]);
  for (L q = n - 2; q >= 0; q--)
    if (strand[q] == strand[q + 1]) thin[q] = min(thin[q], thin[q + 1] + .15f * (along[q + 1] - along[q]) / S.r[q]);
  for (L q = 0; q < n; q++) S.r[q] *= thin[q];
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
          if (!taken[a] && !taken[b] && near_[first[i] + a].second != near_[first[i] + b].second && straight > best)
            best = straight, p = a, q = b;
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
  vector<vector<L>> meet(n);  // the points at each junction
  for (L l = 0; l < count; l++)
    for (size_t k = 0; k < lines[l].size(); k++)
      if (degree(lines[l][k]) > 2) {
        const auto& own = kept[l];
        const float x = made[l].node[k];
        L q = min<L>(own.size() - 1, lower_bound(own.begin(), own.end(), (L)x) - own.begin());
        if (q > 0 && fabs(own[q - 1] - x) < fabs(own[q] - x)) q--;
        meet[lines[l][k]].push_back(S.from[l] + q);
      }
  keepApart(S, meet);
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
  vector<F3> p;
  vector<int8_t> normal;  // x, y, z, 0 in 1/127
  vector<float> radius;
  vector<uint32_t> vessel;
  vector<uint8_t> border;  // 1 for a point that the next part of the surface has too, at exactly the same place
  vector<array<int32_t, 3>> tri;
};

class Surface {
 public:
  static constexpr int ROOT = 64, DEPTH = 10;  // side of the largest cells; the smallest are 64 / 2^10

  Surface(Strands s, float fillet) : S(std::move(s)), fillet(fillet) {
    strandOf.resize(S.p.size());
    pieces.resize(S.p.size());
    for (size_t l = 0; l + 1 < S.from.size(); l++)
      for (L q = S.from[l]; q < S.from[l + 1]; q++) strandOf[q] = (int32_t)l;
    for (L q = 0; q + 1 < (L)S.p.size(); q++) {
      if (strandOf[q] != strandOf[q + 1]) continue;
      const F3 ab = S.p[q + 1] - S.p[q];
      const float len = norm3(ab), dr = S.r[q + 1] - S.r[q], sine = len > fabs(dr) + 1e-6f ? -dr / len : 1;
      pieces[q] = {S.p[q], ab, unit3(ab), S.r[q], dr, 1 / max(len, 1e-12f), sine < 1 ? sine / sqrt(1 - sine * sine) : 1e9f};
      const float r = max(S.r[q], S.r[q + 1]), w = r * (2.5f + fillet) + 1;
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

  struct Found {
    float d = 1e9f;
    F3 n{0, 0, 1};
    float radius = 1;
    int32_t piece = -1;
  };

  float distance(F3 x) const {
    const auto it = roots.find(key({(int)floor(x[0] / ROOT), (int)floor(x[1] / ROOT), (int)floor(x[2] / ROOT)}, 0));
    return it == roots.end() ? 1e9f : look(x, it->second.data(), it->second.size()).d;
  }

 private:
  Strands S;
  float fillet;
  // The least fillet, also where vessels meet without a branch point. It fills gaps that are too narrow for the grid, and
  // it is small enough to keep the gap between separate vessels.
  static constexpr float LEAST = .15f;
  vector<int32_t> strandOf;
  struct Piece {
    F3 a, ab, along;
    float r, dr, perLength, slope;  // slope: tangent of the angle at which the wall narrows, 1e9 when one ball holds the other
  };
  vector<Piece> pieces;
  unordered_map<uint64_t, vector<int32_t>> roots;

  static uint64_t key(array<int, 3> c, int depth) {
    uint64_t k = depth;
    for (int e = 0; e < 3; e++) k = k << 20 | (uint32_t)((c[e] + (1 << 19)) & 0xfffff);
    return k;
  }

  // distance to a ball that rolls from one point to the next while its radius changes
  void piece(F3 x, int32_t q, float& d, F3& n, float& radius, float& t) const {
    const Piece& g = pieces[q];
    const F3 ax = x - g.a;
    const float along = dot3(ax, g.along);
    if (g.slope > 1e8f)  // one ball holds the other
      t = g.dr <= 0 ? 0.f : 1.f;
    else
      t = min(1.f, max(0.f, (along - sqrt(max(0.f, dot3(ax, ax) - along * along)) * g.slope) * g.perLength));
    const F3 v = ax - g.ab * t;
    const float far_ = norm3(v);
    radius = g.r + g.dr * t;
    d = far_ - radius;
    n = far_ > 1e-9f ? v * (1 / far_) : F3{0, 0, 1};
  }

  Found look(F3 x, const int32_t* list, size_t size) const {
    struct Near {
      int32_t strand, joint;
      float d, radius, reach;
      F3 n;
      int32_t piece;
    } all[12];
    int count = 0;
    for (const int32_t* at = list; at != list + size; at++) {  // the pieces of a strand stand together in the list
      const int32_t q = *at;
      float d, radius, t;
      F3 n;
      piece(x, q, d, n, radius, t);
      const int32_t s = strandOf[q];
      int k = 0;
      while (k < count && (all[k].strand != s || dot3(all[k].n, n) < -.2f)) k++;  // both sides of a hairpin bend count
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
        const float round = max(+LEAST, a.joint >= 0 && a.joint == b.joint && a.strand != b.strand ? fillet * a.reach * b.reach : 0);
        const float same = dot3(a.n, b.n), turned = a.strand == b.strand ? -.2f - same : 1 - same;
        const float k = round * min(a.radius, b.radius) * min(1.f, max(0.f, turned));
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

 public:
  // Cubes around the surface, made when they are asked for. They depend on the place alone, so two grids that work on
  // neighbouring parts agree on every shared point.
  class Grid {
   public:
    static constexpr float FINE = 1;  // side of the cubes at the surface, as a share of the vessel radius

    explicit Grid(const Surface& s) : s(s) {}

    // distance, normal and radius near the surface
    Found look(F3 x) { return look(x, cell(leaf(x))); }

    // The raw triangles of the surface in the box from lo to hi, given in cubes of the largest size.
    void cut(array<int, 3> lo, array<int, 3> hi, vector<F3>& p, vector<array<int32_t, 3>>& tri) {
      points = &p, triangles = &tri;
      for (int z = lo[2]; z < hi[2]; z++)
        for (int y = lo[1]; y < hi[1]; y++)
          for (int x = lo[0]; x < hi[0]; x++)
            if (s.roots.count(key({x, y, z}, 0))) fill({{x, y, z}, 0});
    }

   private:
    struct Place {
      array<int, 3> c;
      int depth;
    };
    struct Cell {
      const int32_t* list = nullptr;  // the pieces that matter in and around the cube
      int32_t count = 0, close = 0;   // the first ones, close, are all that can count for a point in the cube
      float d = 1e9f;                 // distance from its middle to the nearest vessel without fillets, negative inside
      float low = 1e9f;               // the same less the most that a fillet can add
      // whether the surface can be this near to its middle
      bool nearer(float x) const { return low < x && d > -x; }
      bool wish = false;  // must be split for the vessels in it
      int8_t split = -1;  // is split, for the vessels in it or because a neighbour is much smaller; -1 when not known yet
    };
    typedef array<int, 3> Spot;  // a place in halves of the smallest cube

    const Surface& s;
    // Numbers by key, in one array. A key is never 2^64 - 1.
    template <class K, class V>
    struct Table {
      vector<pair<K, V>> at;
      size_t used = 0;
      static K none() {
        K k;
        memset(&k, 0xff, sizeof k);
        return k;
      }
      static uint64_t mix(uint64_t h) {
        h *= 0x9E3779B97F4A7C15ull;
        return h ^ h >> 32;
      }
      static uint64_t hash(uint64_t k) { return mix(k); }
      static uint64_t hash(const array<uint64_t, 2>& k) { return mix(mix(k[0]) + k[1]); }
      // the place of the key, and whether it is new
      pair<V*, bool> get(const K& k) {
        if (2 * used >= at.size()) {
          vector<pair<K, V>> old(max<size_t>(1024, 2 * at.size()), {none(), V()});
          old.swap(at);
          for (const auto& o : old)
            if (o.first != none()) at[slot(o.first)] = o;
        }
        auto& o = at[slot(k)];
        const bool fresh = o.first != k;
        if (fresh) o.first = k, used++;
        return {&o.second, fresh};
      }
      size_t slot(const K& k) const {
        size_t i = hash(k) & (at.size() - 1);
        while (at[i].first != k && at[i].first != none()) i = (i + 1) & (at.size() - 1);
        return i;
      }
    };
    Table<uint64_t, int32_t> numbers;
    deque<Cell> cells;             // keeps references valid while it grows
    deque<vector<int32_t>> store;  // blocks that hold the lists
    vector<int32_t> found, order;
    vector<float> far_;
    int last = 0;  // depth of the last leaf: the next one is mostly as deep
    Table<uint64_t, float> values;
    Table<array<uint64_t, 2>, int32_t> made;  // the point on each cut edge
    vector<F3>* points = nullptr;
    vector<array<int32_t, 3>>* triangles = nullptr;

    Found look(F3 x, const Cell& c) const { return s.look(x, c.list, c.close); }
    static float side(int depth) { return (float)ROOT / (1 << depth); }
    static Place around(F3 x, int depth) {
      const float w = side(depth);
      return {{(int)floor(x[0] / w), (int)floor(x[1] / w), (int)floor(x[2] / w)}, depth};
    }
    static Place parent(Place a) { return {{a.c[0] >> 1, a.c[1] >> 1, a.c[2] >> 1}, a.depth - 1}; }

    Cell& cell(Place at) {
      const uint64_t k = key(at.c, at.depth);
      {
        const auto [number, fresh] = numbers.get(k);
        if (!fresh) return cells[*number];
        *number = (int32_t)cells.size();
      }
      cells.emplace_back();
      Cell& now = cells.back();
      const float w = side(at.depth), half_ = w * .8661f;
      const F3 mid{(at.c[0] + .5f) * w, (at.c[1] + .5f) * w, (at.c[2] + .5f) * w};
      const int32_t *from = nullptr, *end = nullptr;
      bool allowed = true;
      if (at.depth == 0) {
        const auto r = s.roots.find(k);
        if (r != s.roots.end()) from = r->second.data(), end = from + r->second.size();
      } else {
        const Cell& up = cell(parent(at));
        from = up.list, end = from + up.count;
        allowed = up.wish;
      }
      float finest = 1e9f;
      found.clear(), far_.clear(), order.clear();
      float least = 1e9f;
      for (; from != end; from++) {
        const int32_t q = *from;
        float d, radius, t;
        F3 n;
        s.piece(mid, q, d, n, radius, t);
        const float round = s.S.joint[q] >= 0 || s.S.joint[q + 1] >= 0 ? s.fillet * radius : s.LEAST * radius, reach = 2.7f * half_ + round;
        if (d > reach) continue;
        found.push_back(q);
        far_.push_back(d - round);
        least = min(least, d);
        now.low = min(now.low, d - .35f * round);
        if (fabs(d) < 1.3f * half_ + .3f * round) finest = min(finest, radius);
      }
      if (!found.empty()) {
        if (store.empty() || store.back().size() + found.size() > store.back().capacity()) {
          store.emplace_back();
          store.back().reserve(max<size_t>(1 << 16, found.size()));
        }
        now.list = store.back().data() + store.back().size();
        now.count = (int32_t)found.size();
        for (int close = 1; close >= 0; close--) {
          for (size_t k = 0; k < found.size(); k++)
            if ((far_[k] <= least + 2.05f * half_) == close) order.push_back(found[k]);
          if (close) now.close = (int32_t)order.size();
        }
        store.back().insert(store.back().end(), order.begin(), order.end());
        now.d = least;
      }
      now.wish = allowed && at.depth < DEPTH && now.nearer(1.4f * half_) && (w > FINE * finest || narrow(mid, w, now));
      return now;
    }

    // Whether the cube is too large for a gap between two walls in it, which would then be closed.
    bool narrow(F3 mid, float w, const Cell& c) const {
      float d[40], radius[40], t;
      F3 n[40];
      int count = 0;
      for (int k = 0; k < c.close && count < 40; k++) {
        s.piece(mid, c.list[k], d[count], n[count], radius[count], t);
        if (fabs(d[count]) < 1.3f * w) count++;
      }
      for (int i = 0; i < count; i++)
        for (int j = 0; j < i; j++) {
          const float gap = d[i] + d[j], thin = min(radius[i], radius[j]);
          if (dot3(n[i], n[j]) >= -.3f) continue;
          if (w > .2f * thin && fabs(gap) < .2f * thin) return true;  // or a narrow neck where they just touch
          if (w > .05f * thin && gap > 0 && gap < 1.3f * w &&
              look(mid - (n[i] * d[i] + n[j] * d[j]) * .5f, c).d > 0)  // not filled by a fillet
            return true;
        }
      return false;
    }

    // Cubes that touch differ by one step in size at most.
    bool split(Place at) {
      Cell& me = cell(at);
      if (me.split >= 0) return me.split;
      if (me.wish) return me.split = 1;
      if (at.depth + 1 >= DEPTH) return me.split = 0;
      static const auto beside = [] {
        vector<array<int, 3>> b;
        for (int k = 0; k < 27; k++)
          if (k != 13) b.push_back({k % 3 - 1, k / 3 % 3 - 1, k / 9 - 1});
        return b;
      }();
      auto next = [&](array<int, 3> go) { return Place{{at.c[0] + go[0], at.c[1] + go[1], at.c[2] + go[2]}, at.depth}; };
      // a cube is split only in and next to one that wishes it, so look further only then
      if (none_of(beside.begin(), beside.end(), [&](array<int, 3> go) { return cell(next(go)).wish; })) return me.split = 0;
      for (const auto& go : beside)
        for (int k = 0; k < 8; k++) {  // the parts of the neighbour that touch this cube
          const Place n = next(go);
          array<int, 3> c;
          bool touches = true;
          for (int e = 0; e < 3; e++) {
            const int b = k >> e & 1;
            if ((go[e] == 1 && b) || (go[e] == -1 && !b)) touches = false;
            c[e] = 2 * n.c[e] + b;
          }
          if (touches && split({c, at.depth + 1})) return me.split = 1;
        }
      return me.split = 0;
    }

    // the smallest cube around a place before neighbours are taken into account
    Place leaf(F3 x) {
      Place at = around(x, last);
      while (at.depth > 0 && !cell(parent(at)).wish) at = parent(at);
      while (cell(at).wish) at = around(x, at.depth + 1);
      last = at.depth;
      return at;
    }

    static F3 place(Spot a) {
      const float unit = side(DEPTH) / 2;
      return {a[0] * unit, a[1] * unit, a[2] * unit};
    }
    static uint64_t name(Spot a) {
      uint64_t k = 0;
      for (int e = 0; e < 3; e++) k = k << 21 | (uint32_t)((a[e] + (1 << 20)) & 0x1fffff);
      return k;
    }

    float value(Spot a) {
      const auto [v, fresh] = values.get(name(a));
      if (fresh) {
        const F3 x = place(a);
        const Place at = leaf(x);
        *v = min(look(x, cell(at)).d, 4 * side(at.depth));
      }
      return *v;
    }

    void fill(Place at) {
      const Cell& me = cell(at);
      if (!me.nearer(2.6f * .8661f * side(at.depth))) return;
      if (split(at)) {
        for (int k = 0; k < 8; k++) fill({{2 * at.c[0] + (k & 1), 2 * at.c[1] + (k >> 1 & 1), 2 * at.c[2] + (k >> 2)}, at.depth + 1});
        return;
      }
      const int size = 2 << (DEPTH - at.depth);
      auto middle = [](Place a) {
        const int half_ = 1 << (DEPTH - a.depth);
        return Spot{(2 * a.c[0] + 1) * half_, (2 * a.c[1] + 1) * half_, (2 * a.c[2] + 1) * half_};
      };
      for (int axis = 0; axis < 3; axis++)
        for (int way = 0; way < 2; way++) {
          Place next = at;
          next.c[axis] += way ? 1 : -1;
          if (split(next)) continue;  // the smaller cube makes the tetrahedra between two cubes, or the first of two equal ones
          Place other = next;
          while (other.depth > 0 && !split(parent(other))) other = parent(other);
          if (other.depth == at.depth && next.c < at.c) continue;
          const Spot a = middle(at), b = middle(other);
          const int u = (axis + 1) % 3, t = (axis + 2) % 3;
          Spot corner[4];
          for (int k = 0; k < 4; k++) {
            corner[k] = {at.c[0] * size, at.c[1] * size, at.c[2] * size};
            corner[k][axis] += way * size;
            corner[k][u] += (k == 1 || k == 2) * size;
            corner[k][t] += (k >= 2) * size;
          }
          static const int beside[4][2] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
          for (int k = 0; k < 4; k++) {
            const Spot p = corner[k], q = corner[(k + 1) % 4];
            Place near_ = at, far_ = next;  // the other two cubes at this edge
            near_.c[u] += beside[k][0], near_.c[t] += beside[k][1];
            far_.c[u] += beside[k][0], far_.c[t] += beside[k][1];
            if (at.depth < DEPTH && (split(near_) || split(far_))) {
              const Spot m{(p[0] + q[0]) / 2, (p[1] + q[1]) / 2, (p[2] + q[2]) / 2};
              tetrahedron({a, b, p, m});
              tetrahedron({a, b, m, q});
            } else
              tetrahedron({a, b, p, q});
          }
        }
    }

    void tetrahedron(array<Spot, 4> a) {
      float v[4];
      int inside = 0;
      for (int k = 0; k < 4; k++) inside += (v[k] = value(a[k])) < 0;
      if (inside == 0 || inside == 4) return;
      L e[3][3];
      for (int k = 0; k < 3; k++)
        for (int i = 0; i < 3; i++) e[k][i] = a[k + 1][i] - a[0][i];
      const L turn = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
                     e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
      int o[4], n = 0;  // the corners inside first, in an order that turns the right way
      for (int k = 0; k < 4; k++)
        if (v[k] < 0) o[n++] = k;
      for (int k = 0; k < 4; k++)
        if (v[k] >= 0) o[n++] = k;
      int swaps = turn < 0;
      for (int i = 0; i < 4; i++)
        for (int j = i + 1; j < 4; j++) swaps += o[i] > o[j];
      if (swaps & 1) inside == 3 ? swap(o[0], o[1]) : swap(o[2], o[3]);
      auto on = [&](int i, int j) { return point(a[o[i]], a[o[j]], v[o[i]], v[o[j]]); };
      if (inside == 1)
        add(on(0, 1), on(0, 2), on(0, 3));
      else if (inside == 3)
        add(on(0, 3), on(1, 3), on(2, 3));
      else {
        const int32_t p = on(0, 2), q = on(0, 3), r = on(1, 3), t = on(1, 2);
        const auto& at = *points;
        if (norm3(at[p] - at[r]) <= norm3(at[q] - at[t]))
          add(p, q, r), add(p, r, t);
        else
          add(p, q, t), add(q, r, t);
      }
    }

    void add(int32_t a, int32_t b, int32_t c) { triangles->push_back({a, b, c}); }

    // where the surface cuts an edge from a point inside to one outside
    int32_t point(Spot in, Spot out, float vin, float vout) {
      const auto [number, fresh] = made.get({name(in), name(out)});
      if (fresh) {
        *number = (int32_t)points->size();
        const float w = min(.97f, max(.03f, vin / (vin - vout)));  // away from the corners, where points would coincide
        points->push_back(place(in) * (1 - w) + place(out) * w);
      }
      return *number;
    }
  };
};
