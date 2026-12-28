// Finds triangles of a mesh that pass through each other.
#pragma once
#include "platform.hpp"

class Crossings {
 public:
  Crossings(const vector<array<float, 3>>& p, const vector<array<int32_t, 3>>& tri) : p(p), tri(tri) {
    const L n = tri.size();
    order.resize(n);
    iota(order.begin(), order.end(), 0);
    boxes.resize(n);
    for (L t = 0; t < n; t++) {
      Box b;
      for (int32_t v : tri[t]) b.add(p[v]);
      boxes[t] = b;
    }
    if (n) build(0, n);
  }

  // the numbers of the triangles that cross another one; alone: use this thread only
  vector<int32_t> find(bool alone = false) const {
    const L n = tri.size();
    vector<char> hit(n, 0);
#pragma omp parallel for schedule(dynamic, 1024) if (!alone)
    for (L t = 0; t < n; t++) {
      int stack[128], top = 0;
      stack[top++] = 0;
      while (top) {
        const Node& a = nodes[stack[--top]];
        if (!a.box.meets(boxes[t])) continue;
        if (a.next >= 0) {
          stack[top++] = a.next;
          stack[top++] = a.next + 1;
          continue;
        }
        for (L k = a.from; k < a.to; k++) {
          const int32_t o = order[k];
          if (o != t && boxes[o].meets(boxes[t]) && cross((int32_t)t, o)) hit[t] = 1;  // the other one finds this one too
        }
      }
    }
    vector<int32_t> out;
    for (L t = 0; t < n; t++)
      if (hit[t]) out.push_back((int32_t)t);
    return out;
  }

 private:
  struct Box {
    array<float, 3> lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    void add(const array<float, 3>& x) {
      for (int e = 0; e < 3; e++) lo[e] = min(lo[e], x[e]), hi[e] = max(hi[e], x[e]);
    }
    bool meets(const Box& o) const {
      for (int e = 0; e < 3; e++)
        if (lo[e] > o.hi[e] || o.lo[e] > hi[e]) return false;
      return true;
    }
  };
  struct Node {
    Box box;
    L from, to;
    int next = -1;  // the first of its two parts
  };
  const vector<array<float, 3>>& p;
  const vector<array<int32_t, 3>>& tri;
  vector<int32_t> order;
  vector<Box> boxes;
  vector<Node> nodes;

  void build(L from, L to) {
    nodes.push_back({Box(), from, to});
    for (size_t k = 0; k < nodes.size(); k++) {
      const L a = nodes[k].from, b = nodes[k].to;
      Box box;
      for (L i = a; i < b; i++) box.add(boxes[order[i]].lo), box.add(boxes[order[i]].hi);
      nodes[k].box = box;
      if (b - a <= 6) continue;
      int e = 0;
      for (int i = 1; i < 3; i++)
        if (box.hi[i] - box.lo[i] > box.hi[e] - box.lo[e]) e = i;
      const L mid = (a + b) / 2;
      nth_element(order.begin() + a, order.begin() + mid, order.begin() + b, [&](int32_t x, int32_t y) {
        return make_pair(boxes[x].lo[e] + boxes[x].hi[e], x) < make_pair(boxes[y].lo[e] + boxes[y].hi[e], y);
      });
      nodes[k].next = (int)nodes.size();
      nodes.push_back({Box(), a, mid});
      nodes.push_back({Box(), mid, b});
    }
  }

  typedef array<double, 3> D;
  D at(int32_t v) const { return {p[v][0], p[v][1], p[v][2]}; }
  // six times the volume of a tetrahedron
  static double volume(const D& a, const D& b, const D& c, const D& d) {
    const double x[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]}, y[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]},
                 z[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
    return x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) + x[2] * (y[0] * z[1] - y[1] * z[0]);
  }
  bool pierces(int32_t u, int32_t v, const array<int32_t, 3>& t) const {
    const D a = at(u), b = at(v), x = at(t[0]), y = at(t[1]), z = at(t[2]);
    const double from = volume(x, y, z, a), to = volume(x, y, z, b);
    if ((from > 0) == (to > 0) || from == 0 || to == 0) return false;
    const double i = volume(a, b, x, y), j = volume(a, b, y, z), k = volume(a, b, z, x);
    return (i > 0 && j > 0 && k > 0) || (i < 0 && j < 0 && k < 0);
  }
  bool cross(int32_t s, int32_t t) const {
    const auto &a = tri[s], &b = tri[t];
    auto in = [](int32_t v, const array<int32_t, 3>& t) { return v == t[0] || v == t[1] || v == t[2]; };
    int common = 0;
    for (int32_t v : a) common += in(v, b);
    if (common > 1) return false;
    for (int k = 0; k < 3; k++) {  // an edge that starts at a shared point cannot pierce the other triangle
      const int32_t u = a[k], v = a[(k + 1) % 3], x = b[k], y = b[(k + 1) % 3];
      if (!in(u, b) && !in(v, b) && pierces(u, v, b)) return true;
      if (!in(x, a) && !in(y, a) && pierces(x, y, a)) return true;
    }
    return false;
  }
};
