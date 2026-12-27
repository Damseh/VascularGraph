// Volumes larger than memory: build and contract the graph block by block, then join by voxel ownership.
//
//   1. The volume is split into cores of side `core`. Each core is read from disk with a margin (`halo`) around it.
//   2. The two-level start and `steps`-1 contraction steps run on core + halo. Contraction is local (each node
//      is held near its place by the speed term), so nodes well inside the halo move as in a whole-volume run.
//   3. Every voxel belongs to exactly one core. A block keeps only the nodes that hold voxels it owns, and links
//      between nodes are taken from links between owned voxels. Links that cross a core face are found from the
//      voxel pair on the two sides, never from distances between nodes. Connected parts are therefore exactly
//      those of the whole voxel graph, for any halo.
//   4. Two nodes that were linked across a face and lie within half a voxel are copies of one node and are united.
//   5. The joined graph, now far smaller than the voxel graph, goes through the ordinary contraction loop and
//      refinement in memory.
//   6. Recentring, the radius and the search for lost branches run block by block again, because they need the volume.
//      Their margin grows with the vessels in the block, so that a vessel is never cut by it near the core.
#pragma once
#include "volume.hpp"
struct BlockOptions {
  int core = 96, halo = 24, steps = 3, workers = 4;
  bool centre = true, detail = true;
  DetailOptions d;
};
struct BlockTimes {
  double blocks = 0, join = 0, loop = 0, refine = 0, centre = 0, detail = 0;
  int recovered = 0, pruned = 0, placed = 0, crossings = 0;
  I joined = 0;
  L voxels = 0;
  int count = 0;
};
struct Block {
  int lo[3], hi[3], a[3], b[3];
};  // core, and core + halo
static vector<Block> makeBlocks(const Volume& V, int core, int halo) {
  vector<Block> o;
  int n[3];
  for (int e = 0; e < 3; e++) n[e] = max(1, (int)lround((double)V.N[e] / core));
  for (int i = 0; i < n[0]; i++)
    for (int j = 0; j < n[1]; j++)
      for (int k = 0; k < n[2]; k++) {
        Block b;
        int q[3] = {i, j, k};
        for (int e = 0; e < 3; e++) {
          b.lo[e] = (L)V.N[e] * q[e] / n[e];
          b.hi[e] = (L)V.N[e] * (q[e] + 1) / n[e];
          b.a[e] = max(0, b.lo[e] - halo);
          b.b[e] = min(V.N[e], b.hi[e] + halo);
        }
        o.push_back(b);
      }
  return o;
}
struct Piece {
  vector<P> x;
  vector<float> r;
  vector<pair<I, I>> in;
  vector<pair<L, I>> shell;
  vector<pair<I, L>> cross;
  L voxels = 0;
};  // shell: owned voxels at a core face; cross: links to voxels owned elsewhere
static void contractBlock(const Volume& V, const Block& b, const StartOptions& so, int sweeps, int minp, const BlockOptions& bo,
                          const Contract& par, Piece& out) {
  vector<uint8_t> s;
  V.read(b.a, b.b, s);
  int N[3];
  for (int e = 0; e < 3; e++) N[e] = b.b[e] - b.a[e];
  auto core = [&](const P& p) {
    for (int e = 0; e < 3; e++) {
      int q = (int)p[e] + b.a[e];
      if (q < b.lo[e] || q >= b.hi[e]) return false;
    }
    return true;
  };
  bool any = false;
  for (int i = b.lo[0] - b.a[0]; i < b.hi[0] - b.a[0] && !any; i++)
    for (int j = b.lo[1] - b.a[1]; j < b.hi[1] - b.a[1] && !any; j++)
      any = memchr(&s[((L)i * N[1] + j) * N[2] + b.lo[2] - b.a[2]], 1, b.hi[2] - b.lo[2]) != nullptr;
  if (!any) return;
  Trace tr;
  for (int e = 0; e < 3; e++) {
    tr.cut[2 * e] = b.a[e] > 0;
    tr.cut[2 * e + 1] = b.b[e] < V.N[e];
  }
  G g;
  StartTimes T;
  int li = 0;
  twoLevelStart(s.data(), N[0], N[1], N[2], so, 1, sweeps, minp, par, g, T, li, &tr);
  vector<uint8_t>().swap(s);
  // follow every voxel through the next steps; a node left without links is set aside, not lost
  vector<I> cur(g.n());
  iota(cur.begin(), cur.end(), 0);
  vector<P> px = g.x;
  vector<double> pr = g.r;
  vector<char> dead(g.n(), 0);
  for (int k = 1; k < bo.steps; k++) {
    vector<I> drop, to;
    dropiso(g, &drop);
    if (g.n() == 0) break;
    contract(g, par.speed, par.pd, par.pm, par.thr, li, &to);
#pragma omp parallel for
    for (I i = 0; i < (I)cur.size(); i++)
      if (!dead[i]) {
        I q = drop[cur[i]];
        if (q < 0) {
          dead[i] = 1;
          continue;
        }
        cur[i] = to[q];
        px[i] = g.x[cur[i]];
        pr[i] = g.r[cur[i]];
      }
  }
  // number the nodes that hold owned voxels
  const G& v = tr.voxel;
  vector<I> id(g.n() + cur.size(), -1);
  auto key = [&](I u) {
    I i = tr.node[u];
    return dead[i] ? g.n() + i : cur[i];
  };
  auto add = [&](I u) {
    I k = key(u);
    if (id[k] < 0) {
      id[k] = out.x.size();
      P p = px[tr.node[u]];
      for (int e = 0; e < 3; e++) p[e] += b.a[e];
      out.x.push_back(p);
      out.r.push_back(pr[tr.node[u]]);
    }
    return id[k];
  };
  for (I u = 0; u < v.n(); u++) {
    if (!core(v.x[u])) continue;
    out.voxels++;
    I a = add(u);
    bool face = false;
    for (L k = v.o[u]; k < v.o[u + 1]; k++) {
      I w = v.a[k];
      if (core(v.x[w])) {
        if (w > u) {
          I c = add(w);
          if (c != a) out.in.push_back({min(a, c), max(a, c)});
        }
      } else {
        face = true;
        const P& q = v.x[w];
        out.cross.push_back({a, (((L)q[0] + b.a[0]) * V.N[1] + (L)q[1] + b.a[1]) * V.N[2] + (L)q[2] + b.a[2]});
      }
    }
    if (face) {
      const P& q = v.x[u];
      out.shell.push_back({(((L)q[0] + b.a[0]) * V.N[1] + (L)q[1] + b.a[1]) * V.N[2] + (L)q[2] + b.a[2], a});
    }
  }
  sort(out.in.begin(), out.in.end());
  out.in.erase(unique(out.in.begin(), out.in.end()), out.in.end());
  out.in.shrink_to_fit();
  out.x.shrink_to_fit();
  out.r.shrink_to_fit();
  sort(out.cross.begin(), out.cross.end());
  out.cross.erase(unique(out.cross.begin(), out.cross.end()), out.cross.end());
  out.cross.shrink_to_fit();
}
static void joinBlocks(vector<Piece>& p, G& g) {
  vector<I> base(p.size() + 1, 0);
  size_t ns = 0;
  for (size_t i = 0; i < p.size(); i++) {
    base[i + 1] = base[i] + p[i].x.size();
    ns += p[i].shell.size();
  }
  vector<pair<L, I>> shell;
  shell.reserve(ns);
  for (size_t i = 0; i < p.size(); i++) {
    for (auto& s : p[i].shell) shell.push_back({s.first, s.second + base[i]});
    vector<pair<L, I>>().swap(p[i].shell);
  }
  parallelSort(shell.begin(), shell.end());
  const I n = base.back();
  vector<P> x(n);
  vector<float> r(n);
  vector<I> up(n);
  iota(up.begin(), up.end(), 0);
  auto root = [&](I a) {
    while (up[a] != a) a = up[a] = up[up[a]];
    return a;
  };
  for (size_t i = 0; i < p.size(); i++) {
    copy(p[i].x.begin(), p[i].x.end(), x.begin() + base[i]);
    copy(p[i].r.begin(), p[i].r.end(), r.begin() + base[i]);
    vector<P>().swap(p[i].x);
    vector<float>().swap(p[i].r);
  }
  vector<pair<I, I>> e;
  for (size_t i = 0; i < p.size(); i++) {
    for (auto& c : p[i].cross) {
      auto f = lower_bound(shell.begin(), shell.end(), make_pair(c.second, (I)-1));
      if (f == shell.end() || f->first != c.second) fail("internal error: a voxel at a block face has no owner");
      I a = c.first + base[i], b = f->second;
      double d = 0;
      for (int q = 0; q < 3; q++) d += (x[a][q] - x[b][q]) * (x[a][q] - x[b][q]);
      if (d < .25) {
        a = root(a);
        b = root(b);
        if (a != b) up[max(a, b)] = min(a, b);
      } else
        e.push_back({a, b});
    }
    vector<pair<I, L>>().swap(p[i].cross);
  }
  vector<I> id(n, -1), cnt;
  I m = 0;
  for (I i = 0; i < n; i++) {
    I a = root(i);
    if (id[a] < 0) {
      id[a] = m++;
      g.x.push_back(P{});
      g.r.push_back(0);
      cnt.push_back(0);
    }
    id[i] = id[a];
    for (int q = 0; q < 3; q++) g.x[id[a]][q] += x[i][q];
    g.r[id[a]] = max(g.r[id[a]], (double)r[i]);
    cnt[id[a]]++;
  }
  for (I i = 0; i < m; i++)
    for (auto& q : g.x[i]) q /= cnt[i];
  vector<P>().swap(x);
  vector<pair<I, I>> E;
  auto put = [&](I a, I b) {
    a = id[a];
    b = id[b];
    if (a != b) {
      E.push_back({a, b});
      E.push_back({b, a});
    }
  };
  for (auto& q : e) put(q.first, q.second);
  vector<pair<I, I>>().swap(e);
  for (size_t i = 0; i < p.size(); i++) {
    for (auto& q : p[i].in) put(q.first + base[i], q.second + base[i]);
    vector<pair<I, I>>().swap(p[i].in);
  }
  csr(g, E);
}
static inline bool inBox(const P& p, const int* l, const int* h) {
  for (int e = 0; e < 3; e++) {
    double q = nearbyint(p[e]);
    if (q < l[e] || q >= h[e]) return false;
  }
  return true;
}
struct View {
  int a[3], b[3];
  vector<I> all;
  size_t inner = 0;
  G h;
  vector<char> hold, own;
  vector<uint8_t> s;
};  // the graph and volume of one block; `all` gives the global number of each node
static bool viewBlock(const Volume& V, const Block& b, const G& g, int halo, View& w) {
  const I n = g.n();
  double rm = -1;
  bool any = false;
  for (I i = 0; i < n; i++)
    if (inBox(g.x[i], b.a, b.b)) {
      rm = max(rm, g.r[i]);
      any = any || inBox(g.x[i], b.lo, b.hi);
    }
  if (!any) return false;
  int m = max(halo, (int)ceil(1.5 * rm) + 8);
  for (int e = 0; e < 3; e++) {
    w.a[e] = max(0, b.lo[e] - m);
    w.b[e] = min(V.N[e], b.hi[e] + m);
  }
  for (I i = 0; i < n; i++)
    if (inBox(g.x[i], w.a, w.b)) w.all.push_back(i);
  w.inner = w.all.size();
  unordered_map<I, I> id;
  for (I i : w.all) id.emplace(i, (I)id.size());
  for (size_t k = 0; k < w.inner; k++)
    for (L e = g.o[w.all[k]]; e < g.o[w.all[k] + 1]; e++)
      if (id.emplace(g.a[e], (I)id.size()).second) w.all.push_back(g.a[e]);  // the neighbours just outside stay fixed
  w.hold.assign(w.all.size(), 0);
  w.own = w.hold;
  w.h.o = {0};
  for (size_t k = 0; k < w.all.size(); k++) {
    P p = g.x[w.all[k]];
    w.own[k] = k < w.inner && inBox(p, b.lo, b.hi);
    w.hold[k] = k >= w.inner;
    for (int e = 0; e < 3; e++) p[e] -= w.a[e];
    w.h.x.push_back(p);
    w.h.r.push_back(g.r[w.all[k]]);
    for (L e = g.o[w.all[k]]; e < g.o[w.all[k] + 1]; e++) {
      auto f = id.find(g.a[e]);
      if (f != id.end()) w.h.a.push_back(f->second);
    }
    w.h.o.push_back(w.h.a.size());
  }
  V.read(w.a, w.b, w.s);
  return true;
}
typedef vector<pair<I, vector<P>>> Paths;
static void toGlobal(const View& w, Paths& p) {
  for (auto& f : p) {
    f.first = w.all[f.first];
    for (auto& q : f.second)
      for (int e = 0; e < 3; e++) q[e] += w.a[e];
  }
}
static void recentreBlocks(const Volume& V, const vector<Block>& B, const BlockOptions& bo, G& g, Progress* pr) {
  Jobs J(pr, "centre", B.size());
  vector<P> y = g.x;
  vector<Paths> out(B.size());
#pragma omp parallel for schedule(dynamic) num_threads(bo.workers) if (B.size() > 1)
  for (size_t q = 0; q < B.size(); q++)
    J.run([&] {
      View w;
      if (!viewBlock(V, B[q], g, bo.halo, w)) return;
      CentreTimes T;
      recentre(w.s.data(), w.b[0] - w.a[0], w.b[1] - w.a[1], w.b[2] - w.a[2], CentreOptions(), w.h, T, &w.hold, &w.own, &out[q]);
      for (size_t k = 0; k < w.inner; k++)
        if (w.own[k])
          for (int e = 0; e < 3; e++) y[w.all[k]][e] = w.h.x[k][e] + w.a[e];
      toGlobal(w, out[q]);
    });
  J.check();
  g.x.swap(y);
  Paths f;
  for (auto& o : out) std::move(o.begin(), o.end(), back_inserter(f));
  sort(f.begin(), f.end(), [](auto& a, auto& b) { return a.first < b.first; });
  addPaths(g, f);
}
static void detailBlocks(const Volume& V, const vector<Block>& B, const BlockOptions& bo, G& g, BlockTimes& T,
                         Progress* pr) {  // radius, lost branches, spurs, branch points
  Jobs J(pr, "details", B.size());
  vector<double> raw(g.n(), -1);
  vector<Paths> out(B.size());
  vector<vector<vector<double>>> nr(B.size());
#pragma omp parallel for schedule(dynamic) num_threads(bo.workers) if (B.size() > 1)
  for (size_t q = 0; q < B.size(); q++)
    J.run([&] {
      const Block& b = B[q];
      View w;
      if (!viewBlock(V, b, g, bo.halo, w)) return;
      int N[3];
      for (int e = 0; e < 3; e++) N[e] = w.b[e] - w.a[e];
      Grid S{w.s.data(), {N[0], N[1], N[2]}};
      vector<float> D(w.s.size());
      depth3(w.s.data(), N[0], N[1], N[2], D);
      vector<uint8_t> pl;
      if (!V.cubic) V.read(w.a, w.b, pl, true);
      Grid M{V.cubic ? w.s.data() : pl.data(), {N[0], N[1], N[2]}};
      vector<double> r;
      sectionRadius(M, D, w.h, bo.d, r, &w.own);
      for (size_t k = 0; k < w.inner; k++)
        if (w.own[k]) raw[w.all[k]] = r[k];
      if (!bo.d.recover) return;
      recoverBranches(
          S, D, w.h, bo.d,
          [&](const P& p) {
            P z = p;
            for (int e = 0; e < 3; e++) z[e] += w.a[e];
            return inBox(z, b.lo, b.hi);
          },
          out[q]);
      if (out[q].empty()) return;
      G h = w.h;
      I n0 = h.n();
      addPaths(h, out[q]);
      vector<char> hold(h.n(), 1), fresh(h.n(), 0);
      for (I i = n0; i < h.n(); i++) {
        hold[i] = 0;
        fresh[i] = 1;
      }
      CentreOptions co;
      co.steps = 20;
      CentreTimes t;
      Paths none;
      vector<char> no(h.n(), 0);
      recentre(w.s.data(), N[0], N[1], N[2], co, h, t, &hold, &no, &none);
      sectionRadius(M, D, h, bo.d, r, &fresh);
      I i = n0;
      for (auto& f : out[q]) {
        nr[q].push_back({});
        for (auto& p : f.second) {
          p = h.x[i];
          nr[q].back().push_back(r[i]);
          i++;
        }
      }
      toGlobal(w, out[q]);
    });
  J.check();
  Paths f;
  for (size_t q = 0; q < B.size(); q++)
    for (size_t k = 0; k < out[q].size(); k++) {
      f.push_back(out[q][k]);
      raw.insert(raw.end(), nr[q][k].begin(), nr[q][k].end());
    }
  T.recovered = f.size();
  addPaths(g, f);
  settleRadius(g, raw);
  if (bo.d.prune) {
    T.pruned = pruneSpurs(g, bo.d, &raw);
    settleRadius(g, raw);
  }
  if (bo.d.place) {
    T.placed = placeJunctions(g, bo.d);
    settleRadius(g, raw);
    T.crossings = joinCrossings(g, bo.d);
  }
}
static void runBlocks(const Volume& V, const StartOptions& so, int sweeps, int minp, const Params& p, const BlockOptions& bo, G& g,
                      BlockTimes& T, RunTimes& R, Progress* pr = nullptr) {
  double t = now();
  auto B = makeBlocks(V, bo.core, bo.halo);
  T.count = B.size();
  vector<Piece> out(B.size());
  Jobs J(pr, "blocks", B.size());
#pragma omp parallel for schedule(dynamic) num_threads(bo.workers) if (B.size() > 1)
  for (size_t q = 0; q < B.size(); q++) J.run([&] { contractBlock(V, B[q], so, sweeps, minp, bo, {p.speed, p.pd, p.pm, p.thr}, out[q]); });
  J.check();
  for (auto& o : out) T.voxels += o.voxels;
  releaseMemory();
  T.blocks = now() - t;
  t = now();
  joinBlocks(out, g);
  T.joined = g.n();
  T.join = now() - t;
  t = now();
  if (pr) pr->tell("contract", 0, 1);
  contractLoop(g, p, T.voxels, R, bo.steps - 1);
  T.loop = now() - t;
  if (pr) pr->tell("refine", 0, 1);
  refineLoop(g, p, R);
  T.refine = R.refine;
  t = now();
  if (bo.centre) recentreBlocks(V, B, bo, g, pr);
  T.centre = now() - t;
  t = now();
  if (bo.detail) detailBlocks(V, B, bo, g, T, pr);
  T.detail = now() - t;
}
