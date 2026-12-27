// Starting graph for VascGraph's contraction step, built directly from a binary volume.
//
// The volume is cut into 8x8x8 blocks. Every block has a cell side s in {1,2,4,8}.
// Inside each s^3 cell, the vessel voxels that are joined to each other form one "piece",
// and each piece becomes one node (centroid of its voxels, largest radius of its voxels).
// Two nodes are linked when any of their voxels are linked in the original voxel graph.
//
// Voxel links are those of the original method: the 6 face neighbours, plus the 12 edge
// neighbours (distance sqrt 2) of any voxel that has two face neighbours or fewer.
//
// Because pieces are connected sets, the graph has exactly the connected parts of the voxel
// graph for any choice of s, and two vessels crossing one cell stay apart. A loop can only
// vanish if it lies inside a single piece. s = 1 everywhere gives the original starting graph.
//
// All neighbours are found by index arithmetic, and all links of a node are found inside its
// own block, so there is no global search, sort or hash. Rows are written straight to CSR.
#pragma once
#include "radius.hpp"
struct StartOptions {
  double alpha = 0;
  int smin = 1, smax = 1;
};  // s = largest power of two <= alpha*(largest radius in block), kept in [smin,smax]
struct StartTimes {
  double radius = 0, label = 0, link = 0, coarse = 0;
};
static void startGraph(const uint8_t* vol, int A, int B, int C, const StartOptions& opt, G& g, StartTimes& T, vector<float>& D,
                       unique_ptr<I[]>* keep = nullptr) {  // D: voxel radii; keep: node of every voxel of the padded volume
  const int S = 8;
  double t = now();
  const L pc = C + 2, pb = (L)(B + 2) * pc;  // volume padded by one voxel, so no bounds checks are needed
  auto at = [&](int i, int j, int k) -> L { return (L)(i + 1) * pb + (j + 1) * pc + k + 1; };
  struct Free {
    void operator()(void* p) const { free(p); }
  };
  size_t np = (size_t)(A + 2) * pb;
  unique_ptr<uint8_t, Free> Fp((uint8_t*)calloc(np, 1));
  unique_ptr<I[]> Np(new I[np]);
  uint8_t* F = Fp.get();
  I* node = Np.get();  // F: 0 background, 1 vessel, 3 vessel with <= 2 face neighbours
  const L face[6] = {-pb, -pc, -1, 1, pc, pb};
  L diag[12];
  {
    int m = 0;
    for (int a = -1; a < 2; a++)
      for (int b = -1; b < 2; b++)
        for (int c = -1; c < 2; c++)
          if (abs(a) + abs(b) + abs(c) == 2) diag[m++] = a * pb + b * pc + c;
  }
  const int bA = (A + S - 1) / S, bB = (B + S - 1) / S, bC = (C + S - 1) / S;
  vector<uint8_t> used((size_t)bA * bB * bC, 0);
#pragma omp parallel for schedule(static)
  for (int bi = 0; bi < bA; bi++)
    for (int i = bi * S; i < min(A, bi * S + S); i++)
      for (int j = 0; j < B; j++) {
        const uint8_t* r = vol + ((L)i * B + j) * C;
        uint8_t* o = F + at(i, j, 0);
        uint8_t* u = &used[((size_t)bi * bB + j / S) * bC];
        for (int k = 0; k < C; k++)
          if (r[k]) {
            o[k] = 1;
            u[k / S] = 1;
          }
      }
  vector<L> blocks;
  for (L b = 0; b < (L)used.size(); b++)
    if (used[b]) blocks.push_back(b);
  const L nb = blocks.size();
  vector<I> base(nb + 1, 0);
  auto box = [&](L b, int* lo, int* hi) {
    lo[0] = b / ((L)bB * bC) * S;
    lo[1] = b / bC % bB * S;
    lo[2] = b % bC * S;
    hi[0] = min(A, lo[0] + S);
    hi[1] = min(B, lo[1] + S);
    hi[2] = min(C, lo[2] + S);
  };
#pragma omp parallel for schedule(dynamic, 64)
  for (L q = 0; q < nb; q++) {
    int l[3], h[3];
    box(blocks[q], l, h);
    for (int i = l[0]; i < h[0]; i++)
      for (int j = l[1]; j < h[1]; j++)
        for (int k = l[2]; k < h[2]; k++) {
          L p = at(i, j, k);
          if (!F[p]) continue;
          int c = 0;
          for (L f : face) c += F[p + f] != 0;
          if (c <= 2) {
#pragma omp atomic write
            F[p] = 3;
          }
        }
  }
// 1. pieces: union-find inside each cell
#pragma omp parallel for schedule(dynamic, 64)
  for (L q = 0; q < nb; q++) {
    int l[3], h[3];
    box(blocks[q], l, h);
    float R = 1;
    if (opt.alpha > 0)
      for (int i = l[0]; i < h[0]; i++)
        for (int j = l[1]; j < h[1]; j++)
          for (int k = l[2]; k < h[2]; k++) R = max(R, D[((L)i * B + j) * C + k]);
    int s = opt.smin;
    while (2 * s <= opt.smax && 2 * s <= opt.alpha * R) s *= 2;
    const int mask = ~(s - 1);
    int up[512];
    auto root = [&](int a) {
      while (up[a] != a) a = up[a] = up[up[a]];
      return a;
    };
    auto loc = [&](int i, int j, int k) { return ((i - l[0]) * S + j - l[1]) * S + k - l[2]; };
    for (int a = 0; a < 512; a++) up[a] = a;
    if (s > 1)
      for (int i = l[0]; i < h[0]; i++)
        for (int j = l[1]; j < h[1]; j++)
          for (int k = l[2]; k < h[2]; k++) {
            L p = at(i, j, k);
            if (!F[p]) continue;
            int me = loc(i, j, k);
            for (int a = -1; a <= 0; a++)
              for (int b = -1; b < 2; b++)
                for (int c = -1; c < 2; c++) {
                  int m = abs(a) + abs(b) + abs(c);
                  if (m < 1 || m > 2) continue;
                  if (a == 0 && (b > 0 || (b == 0 && c >= 0))) continue;  // each link once
                  int x = i + a, y = j + b, z = k + c;
                  if (x < l[0] || y < l[1] || z < l[2] || y >= h[1] || z >= h[2]) continue;
                  if ((x & mask) != (i & mask) || (y & mask) != (j & mask) || (z & mask) != (k & mask)) continue;
                  uint8_t f = F[at(x, y, z)];
                  if (!f || (m == 2 && !((f | F[p]) & 2))) continue;
                  int u = root(me), v = root(loc(x, y, z));
                  if (u != v) up[max(u, v)] = min(u, v);
                }
          }
    int id[512], n = 0;
    for (int i = l[0]; i < h[0]; i++)
      for (int j = l[1]; j < h[1]; j++)
        for (int k = l[2]; k < h[2]; k++) {
          L p = at(i, j, k);
          if (!F[p]) continue;
          int me = loc(i, j, k), r = root(me);
          if (r == me) id[me] = n++;
          node[p] = id[r];
        }
    base[q + 1] = n;
  }
  for (L q = 0; q < nb; q++) base[q + 1] += base[q];
  const I n = base[nb];
  g.x.assign(n, P{0, 0, 0});
  g.r.assign(n, 1);
  g.o.assign((size_t)n + 1, 0);
#pragma omp parallel for schedule(dynamic, 64)
  for (L q = 0; q < nb; q++) {
    int l[3], h[3];
    box(blocks[q], l, h);
    int cnt[512] = {0};
    for (int i = l[0]; i < h[0]; i++)
      for (int j = l[1]; j < h[1]; j++)
        for (int k = l[2]; k < h[2]; k++) {
          L p = at(i, j, k);
          if (!F[p]) continue;
          int m = node[p];
          cnt[m]++;
          I u = node[p] = m + base[q];
          g.x[u][0] += i;
          g.x[u][1] += j;
          g.x[u][2] += k;
          g.r[u] = max(g.r[u], (double)D[((L)i * B + j) * C + k]);
        }
    for (I u = base[q]; u < base[q + 1]; u++)
      for (auto& c : g.x[u]) c /= cnt[u - base[q]];
  }
  T.label += now() - t;
  t = now();
  // 2. links: every link of a node starts at a voxel of its own block
  struct Part {
    L block, at, size;
  };
  vector<vector<I>> buf(omp_get_max_threads());
  vector<vector<Part>> part(buf.size());
#pragma omp parallel
  {
    auto& out = buf[omp_get_thread_num()];
    auto& pt = part[omp_get_thread_num()];
    vector<pair<I, I>> e;
#pragma omp for schedule(dynamic, 64)
    for (L q = 0; q < nb; q++) {
      int l[3], h[3];
      box(blocks[q], l, h);
      e.clear();
      for (int i = l[0]; i < h[0]; i++)
        for (int j = l[1]; j < h[1]; j++)
          for (int k = l[2]; k < h[2]; k++) {
            L p = at(i, j, k);
            if (!F[p]) continue;
            I u = node[p];
            for (L f : face)
              if (F[p + f] && node[p + f] != u) e.push_back({u, node[p + f]});
            if (F[p] & 2) {
              for (L f : diag)
                if (F[p + f] && node[p + f] != u) e.push_back({u, node[p + f]});
            } else
              for (L f : diag)
                if ((F[p + f] & 2) && node[p + f] != u) e.push_back({u, node[p + f]});
          }
      sort(e.begin(), e.end());
      e.erase(unique(e.begin(), e.end()), e.end());
      pt.push_back({q, (L)out.size(), (L)e.size()});
      for (auto& x : e) {
        g.o[x.first + 1]++;
        out.push_back(x.second);
      }
    }
  }
  for (I i = 0; i < n; i++) g.o[i + 1] += g.o[i];
  g.a.resize(g.o[n]);
#pragma omp parallel for schedule(static, 1)
  for (int w = 0; w < (int)buf.size(); w++)
    for (auto& p : part[w]) memcpy(g.a.data() + g.o[base[p.block]], buf[w].data() + p.at, p.size * sizeof(I));
  T.link += now() - t;
  if (keep) *keep = std::move(Np);
}

// Two-level start. The first contraction steps move every voxel towards the middle of its vessel, and
// the original method solves them on the full voxel graph. Here they are solved on the smaller graph of
// pieces (cell side s), and the voxels then follow their piece:
//   1. build the voxel graph and the piece graph;
//   2. run `steps` ordinary contraction steps on the piece graph, tracking where each piece goes;
//   3. put each voxel at the position of its piece, and smooth the positions over the voxel graph with a
//      few averaging sweeps, so that voxels spread evenly between neighbouring pieces;
//   4. apply the method's own merge (one node per occupied voxel position).
// The result has the original one-voxel node spacing, and the ordinary loop goes on from there.
struct Contract {
  double speed, pd, pm, thr;
};
// Used by block processing: remembers the voxel graph and the node that every voxel ended up in.
struct Trace {
  bool cut[6] = {0, 0, 0, 0, 0, 0};  // faces of this block that are cuts through the volume, not its real edge
  G voxel;
  vector<I> node;
};
static void twoLevelStart(const uint8_t* vol, int A, int B, int C, const StartOptions& opt, int steps, int sweeps, int minPieces,
                          const Contract& par, G& g, StartTimes& T, int& li, Trace* tr = nullptr) {
  double t = now();
  vector<float> D((size_t)A * B * C, 0);
  sliceRadius(vol, A, B, C, D);
  T.radius = now() - t;
  G h, voxels;
  vector<char> hold;
  {
    unique_ptr<I[]> vn, vh;
    startGraph(vol, A, B, C, StartOptions(), g, T, D, &vn);
    startGraph(vol, A, B, C, opt, h, T, D, &vh);
    t = now();
    vector<float>().swap(D);
    const I n = g.n();
    vector<I> piece(n);
    hold.assign(n, 0);
    const L pc = C + 2, pb = (L)(B + 2) * pc;
#pragma omp parallel for
    for (I u = 0; u < n; u++) {
      L p = ((L)g.x[u][0] + 1) * pb + ((L)g.x[u][1] + 1) * pc + (L)g.x[u][2] + 1;
      piece[u] = vh[p];
    }
    const I m = h.n();
    vector<char> open(m, 0);
    if (tr)
      for (I u = 0; u < n; u++) {
        const P& p = g.x[u];
        const double hi[3] = {A - 1., B - 1., C - 1.};
        for (int e = 0; e < 3; e++)
          if ((tr->cut[2 * e] && p[e] == 0) || (tr->cut[2 * e + 1] && p[e] == hi[e])) open[piece[u]] = 1;
      }
    // connected parts with few pieces would shrink to a point, so their voxels stay where they are
    vector<char> small(m, 0), seen(m, 0);
    {
      vector<I> st;
      for (I a = 0; a < m; a++)
        if (!seen[a]) {
          st = {a};
          seen[a] = 1;
          for (size_t c = 0; c < st.size(); c++)
            for (L k = h.o[st[c]]; k < h.o[st[c] + 1]; k++) {
              I b = h.a[k];
              if (!seen[b]) {
                seen[b] = 1;
                st.push_back(b);
              }
            }
          bool whole = true;
          for (I b : st) whole &= !open[b];
          if ((int)st.size() < minPieces && whole)
            for (I b : st) small[b] = 1; /* a part cut by the block may be large outside it */
        }
    }
    vector<I> cur(m);
    iota(cur.begin(), cur.end(), 0);
    vector<P> y = h.x;
    for (int s = 0; s < steps; s++) {
      vector<I> drop, to;
      dropiso(h, &drop);
      contract(h, par.speed, par.pd, par.pm, par.thr, li, &to);
      for (I p = 0; p < m; p++)
        if (cur[p] >= 0) {
          I q = drop[cur[p]];
          if (q < 0) {
            cur[p] = -1;
            continue;
          }
          cur[p] = to[q];
          y[p] = h.x[cur[p]];
        }
    }
    if (tr) voxels = g;
#pragma omp parallel for
    for (I u = 0; u < n; u++) {
      if (small[piece[u]])
        hold[u] = 1;
      else
        g.x[u] = y[piece[u]];
    }
  }
  vector<P> z(g.n());
  for (int s = 0; s < sweeps; s++) {
#pragma omp parallel for schedule(static)
    for (I u = 0; u < g.n(); u++) {
      P q{0, 0, 0};
      double w = g.o[u + 1] - g.o[u];
      for (L k = g.o[u]; k < g.o[u + 1]; k++)
        for (int e = 0; e < 3; e++) q[e] += g.x[g.a[k]][e];
      for (int e = 0; e < 3; e++) z[u][e] = w && !hold[u] ? .5 * g.x[u][e] + .5 * q[e] / w : g.x[u][e];
    }
    swap(z, g.x);
  }
  if (tr) {
    tr->voxel = std::move(voxels);
  }
  merge(g, vector<char>(g.n(), 1), tr ? &tr->node : nullptr);
  T.coarse = now() - t;
}
