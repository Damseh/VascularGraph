// A volume and its voxel spacing, presented on a cubic grid.
//
// The method works in cubic voxels: merge cells, block sizes and every length setting count voxels of the working grid.
// A volume with unequal spacing is therefore resampled while it is read, block by block, with side `grid`
// (default: the finest of the three spacings). Resampling interpolates the signed distance to the vessel wall, not
// the labels, so thick slices do not leave steps (shape-based interpolation). Distances run to the faces of voxels,
// which keeps the wall half way between two slices. They are cut off at a few slices, so a voxel gets the same value
// whichever block it is read with, which the join between blocks relies on.
// Axis 0 is the slowest in memory (z, slices) and axis 2 the fastest (x).
#pragma once
#include "platform.hpp"
enum class Num { u8, i8, u16, i16, u32, i32, f32, f64 };
static int numSize(Num t) {
  return t == Num::u8 || t == Num::i8 ? 1 : t == Num::u16 || t == Num::i16 ? 2 : t == Num::f64 ? 8 : 4;
}
template <class T>
static T flip(T v) {
  char* c = (char*)&v;
  reverse(c, c + sizeof(T));
  return v;
}
struct Image {  // voxels in memory, or uncompressed in a file from byte `at`; vessel: value > threshold
  const uint8_t* mem = nullptr;
  shared_ptr<ReadFileAt> file;
  int64_t at = 0;
  Num type = Num::u8;
  bool swapped = false;
  int N[3] = {0, 0, 0};
  double sp[3] = {1, 1, 1};
  double threshold = 0;
};

struct Volume {
  Image im;
  int N[3];
  double h = 1;
  bool cubic = true;
  double cut = 0;
  Volume(const Image& m, double side) : im(m) { grid(side); }
  Volume(const Volume&) = delete;
  void grid(double side) {
    double lo = min({im.sp[0], im.sp[1], im.sp[2]}), hi = max({im.sp[0], im.sp[1], im.sp[2]});
    h = side > 0 ? side : lo;
    cubic = hi <= 1.001 * lo && fabs(h - lo) <= .001 * lo;
    cut = 2 * max(hi, h);
    for (int e = 0; e < 3; e++) {
      double q = cubic ? im.N[e] : round(im.N[e] * im.sp[e] / h);
      if (q > 2e9) fail("the working grid is too fine");
      N[e] = max(1., q);
    }
  }
  double native(double p, int e) const { return cubic ? p : (p + .5) * h / im.sp[e] - .5; }  // working voxel -> file voxel
  double place(double p, int e) const { return native(p, e) * im.sp[e]; }  // working voxel -> distance from the first file voxel
  double unit() const { return cubic ? (im.sp[0] + im.sp[1] + im.sp[2]) / 3 : h; }
  // `plain` copies the nearest file voxel instead. That keeps the volume of vessels thinner than a slice, so radii are measured on it
  void read(const int* lo, const int* hi, vector<uint8_t>& s, bool plain = false) const {
    if (cubic) {
      file(lo, hi, s);
      return;
    }
    int a[3], b[3], n[3], m[3];
    for (int e = 0; e < 3; e++) {
      int pad = (int)ceil(cut / im.sp[e]) + 1;
      a[e] = min(im.N[e] - 1, max(0, (int)floor(native(lo[e], e)) - pad));
      b[e] = min(im.N[e], (int)floor(native(hi[e] - 1, e)) + 2 + pad);
      n[e] = b[e] - a[e];
      m[e] = hi[e] - lo[e];
    }
    s.assign((size_t)m[0] * m[1] * m[2], 0);
    vector<uint8_t> v;
    file(a, b, v);
    if (!memchr(v.data(), 1, v.size())) return;
    if (plain) {
      vector<int> q[3];
      for (int e = 0; e < 3; e++)
        for (int p = lo[e]; p < hi[e]; p++) q[e].push_back(min(max((int)floor(native(p, e) + .5), 0), im.N[e] - 1) - a[e]);
#pragma omp parallel for
      for (int i = 0; i < m[0]; i++)
        for (int j = 0; j < m[1]; j++)
          for (int k = 0; k < m[2]; k++) s[((L)i * m[1] + j) * m[2] + k] = v[((L)q[0][i] * n[1] + q[1][j]) * n[2] + q[2][k]];
      return;
    }
    vector<float> d, o;
    distance(v, n, d, 1);
    distance(v, n, o, 0);
    const float C = cut;
#pragma omp parallel for
    for (size_t i = 0; i < d.size(); i++) d[i] = v[i] ? min(d[i], C) : -min(o[i], C);
    vector<float>().swap(o);
    vector<int> q[3];
    vector<float> w[3];
    for (int e = 0; e < 3; e++)
      for (int p = lo[e]; p < hi[e]; p++) {
        double x = min(max(native(p, e), 0.), im.N[e] - 1.);
        int c = min((int)x, max(0, im.N[e] - 2));
        q[e].push_back(c - a[e]);
        w[e].push_back(x - c);
      }
#pragma omp parallel for
    for (int i = 0; i < m[0]; i++)
      for (int j = 0; j < m[1]; j++) {
        const float* r[4];
        float f[4];
        for (int k = 0; k < 4; k++) {
          int x = min(q[0][i] + (k >> 1), n[0] - 1), y = min(q[1][j] + (k & 1), n[1] - 1);
          r[k] = &d[((L)x * n[1] + y) * n[2]];
          f[k] = ((k >> 1) ? w[0][i] : 1 - w[0][i]) * ((k & 1) ? w[1][j] : 1 - w[1][j]);
        }
        uint8_t* t = &s[((L)i * m[1] + j) * m[2]];
        for (int k = 0; k < m[2]; k++) {
          int z = q[2][k], y = min(z + 1, n[2] - 1);
          float u = w[2][k], g = 0;
          for (int c = 0; c < 4; c++) g += f[c] * ((1 - u) * r[c][z] + u * r[c][y]);
          t[k] = g > 1e-4f;
        }
      }
  }
  // distance in physical units from the centre of each voxel of value `in` to the nearest wall, that is, the face of a voxel of the other
  // value
  void distance(const vector<uint8_t>& v, const int* n, vector<float>& d, int in) const {
    d.resize(v.size());
    const double INF = 1e15;
#pragma omp parallel
    {
      int mx = max(n[0], max(n[1], n[2]));
      vector<double> f(mx), h(mx + 1), z(mx + 2);
      vector<int> p(mx + 1);
      vector<float> t((size_t)n[0] * n[2]);
      // f: values at voxel centres; h: values at the voxel faces i-.5, which is where the parabolas stand
      auto line = [&](int m, double w) {
        int k = -1;
        for (int q = 0; q <= m; q++) {
          h[q] = min(q ? f[q - 1] : INF, q < m ? f[q] : INF);
          if (h[q] >= INF) continue;
          double g = h[q] + w * q * q, x = -1e30;
          while (k >= 0) {
            x = (g - (h[p[k]] + w * p[k] * p[k])) / (2 * w * (q - p[k]));
            if (x <= z[k])
              k--;
            else
              break;
          }
          if (k < 0) x = -1e30;
          k++;
          p[k] = q;
          z[k] = x;
        }
        return k;
      };
      auto fill = [&](int m, double w, int k, auto put) {
        int c = 0;
        for (int q = 0; q < m; q++) {
          const double u = q + .5;
          while (c < k && z[c + 1] < u) c++;
          put(q, k < 0 ? (float)f[q] : (float)min({1e15, f[q], h[p[c]] + w * (u - p[c]) * (u - p[c])}));
        }
      };
      const double w0 = im.sp[0] * im.sp[0], w1 = im.sp[1] * im.sp[1], w2 = im.sp[2] * im.sp[2];
#pragma omp for schedule(dynamic)
      for (int i = 0; i < n[0]; i++) {
        for (int j = 0; j < n[1]; j++) {
          L o = ((L)i * n[1] + j) * n[2];
          for (int k = 0; k < n[2]; k++) f[k] = v[o + k] == in ? INF : 0;
          int c = line(n[2], w2);
          fill(n[2], w2, c, [&](int q, float x) { d[o + q] = x; });
        }
        for (int k = 0; k < n[2]; k++) {
          L o = (L)i * n[1] * n[2] + k;
          for (int j = 0; j < n[1]; j++) f[j] = d[o + (L)j * n[2]];
          int c = line(n[1], w1);
          fill(n[1], w1, c, [&](int q, float x) { d[o + (L)q * n[2]] = x; });
        }
      }
#pragma omp for schedule(dynamic)
      for (int j = 0; j < n[1]; j++) {
        for (int i = 0; i < n[0]; i++) memcpy(&t[(size_t)i * n[2]], &d[((L)i * n[1] + j) * n[2]], 4 * n[2]);
        for (int k = 0; k < n[2]; k++) {
          for (int i = 0; i < n[0]; i++) f[i] = t[(size_t)i * n[2] + k];
          int c = line(n[0], w0);
          fill(n[0], w0, c, [&](int q, float x) { t[(size_t)q * n[2] + k] = sqrt(x); });
        }
        for (int i = 0; i < n[0]; i++) memcpy(&d[((L)i * n[1] + j) * n[2]], &t[(size_t)i * n[2]], 4 * n[2]);
      }
    }
  }
  void file(const int* lo, const int* hi, vector<uint8_t>& s) const {
    const int w = hi[2] - lo[2], c = hi[1] - lo[1], b = numSize(im.type);
    s.resize((size_t)(hi[0] - lo[0]) * c * w);
    uint8_t* o = s.data();
    const L rb = (L)im.N[2] * b;
    vector<uint8_t> row;
    bool slab = w == im.N[2] || (L)c * rb <= 1 << 20;  // one read per slab when it is small
    for (int i = lo[0]; i < hi[0]; i++) {
      L at = im.at + ((L)i * im.N[1] + lo[1]) * rb;
      if (slab) {
        row.resize(c * rb);
        get(row.data(), c * rb, at);
        for (int j = 0; j < c; j++, o += w) label(row.data() + j * rb + (L)lo[2] * b, w, o);
      } else {
        row.resize((size_t)w * b);
        for (int j = 0; j < c; j++, o += w) {
          get(row.data(), (L)w * b, at + j * rb + (L)lo[2] * b);
          label(row.data(), w, o);
        }
      }
    }
  }
  template <class T>
  void lab(const uint8_t* p, int n, uint8_t* o) const {
    for (int i = 0; i < n; i++) {
      T v;
      memcpy(&v, p + i * sizeof(T), sizeof(T));
      if (im.swapped) v = flip(v);
      o[i] = v > im.threshold;
    }
  }
  void label(const uint8_t* p, int n, uint8_t* o) const {
    switch (im.type) {
      case Num::u8:
        for (int i = 0; i < n; i++) o[i] = p[i] > im.threshold;
        break;
      case Num::i8:
        lab<int8_t>(p, n, o);
        break;
      case Num::u16:
        lab<uint16_t>(p, n, o);
        break;
      case Num::i16:
        lab<int16_t>(p, n, o);
        break;
      case Num::u32:
        lab<uint32_t>(p, n, o);
        break;
      case Num::i32:
        lab<int32_t>(p, n, o);
        break;
      case Num::f32:
        lab<float>(p, n, o);
        break;
      case Num::f64:
        lab<double>(p, n, o);
        break;
    }
  }
  void get(uint8_t* o, L n, L at) const {
    if (im.mem)
      memcpy(o, im.mem + at, n);
    else
      im.file->read(o, n, at);
  }
};
