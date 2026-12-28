// Voxel radius of the original method: the largest of the three 2D distances to background,
// measured in the slices normal to each axis. Same values as edt2max, but the work follows the
// vessel voxels and not the whole volume:
//  - the line distances along k are shared by the two slice directions that contain k;
//  - the second pass handles each run of vessel voxels on its own. This is exact, because the
//    background voxel that ends a run is always closer than anything beyond it;
//  - rows with no vessel voxel are skipped, and i-lines are gathered in rows to suit the cache.
#pragma once
static void radiusRun(const uint16_t* f, int stride, int lo, int hi, int n, float* out, int ostride, int* v, double* z) {
  const double INF = 1e12;  // no background on this line: same convention as edt2max
  int a = max(lo - 1, 0), b = min(hi + 1, n), k = -1;
  auto F = [&](int q) -> double {
    if (q < lo || q >= hi) return 0;
    uint16_t x = f[(L)q * stride];
    return x == 0xFFFF ? INF : (double)x * x;
  };
  for (int q = a; q < b; q++) {
    double fq = F(q) + (double)q * q, s = -1e20;
    while (k >= 0) {
      s = (fq - (F(v[k]) + (double)v[k] * v[k])) / (2.0 * (q - v[k]));
      if (s <= z[k])
        k--;
      else
        break;
    }
    if (k < 0) s = -1e20;
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = 1e20;
  }
  k = 0;
  for (int q = lo; q < hi; q++) {
    while (z[k + 1] < q) k++;
    float d = (float)sqrt((double)(q - v[k]) * (q - v[k]) + F(v[k]));
    float& o = out[(L)q * ostride];
    if (d > o) o = d;
  }
}
static void sliceRadius(const uint8_t* s, int A, int B, int C, vector<float>& D) {
  const uint16_t NO = 0xFFFF;
  const L pl = (L)B * C;
  size_t N = (size_t)A * pl;
  unique_ptr<uint16_t[]> gk(new uint16_t[N]), gj(new uint16_t[N]);
  vector<uint8_t> row((size_t)A * B, 0);
  int mx = max(A, max(B, C));
  auto inc = [&](uint16_t x) -> uint16_t { return x >= NO - 1 ? NO : x + 1; };
#pragma omp parallel
  {
    vector<int> v(mx + 3);
    vector<double> z(mx + 4);
    vector<uint16_t> tk((size_t)C * A), tj((size_t)C * A);
    vector<float> td((size_t)C * A);
#pragma omp for schedule(dynamic)
    for (int i = 0; i < A; i++) {
      const uint8_t* S = s + i * pl;
      uint16_t *K = &gk[i * pl], *J = &gj[i * pl];
      float* O = &D[i * pl];
      for (int j = 0; j < B; j++) row[(size_t)i * B + j] = memchr(S + (L)j * C, 1, C) != nullptr;
      auto R = [&](int j) { return row[(size_t)i * B + j]; };
      for (int j = 0; j < B; j++)
        if (R(j)) {
          const uint8_t* q = S + (L)j * C;
          uint16_t *o = K + (L)j * C, d = NO;
          for (int k = 0; k < C; k++) o[k] = d = q[k] ? inc(d) : 0;
          d = NO;
          for (int k = C - 1; k >= 0; k--) {
            d = q[k] ? inc(d) : 0;
            o[k] = min(o[k], d);
          }
        }
      for (int j = 0; j < B; j++)
        if (R(j)) {
          const uint8_t* q = S + (L)j * C;
          uint16_t* o = J + (L)j * C;
          bool p = j > 0 && R(j - 1);
          for (int k = 0; k < C; k++) o[k] = !q[k] ? 0 : j == 0 ? NO : p ? inc(o[k - C]) : 1;
        }
      for (int j = B - 1; j >= 0; j--)
        if (R(j)) {
          const uint8_t* q = S + (L)j * C;
          uint16_t* o = J + (L)j * C;
          bool p = j < B - 1 && R(j + 1);
          for (int k = 0; k < C; k++)
            if (q[k] && j < B - 1) o[k] = min(o[k], p ? inc(o[k + C]) : (uint16_t)1);
        }
      // slice normal to i: lines along j, block of columns
      for (int k = 0; k < C; k++)
        for (int j = 0; j < B;) {
          if (!R(j) || !S[(L)j * C + k]) {
            j++;
            continue;
          }
          int e = j;
          while (e < B && R(e) && S[(L)e * C + k]) e++;
          radiusRun(K + k, C, j, e, B, O + k, C, v.data(), z.data());
          j = e;
        }
    }
#pragma omp for schedule(dynamic)
    for (int j = 0; j < B; j++) {
      bool any = false;
      for (int i = 0; i < A; i++) any |= row[(size_t)i * B + j];
      if (!any) continue;
      for (int i = 0; i < A; i++) {
        L p = i * pl + (L)j * C;
        if (row[(size_t)i * B + j])
          for (int k = 0; k < C; k++) {
            tk[(size_t)k * A + i] = gk[p + k];
            tj[(size_t)k * A + i] = gj[p + k];
            td[(size_t)k * A + i] = D[p + k];
          }
        else
          for (int k = 0; k < C; k++) tk[(size_t)k * A + i] = 0;
      }
      for (int k = 0; k < C; k++) {
        uint16_t *a = &tk[(size_t)k * A], *b = &tj[(size_t)k * A];
        float* o = &td[(size_t)k * A];
        for (int i = 0; i < A;) {
          if (!a[i]) {
            i++;
            continue;
          }
          int e = i;
          while (e < A && a[e]) e++;
          radiusRun(a, 1, i, e, A, o, 1, v.data(), z.data());
          radiusRun(b, 1, i, e, A, o, 1, v.data(), z.data());
          i = e;
        }
      }
      for (int i = 0; i < A; i++)
        if (row[(size_t)i * B + j]) {
          L p = i * pl + (L)j * C;
          for (int k = 0; k < C; k++)
            if (tk[(size_t)k * A + i]) D[p + k] = td[(size_t)k * A + i];
        }
    }
  }
}
