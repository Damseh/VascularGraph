// Python bindings. The Python package checks its input before it gets here.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include "graph.hpp"
#include "blocks.hpp"
#include "remesh.hpp"
namespace nb = nanobind;

template <class T>
static nb::object toArray(vector<T>&& v, size_t rows, size_t cols) {
  auto* keep = new vector<T>(std::move(v));
  nb::capsule owner(keep, [](void* p) noexcept { delete (vector<T>*)p; });
  if (cols == 0) return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<1>>(keep->data(), {rows}, owner));
  return nb::cast(nb::ndarray<nb::numpy, T, nb::ndim<2>>(keep->data(), {rows, cols}, owner));
}

static Num numType(const string& t) {
  const pair<const char*, Num> all[] = {{"u1", Num::u8},  {"i1", Num::i8},  {"u2", Num::u16}, {"i2", Num::i16},
                                        {"u4", Num::u32}, {"i4", Num::i32}, {"f4", Num::f32}, {"f8", Num::f64}};
  for (auto& a : all)
    if (t == a.first) return a.second;
  fail("voxel type not supported: " + t);
}

// source: a C-ordered uint8 view of the voxel bytes, or a path. shape and spacing run z, y, x.
static nb::dict extract(nb::object source, int64_t offset, const string& type, bool swapped, array<int, 3> shape, array<double, 3> spacing,
                        double threshold, double grid, int block, int margin, int threads, bool details, array<double, 5> contraction,
                        int freeSteps, double polyArea, int polySize, nb::object progress) {
  Image im;
  nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> bytes;
  im.type = numType(type);
  im.swapped = swapped;
  im.at = offset;
  im.threshold = threshold;
  int64_t need = numSize(im.type);
  for (int e = 0; e < 3; e++) {
    if (shape[e] < 1 || !(spacing[e] > 0)) fail("the size and the spacing must be positive");
    im.N[e] = shape[e];
    im.sp[e] = spacing[e];
    need *= shape[e];
  }
  int64_t have;
  if (nb::isinstance<nb::str>(source)) {
    im.file = make_shared<ReadFileAt>(nb::cast<string>(source));
    have = im.file->size() - offset;
  } else {
    bytes = nb::cast<decltype(bytes)>(source);
    im.mem = bytes.data();
    have = (int64_t)bytes.size() - offset;
  }
  if (offset < 0 || have < need) fail("the volume holds fewer voxels than its size says");

  Params p{contraction[0], contraction[1], contraction[2], contraction[3], contraction[4], freeSteps, polyArea, (size_t)polySize};
  StartOptions so;
  so.smin = 2;
  so.smax = 4;
  so.alpha = .4;
  BlockOptions bo;
  bo.core = block;
  bo.halo = margin;
  bo.steps = 5;
  bo.workers = threads;
  bo.detail = details;
  Progress pr;
  if (!progress.is_none())
    pr.call = [&](const char* stage, int64_t done, int64_t total) {
      nb::gil_scoped_acquire gil;
      if (PyErr_CheckSignals() != 0) throw nb::python_error();
      progress(stage, done, total);
    };
  else
    pr.call = [&](const char*, int64_t, int64_t) {
      nb::gil_scoped_acquire gil;
      if (PyErr_CheckSignals() != 0) throw nb::python_error();
    };
  G g;
  BlockTimes T;
  RunTimes R;
  double t = now();
  int nx, ny, nz;
  vector<double> xyz, radius;
  vector<int32_t> edges;
  {
    nb::gil_scoped_release free;
    struct Threads {  // the setting belongs to the calling program, so it is put back
      int before = omp_get_max_threads();
      explicit Threads(int n) { omp_set_num_threads(n); }
      ~Threads() { omp_set_num_threads(before); }
    } use(threads);
    Volume V(im, grid);
    nx = V.N[2], ny = V.N[1], nz = V.N[0];
    runBlocks(V, so, 4, 50, p, bo, g, T, R, &pr);
    const double u = V.unit();
    xyz.reserve(3 * g.x.size());
    radius.reserve(g.x.size());
    for (I i = 0; i < g.n(); i++) {
      for (int e = 2; e >= 0; e--) xyz.push_back(V.place(g.x[i][e], e));
      radius.push_back(g.r[i] * u);
      for (L k = g.o[i]; k < g.o[i + 1]; k++)
        if (g.a[k] > i) edges.push_back(i), edges.push_back(g.a[k]);
    }
  }
  nb::dict o;
  size_t n = radius.size(), m = edges.size() / 2;
  o["positions"] = toArray(std::move(xyz), n, 3);
  o["radii"] = toArray(std::move(radius), n, 0);
  o["edges"] = toArray(std::move(edges), m, 2);
  o["vessel_voxels"] = T.voxels;
  o["blocks"] = T.count;
  o["grid_shape"] = nb::make_tuple(nz, ny, nx);
  o["branches_recovered"] = T.recovered;
  o["branches_removed"] = T.pruned;
  o["junctions_placed"] = T.placed;
  o["crossings_joined"] = T.crossings;
  o["seconds"] = now() - t;
  return o;
}

typedef nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> Rows;
typedef nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu> Column;

// The smooth lines and the surface of a graph, with lengths in voxels.
static Surface* makeSurface(Rows positions, Column radii, nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> edges,
                            nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu> vessel, double amount, double fillet) {
  if (positions.shape(1) != 3 || edges.shape(1) != 2 || radii.shape(0) != positions.shape(0) || vessel.shape(0) != edges.shape(0))
    fail("the graph arrays do not fit together");
  const I n = (I)positions.shape(0);
  for (size_t k = 0; k < edges.size(); k++)
    if (edges.data()[k] < 0 || edges.data()[k] >= n) fail("an edge names a node that does not exist");
  for (size_t k = 0; k < positions.size(); k++)
    if (!(fabs(positions.data()[k]) < 3e7)) fail("a position is not a usable number");
  for (size_t k = 0; k < radii.size(); k++)
    if (!(radii.data()[k] >= 0 && radii.data()[k] < 1e6)) fail("a radius is not a usable number");
  nb::gil_scoped_release free;
  return new Surface(makeStrands(positions.data(), radii.data(), n, edges.data(), (L)edges.shape(0), vessel.data(), (float)amount),
                     (float)fillet);
}

template <class T>
static vector<float> flat(const T& v) {
  vector<float> out(3 * v.size());
  if (out.size()) memcpy(out.data(), v.data(), out.size() * sizeof(float));
  return out;
}

typedef nb::ndarray<const float, nb::ndim<2>, nb::c_contig, nb::device::cpu> Places;
typedef nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> Corners;

static nb::dict describe(Mesh&& m) {
  nb::dict o;
  const size_t n = m.radius.size(), t = m.tri.size();
  vector<int32_t> tri(3 * t);
  if (t) memcpy(tri.data(), m.tri.data(), tri.size() * sizeof(int32_t));
  o["points"] = toArray(flat(m.p), n, 3);
  o["normals"] = toArray(std::move(m.normal), n, 4);
  o["radii"] = toArray(std::move(m.radius), n, 0);
  o["vessel"] = toArray(std::move(m.vessel), n, 0);
  o["border"] = toArray(std::move(m.border), n, 0);
  o["triangles"] = toArray(std::move(tri), t, 3);
  return o;
}

// The surface in a box. Points on its open border are the same for every detail.
static nb::dict surfaceMesh(const Surface& s, array<int, 3> lo, array<int, 3> hi, double detail) {
  Mesh m;
  {
    nb::gil_scoped_release free;
    vector<int32_t> from;
    Surface::Grid(s).cut(lo, hi, m.p, m.tri);
    makeEven(s, m.p, m.tri, from, (float)detail, 4);
    m.border.resize(from.size());
    for (size_t k = 0; k < from.size(); k++) m.border[k] = from[k] >= 0;
    describePoints(s, m);
  }
  return describe(std::move(m));
}

static void readMesh(Places points, Corners triangles, vector<F3>& p, vector<array<int32_t, 3>>& tri) {
  if (points.shape(1) != 3 || triangles.shape(1) != 3) fail("points and triangles must have three columns");
  p.resize(points.shape(0)), tri.resize(triangles.shape(0));
  for (size_t k = 0; k < triangles.size(); k++)
    if (triangles.data()[k] < 0 || triangles.data()[k] >= (int64_t)p.size()) fail("a triangle names a point that does not exist");
  if (p.size()) memcpy(p.data(), points.data(), p.size() * sizeof(F3));
  if (tri.size()) memcpy(tri.data(), triangles.data(), tri.size() * 3 * sizeof(int32_t));
}

// Even triangles in a piece of the surface: points, triangles, and for points on the open border their old number.
static nb::tuple surfaceImprove(const Surface& s, Places points, Corners triangles, double detail, int rounds) {
  vector<F3> q;
  vector<array<int32_t, 3>> made;
  vector<int32_t> from;
  {
    nb::gil_scoped_release free;
    readMesh(points, triangles, q, made);
    makeEven(s, q, made, from, (float)detail, rounds);
  }
  const size_t n = q.size(), t = made.size();
  vector<int32_t> corners(3 * t);
  if (t) memcpy(corners.data(), made.data(), corners.size() * sizeof(int32_t));
  return nb::make_tuple(toArray(flat(q), n, 3), toArray(std::move(corners), t, 3), toArray(std::move(from), n, 0));
}

// Normals, radii and vessels for a mesh of the surface, after a last correction of the points for the volume.
static nb::dict surfaceFinish(const Surface& s, Places points, Corners triangles, bool correct) {
  Mesh m;
  {
    nb::gil_scoped_release free;
    readMesh(points, triangles, m.p, m.tri);
    if (correct) keepVolume(s, m.p, m.tri);
    describePoints(s, m);
    m.border.assign(m.p.size(), 0);
  }
  return describe(std::move(m));
}

static nb::dict surfaceLines(const Surface& s) {
  const Strands& S = s.strands();
  nb::dict o;
  o["points"] = toArray(flat(S.p), S.p.size(), 3);
  o["radii"] = toArray(vector<float>(S.r), S.r.size(), 0);
  o["starts"] = toArray(vector<L>(S.from), S.from.size(), 0);
  o["vessel"] = toArray(vector<int32_t>(S.vessel), S.vessel.size(), 0);
  o["node_points"] = toArray(flat(S.nodeP), S.nodeP.size(), 3);
  o["node_radii"] = toArray(vector<float>(S.nodeR), S.nodeR.size(), 0);
  return o;
}

NB_MODULE(_core, m) {
  nb::class_<Surface>(m, "Surface")
      .def_static("make", &makeSurface, nb::rv_policy::take_ownership, nb::arg("positions"), nb::arg("radii"), nb::arg("edges"),
                  nb::arg("vessel"), nb::arg("amount"), nb::arg("fillet"))
      .def("lines", &surfaceLines)
      .def("mesh", &surfaceMesh, nb::arg("low"), nb::arg("high"), nb::arg("detail"))
      .def("improve", &surfaceImprove, nb::arg("points"), nb::arg("triangles"), nb::arg("detail"), nb::arg("rounds"))
      .def(
          "finish", [](const Surface& s, Places p, Corners t) { return surfaceFinish(s, p, t, true); }, nb::arg("points"),
          nb::arg("triangles"))
      .def(
          "describe", [](const Surface& s, Places p, Corners t) { return surfaceFinish(s, p, t, false); }, nb::arg("points"),
          nb::arg("triangles"))
      .def("tiles",
           [](const Surface& s, int side) {
             if (side < 1) fail("side must be at least 1");
             auto t = s.tiles(side);
             const size_t n = t.second.size();
             return nb::make_tuple(toArray(std::move(t.first), n, 3), toArray(std::move(t.second), n, 0));
           })
      .def("distance", [](const Surface& s, Rows x) {
        if (x.shape(1) != 3) fail("points must have three columns");
        vector<float> d(x.shape(0));
#pragma omp parallel for
        for (L i = 0; i < (L)d.size(); i++)
          d[i] = s.distance({(float)x.data()[3 * i], (float)x.data()[3 * i + 1], (float)x.data()[3 * i + 2]});
        const size_t n = d.size();
        return toArray(std::move(d), n, 0);
      });
  m.def("crossings", [](Places points, Corners triangles) {
    vector<int32_t> hit;
    {
      nb::gil_scoped_release free;
      vector<F3> p;
      vector<array<int32_t, 3>> tri;
      readMesh(points, triangles, p, tri);
      hit = Crossings(p, tri).find();
    }
    const size_t n = hit.size();
    return toArray(std::move(hit), n, 0);
  });
  m.def("vessel_paths", [](I n, nb::ndarray<const int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> edges) {
    if (edges.shape(1) != 2) fail("edges must have two columns");
    for (size_t k = 0; k < edges.size(); k++)
      if (edges.data()[k] < 0 || edges.data()[k] >= n) fail("an edge names a node that does not exist");
    vector<int32_t> nodes;
    vector<L> from;
    vesselPaths(n, edges.data(), (L)edges.shape(0), nodes, from);
    const size_t a = nodes.size(), b = from.size();
    return nb::make_tuple(toArray(std::move(nodes), a, 0), toArray(std::move(from), b, 0));
  });
  m.attr("SURFACE_CELL") = (int)Surface::ROOT;
  m.def("extract", &extract, nb::arg("source"), nb::arg("offset"), nb::arg("type"), nb::arg("swapped"), nb::arg("shape"),
        nb::arg("spacing"), nb::arg("threshold"), nb::arg("grid"), nb::arg("block"), nb::arg("margin"), nb::arg("threads"),
        nb::arg("details"), nb::arg("contraction"), nb::arg("free_steps"), nb::arg("poly_area"), nb::arg("poly_size"),
        nb::arg("progress").none());
  m.def("max_threads", [] { return omp_get_max_threads(); });
}
