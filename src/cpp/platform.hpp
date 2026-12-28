// Everything that depends on the compiler or the operating system.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#else
#include <chrono>
static inline int omp_get_max_threads() {
  return 1;
}
static inline int omp_get_thread_num() {
  return 0;
}
static inline void omp_set_num_threads(int) {}
static inline double omp_get_wtime() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#undef near  // old Windows keywords that clash with ordinary names
#undef far
#undef small
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
using namespace std;
typedef int32_t I;
typedef int64_t L;
typedef array<double, 3> P;

static inline double now() {
  return omp_get_wtime();
}
[[noreturn]] static inline void fail(const string& m) {
  throw runtime_error(m);
}
static inline void releaseMemory() {
#ifdef __GLIBC__
  malloc_trim(0);  // hand freed block memory back before the next stage
#endif
}

// Reads any part of a file, from several threads at once.
struct ReadFileAt {
#ifdef _WIN32
  HANDLE h;
  explicit ReadFileAt(const string& f) {
    int n = MultiByteToWideChar(CP_UTF8, 0, f.c_str(), -1, nullptr, 0);
    wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, f.c_str(), -1, &w[0], n);
    h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) fail("cannot open " + f);
  }
  ~ReadFileAt() { CloseHandle(h); }
  int64_t size() const {
    LARGE_INTEGER s;
    return GetFileSizeEx(h, &s) ? s.QuadPart : 0;
  }
  void read(uint8_t* o, int64_t n, int64_t at) const {
    while (n > 0) {
      OVERLAPPED p{};
      p.Offset = (DWORD)at;
      p.OffsetHigh = (DWORD)(at >> 32);
      DWORD k = 0;
      if (!ReadFile(h, o, (DWORD)min<int64_t>(n, 1 << 30), &k, &p) || !k) fail("the volume file is too short");
      o += k, n -= k, at += k;
    }
  }
#else
  int fd;
  explicit ReadFileAt(const string& f) : fd(::open(f.c_str(), O_RDONLY)) {
    if (fd < 0) fail("cannot open " + f);
  }
  ~ReadFileAt() { ::close(fd); }
  int64_t size() const {
    struct stat s;
    return fstat(fd, &s) == 0 ? (int64_t)s.st_size : 0;
  }
  void read(uint8_t* o, int64_t n, int64_t at) const {
    while (n > 0) {
      ssize_t k = ::pread(fd, o, min<int64_t>(n, 1 << 30), at);
      if (k <= 0) fail("the volume file is too short");
      o += k, n -= k, at += k;
    }
  }
#endif
  ReadFileAt(const ReadFileAt&) = delete;
};

// Sorts chunks in parallel, then merges neighbours pair by pair. Elements must differ or be interchangeable.
template <class R>
static void parallelSort(R a, R b) {
  const int64_t n = b - a;
  int parts = 1;
  while (parts < omp_get_max_threads()) parts *= 2;
  if (n < 20000 || parts == 1) {
    sort(a, b);
    return;
  }
  auto at = [&](int64_t i) { return a + n * i / parts; };
#pragma omp parallel for schedule(dynamic, 1)
  for (int i = 0; i < parts; i++) sort(at(i), at(i + 1));
  for (int w = 1; w < parts; w *= 2)
#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < parts; i += 2 * w) inplace_merge(at(i), at(i + w), at(i + 2 * w));
}

// Reports how far a run is. `tell` may throw to stop the run.
struct Progress {
  function<void(const char*, int64_t, int64_t)> call;
  void tell(const char* stage, int64_t done, int64_t total) const {
    if (call) call(stage, done, total);
  }
};

// Runs the blocks of one stage. An error may not leave a parallel loop, so the first one is kept and thrown by check().
struct Jobs {
  Progress* progress;
  const char* stage;
  int64_t total, done = 0;
  mutex lock;
  atomic<bool> stopped{false};
  exception_ptr error;
  Jobs(Progress* p, const char* s, int64_t n) : progress(p), stage(s), total(n) {}
  template <class F>
  void run(F f) {
    if (stopped) return;
    try {
      f();
      lock_guard<mutex> l(lock);
      done++;
      if (progress && !stopped) progress->tell(stage, done, total);
    } catch (...) {
      keep(current_exception());
    }
  }
  void keep(exception_ptr e) {
    static mutex m;
    lock_guard<mutex> l(m);
    if (!error) error = e;
    stopped = true;
  }
  void check() const {
    if (error) rethrow_exception(error);
  }
};
