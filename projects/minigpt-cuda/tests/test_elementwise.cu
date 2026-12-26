// Tests for the element-wise kernels (add, scale, residual add) on both paths against the CPU
// reference. Sizes include n % 4 != 0 (the float4 tail) and n not a multiple of the 256-thread
// block; pointer offsets of 1 to 3 floats exercise the misaligned fallback.
//
// Tolerance: zero. Every output is a single FP32 add or multiply, which IEEE 754 rounds
// correctly to the same float on the CPU and the GPU: no sum of many terms, no order to
// change, nothing an FMA could fuse. So the results must match bit for bit.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "common.cuh"
#include "elementwise_ref.hpp"
#include "kernels/elementwise.cuh"
#include "testing.hpp"

enum class Op { Add, Scale, Residual };
constexpr float kS = 0.1f;   // not a power of two, so s * x really rounds
constexpr int kGuard = 5;    // extra floats after each array that must stay untouched

static bool check(bool cond, const char* name) {
  std::printf("%-28s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

static bool same_bits(const std::vector<float>& got, const std::vector<float>& want) {
  return got.size() == want.size() &&
         std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0;
}

static const char* path_name(ElementwisePath p) {
  return p == ElementwisePath::Scalar ? "scalar" : p == ElementwisePath::Vec4 ? "vec4" : "auto";
}

// Runs one op on n elements that start off_out, off_a and off_b floats into their buffers.
// Each buffer holds kGuard floats past its end. Returns true when every float of every buffer
// (outputs, inputs, the floats before the offset and the guards) equals what the CPU
// reference predicts, bit for bit. Residual uses buffer a as x and b as y.
static bool run_case(Op op, ElementwisePath path, int64_t n, int off_out, int off_a, int off_b,
                     uint32_t seed) {
  auto a = random_vector(off_a + n + kGuard, seed);
  auto b = random_vector(off_b + n + kGuard, seed + 1);
  auto out = random_vector(off_out + n + kGuard, seed + 2);  // stale values to overwrite

  // Expected buffers: inputs unchanged except where the op writes.
  std::vector<float> want_a = a, want_out = out;
  std::vector<float> xa(a.begin() + off_a, a.begin() + off_a + n);
  std::vector<float> yb(b.begin() + off_b, b.begin() + off_b + n);
  if (op == Op::Add) {
    auto r = add_ref(xa, yb);
    std::copy(r.begin(), r.end(), want_out.begin() + off_out);
  } else if (op == Op::Scale) {
    auto r = scale_ref(xa, kS);
    std::copy(r.begin(), r.end(), want_out.begin() + off_out);
  } else {
    residual_add_ref(xa, yb);
    std::copy(xa.begin(), xa.end(), want_a.begin() + off_a);
  }

  DeviceBuffer<float> d_a(a.size()), d_b(b.size()), d_out(out.size());
  d_a.upload(a.data());
  d_b.upload(b.data());
  d_out.upload(out.data());
  float* pa = d_a.data() + off_a;
  float* pb = d_b.data() + off_b;
  float* po = d_out.data() + off_out;
  if (op == Op::Add) elementwise_add(po, pa, pb, n, path);
  else if (op == Op::Scale) elementwise_scale(po, pa, kS, n, path);
  else residual_add(pa, pb, n, path);

  std::vector<float> got_a(a.size()), got_b(b.size()), got_out(out.size());
  d_a.download(got_a.data());
  d_b.download(got_b.data());
  d_out.download(got_out.data());
  return same_bits(got_a, want_a) && same_bits(got_b, b) && same_bits(got_out, want_out);
}

int main() {
  bool ok = true;
  const Op ops[] = {Op::Add, Op::Scale, Op::Residual};
  const char* op_names[] = {"add", "scale", "residual"};

  // 1. Sizes, aligned pointers, every op on every path. n = 1, 2, 3 is only the float4 tail;
  //    3,000,001 needs several grid-stride iterations per thread on any GPU with fewer than
  //    1,400 SMs (the grid is capped at 8 blocks of 256 threads per SM).
  const int64_t sizes[] = {1, 2, 3, 4, 5, 7, 8, 255, 256, 257, 1021, 1024, 1027, 65537, 3000001};
  const ElementwisePath paths[] = {ElementwisePath::Scalar, ElementwisePath::Vec4,
                                   ElementwisePath::Auto};
  for (int o = 0; o < 3; ++o) {
    for (ElementwisePath p : paths) {
      bool good = true;
      for (int64_t n : sizes) {
        bool g = run_case(ops[o], p, n, 0, 0, 0, (uint32_t)(n + 7 * o));
        if (!g) std::printf("  first failing size: n = %lld\n", (long long)n);
        good = good && g;
        if (!good) break;
      }
      char label[48];
      std::snprintf(label, sizeof label, "sizes/%s/%s", op_names[o], path_name(p));
      ok &= check(good, label);
    }
  }

  // 2. Alignment predicate on a cudaMalloc pointer (aligned to at least 256 bytes).
  {
    DeviceBuffer<float> buf(16);
    const float* p = buf.data();
    bool good = is_vec4_aligned(p) && !is_vec4_aligned(p + 1) && !is_vec4_aligned(p + 2) &&
                !is_vec4_aligned(p + 3) && is_vec4_aligned(p + 4);
    ok &= check(good, "align/predicate");
  }

  // 3. Misaligned pointers: every buffer offset by 1, 2 or 3 floats (4, 8 or 12 bytes), and
  //    mixed cases where only one pointer is misaligned. Auto must fall back to the scalar
  //    path and still be exact; offset 4 (16 bytes) is aligned again and takes the vec4 path.
  {
    const int offs[][3] = {{1, 1, 1}, {2, 2, 2}, {3, 3, 3}, {0, 1, 0}, {0, 0, 3},
                           {2, 0, 0}, {4, 4, 4}, {4, 0, 8}};
    for (int o = 0; o < 3; ++o) {
      for (ElementwisePath p : {ElementwisePath::Scalar, ElementwisePath::Auto}) {
        bool good = true;
        for (const auto& f : offs)
          for (int64_t n : {1027, 4099}) good = good && run_case(ops[o], p, n, f[0], f[1], f[2], 99);
        char label[48];
        std::snprintf(label, sizeof label, "offset/%s/%s", op_names[o], path_name(p));
        ok &= check(good, label);
      }
    }
  }

  // 4. In place: out is the same pointer as an input, on both paths.
  {
    const int64_t n = 1027;
    auto a = random_vector(n, 61), b = random_vector(n, 62);
    for (ElementwisePath p : {ElementwisePath::Scalar, ElementwisePath::Vec4}) {
      DeviceBuffer<float> d_a(n), d_b(n);
      d_a.upload(a.data());
      d_b.upload(b.data());
      elementwise_add(d_b.data(), d_a.data(), d_b.data(), n, p);  // b = a + b
      elementwise_scale(d_a.data(), d_a.data(), kS, n, p);        // a = s * a
      std::vector<float> got_a(n), got_b(n);
      d_a.download(got_a.data());
      d_b.download(got_b.data());
      char label[48];
      std::snprintf(label, sizeof label, "inplace/%s", path_name(p));
      ok &= check(same_bits(got_b, add_ref(a, b)) && same_bits(got_a, scale_ref(a, kS)), label);
    }
  }

  // 5. Residual add accumulates: three calls add y three times, in order, like three
  //    micro-batches adding their gradient into the same buffer.
  {
    const int64_t n = 2051;
    auto x = random_vector(n, 71), y = random_vector(n, 72);
    DeviceBuffer<float> d_x(n), d_y(n);
    d_x.upload(x.data());
    d_y.upload(y.data());
    for (int k = 0; k < 3; ++k) {
      residual_add(d_x.data(), d_y.data(), n);
      residual_add_ref(x, y);
    }
    std::vector<float> got(n);
    d_x.download(got.data());
    ok &= check(same_bits(got, x), "residual/accumulate x3");
  }

  // 6. n == 0 is a no-op: no launch, no pointer use (null pointers are fine), no error.
  {
    elementwise_add(nullptr, nullptr, nullptr, 0);
    elementwise_scale(nullptr, nullptr, kS, 0, ElementwisePath::Vec4);
    residual_add(nullptr, nullptr, 0, ElementwisePath::Scalar);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check(cudaGetLastError() == cudaSuccess, "empty/n=0");
  }

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
