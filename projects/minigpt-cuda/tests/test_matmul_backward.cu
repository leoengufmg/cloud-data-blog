// Tests for the matmul backward pass: matmul_backward, matmul_transpose, matmul_bias_backward.
// For out = a · b + bias with a (M, K), b (K, N) and a given dout (M, N):
//   da = dout · bᵀ (M, K)    db = aᵀ · dout (K, N)    dbias = column sum of dout (N)
// The GPU computes da and db with the forward kernels on transposed copies, so every case runs
// with each MatmulKernel. The CPU reference (ref/matmul_ref.hpp) loops over the definitions
// directly, with no transposes, in double.
//
// Tolerance for random inputs, per element: |got - ref| <= gamma(L + 1) * s, where L is the
// length of the sum (N for da, M for db and dbias), s the sum of |terms| from the reference,
// gamma(j) = j * u / (1 - j * u) and u = 2^-24. Any order of FP32 multiply-adds over L terms is
// within gamma(L) * s of the exact value (Higham, ch. 3), and the reference's own rounding to
// float adds at most u * s; gamma(L) + u <= gamma(L + 1). The transpose is a copy, so it adds no
// error, and padded terms in the tiled kernels are 0 * 0, exact zeros.
// Integer inputs give exact sums in any order: bit-exact checks. Finally, a finite-difference
// test checks the gradients against the forward pass itself, with no reference formula.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "common.cuh"
#include "kernels/matmul.cuh"
#include "matmul_ref.hpp"
#include "testing.hpp"

constexpr int kGuard = 7;            // floats past the end of every output that must stay untouched
constexpr float kStale = -12345.0f;  // what outputs hold before the call
const MatmulKernel kKernels[] = {MatmulKernel::Naive, MatmulKernel::Tiled, MatmulKernel::RegTiled};

static const char* kernel_name(MatmulKernel k) {
  return k == MatmulKernel::Naive ? "naive" : k == MatmulKernel::Tiled ? "tiled" : "reg";
}

static bool check(bool cond, const char* name) {
  std::printf("%-40s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

static bool guards_ok(const std::vector<float>& v, size_t n) {
  for (size_t i = n; i < v.size(); ++i)
    if (std::memcmp(&v[i], &kStale, sizeof(float)) != 0) return false;
  return true;
}

static bool same_bits(const std::vector<float>& got, const std::vector<float>& want) {
  return got.size() >= want.size() &&
         std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0;
}

struct GpuGrads {
  std::vector<float> da, db, dbias;  // each with kGuard stale floats after its elements
  bool guards = true;                // every output's guards and scratch's guards untouched
};

// Runs matmul_backward with all three outputs (or the ones asked for: the others get null).
static GpuGrads run_gpu(const std::vector<float>& dout, const std::vector<float>& a,
                        const std::vector<float>& b, int M, int K, int N, MatmulKernel kernel,
                        bool want_da = true, bool want_db = true, bool want_dbias = true) {
  const size_t n_da = (size_t)M * K, n_db = (size_t)K * N, n_scratch =
      matmul_backward_scratch_floats(M, K, N);
  GpuGrads g;
  g.da.assign(n_da + kGuard, kStale);
  g.db.assign(n_db + kGuard, kStale);
  g.dbias.assign((size_t)N + kGuard, kStale);
  std::vector<float> scratch(n_scratch + kGuard, kStale);
  DeviceBuffer<float> d_dout(dout.size()), d_a(a.size()), d_b(b.size());
  DeviceBuffer<float> d_da(g.da.size()), d_db(g.db.size()), d_dbias(g.dbias.size()),
      d_scratch(scratch.size());
  if (!dout.empty()) d_dout.upload(dout.data());
  if (!a.empty()) d_a.upload(a.data());
  if (!b.empty()) d_b.upload(b.data());
  d_da.upload(g.da.data());
  d_db.upload(g.db.data());
  d_dbias.upload(g.dbias.data());
  d_scratch.upload(scratch.data());
  matmul_backward(want_da ? d_da.data() : nullptr, want_db ? d_db.data() : nullptr,
                  want_dbias ? d_dbias.data() : nullptr, d_dout.data(), d_a.data(), d_b.data(),
                  M, K, N, n_scratch ? d_scratch.data() : nullptr, kernel);
  d_da.download(g.da.data());
  d_db.download(g.db.data());
  d_dbias.download(g.dbias.data());
  d_scratch.download(scratch.data());
  g.guards = guards_ok(g.da, n_da) && guards_ok(g.db, n_db) && guards_ok(g.dbias, N) &&
             guards_ok(scratch, n_scratch);
  return g;
}

// Largest err / tol over one gradient; returns -1 if any element is outside its bound.
static double worst_ratio(const std::vector<float>& got, const std::vector<float>& want,
                          const std::vector<double>& s, int L) {
  const double u = std::ldexp(1.0, -24);
  const double gamma = (L + 1) * u / (1.0 - (L + 1) * u);
  double worst = 0.0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double err = std::fabs((double)got[i] - want[i]), tol = gamma * s[i];
    if (!(err <= tol)) return -1.0;  // NaN lands here too
    if (tol > 0 && err / tol > worst) worst = err / tol;
  }
  return worst;
}

// Random inputs in [-1, 1]: da, db and dbias each within gamma(L + 1) * s of the reference.
static bool random_case(int M, int K, int N, MatmulKernel kernel, uint32_t seed) {
  auto dout = random_vector((size_t)M * N, seed);
  auto a = random_vector((size_t)M * K, seed + 1);
  auto b = random_vector((size_t)K * N, seed + 2);
  auto want = matmul_backward_ref(dout, a, b, M, K, N);
  auto got = run_gpu(dout, a, b, M, K, N, kernel);
  const double r_da = worst_ratio(got.da, want.da, want.da_abs, N);
  const double r_db = worst_ratio(got.db, want.db, want.db_abs, M);
  const double r_dbias = worst_ratio(got.dbias, want.dbias, want.dbias_abs, M);
  char label[80];
  std::snprintf(label, sizeof label, "random/%s/%dx%dx%d", kernel_name(kernel), M, K, N);
  if (r_da >= 0 && r_db >= 0 && r_dbias >= 0 && got.guards) {
    double worst = r_da > r_db ? r_da : r_db;
    if (r_dbias > worst) worst = r_dbias;
    std::printf("%-40s PASS  max err/tol=%.3f\n", label, worst);
    return true;
  }
  std::printf("%-40s FAIL  %s%s%s%s\n", label, r_da < 0 ? "da " : "", r_db < 0 ? "db " : "",
              r_dbias < 0 ? "dbias " : "", got.guards ? "" : "wrote past the end");
  return false;
}

// Integers in [-2, 2]: every product and partial sum is an integer far below 2^24, exact in
// FP32 in any order, so all three gradients must match the reference bit for bit.
// Adding +0.f turns a -0 from std::round into +0, so no sign-of-zero differences can appear.
static bool exact_case(int M, int K, int N, MatmulKernel kernel, uint32_t seed) {
  auto to_int = [](std::vector<float> v) {
    for (float& x : v) x = std::round(2.f * x) + 0.f;
    return v;
  };
  auto dout = to_int(random_vector((size_t)M * N, seed));
  auto a = to_int(random_vector((size_t)M * K, seed + 1));
  auto b = to_int(random_vector((size_t)K * N, seed + 2));
  auto want = matmul_backward_ref(dout, a, b, M, K, N);
  auto got = run_gpu(dout, a, b, M, K, N, kernel);
  char label[80];
  std::snprintf(label, sizeof label, "exact/%s/%dx%dx%d", kernel_name(kernel), M, K, N);
  return check(same_bits(got.da, want.da) && same_bits(got.db, want.db) &&
                   same_bits(got.dbias, want.dbias) && got.guards,
               label);
}

// The transpose is a copy: bit-exact, and nothing written past (cols * rows).
static bool transpose_case(int rows, int cols, uint32_t seed) {
  auto in = random_vector((size_t)rows * cols, seed);
  std::vector<float> want((size_t)rows * cols), got((size_t)rows * cols + kGuard, kStale);
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c) want[(size_t)c * rows + r] = in[(size_t)r * cols + c];
  DeviceBuffer<float> d_in(in.size()), d_out(got.size());
  d_in.upload(in.data());
  d_out.upload(got.data());
  matmul_transpose(d_out.data(), d_in.data(), rows, cols);
  d_out.download(got.data());
  char label[80];
  std::snprintf(label, sizeof label, "transpose/%dx%d", rows, cols);
  return check(same_bits(got, want) && guards_ok(got, want.size()), label);
}

// Finite differences on a small case, with no formula for the gradient: only the forward pass.
// Loss L = sum over m, n of w[m, n] * out[m, n] with fixed random weights w, so dL/dout = w and
// the backward pass is run with dout = w. For each parameter x (every entry of a, b and bias):
//   dL/dx ~ (L(x + h) - L(x - h)) / ((x + h) - (x - h))
// L is linear in any single entry, so this central difference is exact in exact arithmetic for
// any h: there is no truncation error, only rounding. A large step, h = 0.5, keeps rounding
// small; dividing by the actual float difference (x + h) - (x - h) removes the input rounding.
// Tolerance 1e-4, about twice this bound for M = 3, K = 4, N = 5 and inputs in [-1, 1]:
//   one forward output: s <= 1.5 + 3 + 1 = 5.5 (one perturbed entry), error <= gamma(5) * 5.5
//     < 1.7e-6; L sums 15 of them with |w| <= 1 in double: error < 2.5e-5 per evaluation
//   the difference quotient: (2 * 2.5e-5) / 1.0 = 5e-5; the GPU gradient itself: < 1.5e-6
static bool finite_difference_case(MatmulKernel kernel) {
  const int M = 3, K = 4, N = 5;
  const float h = 0.5f;
  auto a = random_vector((size_t)M * K, 401);
  auto b = random_vector((size_t)K * N, 402);
  auto bias = random_vector(N, 403);
  auto w = random_vector((size_t)M * N, 404);  // dL/dout

  DeviceBuffer<float> d_a(a.size()), d_b(b.size()), d_bias(bias.size()), d_out((size_t)M * N);
  std::vector<float> out((size_t)M * N);
  auto loss = [&]() {  // forward on the GPU with the current a, b, bias; L in double on the host
    d_a.upload(a.data());
    d_b.upload(b.data());
    d_bias.upload(bias.data());
    matmul_forward(d_out.data(), d_a.data(), d_b.data(), d_bias.data(), M, K, N, kernel);
    d_out.download(out.data());
    double L = 0.0;
    for (size_t i = 0; i < out.size(); ++i) L += (double)w[i] * out[i];
    return L;
  };
  auto grads = run_gpu(w, a, b, M, K, N, kernel);  // analytic gradients, dout = w

  double max_err = 0.0;
  bool nan_seen = false;  // a NaN gradient or loss must fail even if later errors are finite
  auto probe = [&](std::vector<float>& param, const std::vector<float>& grad) {
    for (size_t i = 0; i < param.size(); ++i) {
      const float x = param[i], xp = x + h, xm = x - h;
      param[i] = xp;
      const double Lp = loss();
      param[i] = xm;
      const double Lm = loss();
      param[i] = x;
      const double fd = (Lp - Lm) / ((double)xp - xm);
      const double err = std::fabs(fd - grad[i]);
      if (std::isnan(err)) nan_seen = true;
      else if (err > max_err) max_err = err;
    }
  };
  probe(a, grads.da);
  probe(b, grads.db);
  probe(bias, grads.dbias);
  const bool ok = !nan_seen && max_err <= 1e-4 && grads.guards;
  char label[80];
  std::snprintf(label, sizeof label, "finite-diff/%s/%dx%dx%d", kernel_name(kernel), M, K, N);
  std::printf("%-40s %s  max |fd - grad|=%.3e\n", label, ok ? "PASS" : "FAIL", max_err);
  return ok;
}

int main() {
  bool ok = true;
  uint32_t seed = 1;

  // 1. Random inputs against the CPU reference, with every forward kernel.
  //    Odd shapes (37x53x29, 65x17x95, 129x65x257: no size a multiple of any tile), a single
  //    element, one row and one column, M = 2000 (long sums for db and dbias, 250 column-sum
  //    rows per thread), K = 1000 (da sums only 8 terms, db is 1000 x 8), and a slice of a
  //    GPT-2 small layer whose sizes are multiples of 4 (RegTiled takes its float4 path on
  //    both transposed products).
  const int shapes[][3] = {{37, 53, 29}, {1, 1, 1},     {65, 17, 95},  {1, 64, 33},
                           {33, 64, 1},  {2000, 5, 70}, {70, 1000, 8}, {129, 65, 257},
                           {64, 768, 256}};
  for (const auto& s : shapes)
    for (MatmulKernel k : kKernels) ok &= random_case(s[0], s[1], s[2], k, seed += 3);

  // 2. Bit-exact integer cases. The longest sum, 2000 terms of |product| <= 4, stays below 2^13.
  ok &= exact_case(65, 68, 132, MatmulKernel::RegTiled, 101);
  ok &= exact_case(129, 17, 95, MatmulKernel::Tiled, 102);
  ok &= exact_case(2000, 3, 33, MatmulKernel::Naive, 103);

  // 3. The transpose on its own: tile-sized, one row, one column, sizes on both sides of 32.
  const int tshapes[][2] = {{1, 1}, {32, 32}, {33, 65}, {1, 1000}, {1000, 1}, {97, 31}};
  for (const auto& t : tshapes) ok &= transpose_case(t[0], t[1], seed += 3);

  // 4. Hand-worked: dout = [[1, 2], [3, 4]], a = [[1, 0, 2], [0, 1, -1]],
  //    b = [[1, 2], [0, 1], [3, -1]] (M = 2, K = 3, N = 2).
  //    da = dout · bᵀ = [[5, 2, 1], [11, 4, 5]]
  //    db = aᵀ · dout = [[1, 2], [3, 4], [-1, 0]]     dbias = [4, 6]
  {
    std::vector<float> dout = {1, 2, 3, 4}, a = {1, 0, 2, 0, 1, -1}, b = {1, 2, 0, 1, 3, -1};
    auto g = run_gpu(dout, a, b, 2, 3, 2, MatmulKernel::RegTiled);
    ok &= check(same_bits(g.da, {5, 2, 1, 11, 4, 5}) && same_bits(g.db, {1, 2, 3, 4, -1, 0}) &&
                    same_bits(g.dbias, {4, 6}) && g.guards,
                "known/reg/2x3x2");
  }

  // 5. Skipping gradients: each output alone (the others null) matches the full run bit for
  //    bit and leaves the skipped buffers untouched (they stay stale, so guards_ok covers them).
  {
    const int M = 45, K = 33, N = 70;
    auto dout = random_vector((size_t)M * N, 501);
    auto a = random_vector((size_t)M * K, 502);
    auto b = random_vector((size_t)K * N, 503);
    const auto k = MatmulKernel::Tiled;
    auto all = run_gpu(dout, a, b, M, K, N, k);
    auto only_da = run_gpu(dout, a, b, M, K, N, k, true, false, false);
    auto only_db = run_gpu(dout, a, b, M, K, N, k, false, true, false);
    auto only_dbias = run_gpu(dout, a, b, M, K, N, k, false, false, true);
    bool g = only_da.da == all.da && guards_ok(only_da.db, 0) && guards_ok(only_da.dbias, 0) &&
             only_db.db == all.db && guards_ok(only_db.da, 0) && guards_ok(only_db.dbias, 0) &&
             only_dbias.dbias == all.dbias && guards_ok(only_dbias.da, 0) &&
             guards_ok(only_dbias.db, 0) && only_da.guards && only_db.guards && only_dbias.guards;
    ok &= check(g, "skip/one-output-at-a-time");
  }

  // 6. Empty sizes. Inputs that are not read may be null, and so may scratch.
  {
    // N == 0: da is an empty sum, so zeros; db and dbias have no elements. dout, b null.
    const int M = 5, K = 7;
    std::vector<float> da((size_t)M * K + kGuard, kStale);
    DeviceBuffer<float> d_da(da.size());
    d_da.upload(da.data());
    matmul_backward(d_da.data(), nullptr, nullptr, nullptr, nullptr, nullptr, M, K, 0, nullptr);
    d_da.download(da.data());
    ok &= check(same_bits(da, std::vector<float>((size_t)M * K, 0.f)) && guards_ok(da, M * K),
                "empty/N=0: da = 0");
  }
  {
    // M == 0: db and dbias are empty sums, so zeros; da has no elements. dout, a null.
    const int K = 6, N = 9;
    std::vector<float> db((size_t)K * N + kGuard, kStale), dbias(N + kGuard, kStale);
    DeviceBuffer<float> d_db(db.size()), d_dbias(dbias.size());
    d_db.upload(db.data());
    d_dbias.upload(dbias.data());
    matmul_backward(nullptr, d_db.data(), d_dbias.data(), nullptr, nullptr, nullptr, 0, K, N,
                    nullptr);
    d_db.download(db.data());
    d_dbias.download(dbias.data());
    ok &= check(same_bits(db, std::vector<float>((size_t)K * N, 0.f)) && guards_ok(db, K * N) &&
                    same_bits(dbias, std::vector<float>(N, 0.f)) && guards_ok(dbias, N),
                "empty/M=0: db = 0, dbias = 0");
  }
  {
    // K == 0: da and db have no elements, dbias is still the column sum of dout.
    const int M = 4, N = 10;
    auto dout = random_vector((size_t)M * N, 601);
    auto want = matmul_backward_ref(dout, {}, {}, M, 0, N);
    auto got = run_gpu(dout, {}, {}, M, 0, N, MatmulKernel::RegTiled);
    ok &= check(worst_ratio(got.dbias, want.dbias, want.dbias_abs, M) >= 0 && got.guards,
                "empty/K=0: dbias = column sum");
  }
  {
    // Nothing at all: every size 0 and every pointer null is a valid no-op.
    matmul_backward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    ok &= check(cudaGetLastError() == cudaSuccess, "empty/all zero");
  }

  // 7. Finite differences: the gradients agree with the forward pass they differentiate.
  for (MatmulKernel k : kKernels) ok &= finite_difference_case(k);

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
