// Tests for Tensor views: shapes, strides, numel, transfers, fill and copy (contiguous and not).
// Every comparison uses atol = rtol = 0: these operations only move bits, no arithmetic.
#include <vector>
#include "common.cuh"
#include "kernels/tensor_ops.cuh"
#include "tensor.cuh"
#include "tensor_ref.hpp"
#include "testing.hpp"

static bool check(bool cond, const char* name) {
  std::printf("%-28s %s\n", name, cond ? "PASS" : "FAIL");
  return cond;
}

static bool has(const Tensor& t, std::vector<int64_t> shape, std::vector<int64_t> strides) {
  if ((size_t)t.ndim != shape.size()) return false;
  for (int d = 0; d < t.ndim; ++d)
    if (t.shape[d] != shape[d] || t.strides[d] != strides[d]) return false;
  return true;
}

int main() {
  bool ok = true;

  // 1. Shapes, strides and numel of views (host only; `dummy` is never read or written).
  static float dummy[120];
  Tensor a = make_tensor(dummy, {2, 3, 4, 5});
  ok &= check(has(a, {2, 3, 4, 5}, {60, 20, 5, 1}) && a.numel() == 120, "shape/4d strides+numel");
  Tensor b = make_tensor(dummy, {7});
  ok &= check(has(b, {7}, {1}) && b.numel() == 7 && b.is_contiguous(), "shape/1d");
  Tensor c = make_tensor(dummy, {3, 1, 5});
  ok &= check(has(c, {3, 1, 5}, {5, 5, 1}) && c.numel() == 15, "shape/size-1 dim");
  Tensor at = transpose(a, 1, 3);
  ok &= check(has(at, {2, 5, 4, 3}, {60, 1, 5, 20}) && !at.is_contiguous() && at.numel() == 120,
              "shape/transpose view");
  Tensor as = slice(a, 2, 1, 2);
  ok &= check(has(as, {2, 3, 2, 5}, {60, 20, 5, 1}) && as.data == a.data + 5 && !as.is_contiguous(),
              "shape/slice view");

  // 2. Upload/download round trip, size not a multiple of the 256-thread block.
  const int64_t B = 3, T = 37, C = 11;  // 1221 elements
  auto x = random_vector(B * T * C, 1);
  DeviceBuffer<float> dx(B * T * C);
  Tensor tx = make_tensor(dx, {B, T, C});
  tensor_upload(tx, x.data());
  std::vector<float> back(x.size());
  tensor_download(tx, back.data());
  ok &= all_close(back, x, 0.f, 0.f, "transfer/round trip");

  // Multi-block strided path: transpose(0, 2) of (3,37,11) is (11,37,3), strides (1,11,407).
  HostView xv;
  xv.shape[1] = 11; xv.shape[2] = 37; xv.shape[3] = 3;
  xv.strides[1] = 1; xv.strides[2] = 11; xv.strides[3] = 407;
  tensor_download(transpose(tx, 0, 2), back.data());
  ok &= all_close(back, gather_ref(x, xv), 0.f, 0.f, "view/multi-block transpose");

  // 3. Fill a contiguous tensor.
  tensor_fill(tx, 3.25f);
  tensor_download(tx, back.data());
  ok &= all_close(back, std::vector<float>(x.size(), 3.25f), 0.f, 0.f, "fill/contiguous");

  // Base data for the non-contiguous tests: a (2,3,5,7) tensor = 210 elements.
  auto base = random_vector(210, 7);
  DeviceBuffer<float> dbase(210);
  Tensor t4 = make_tensor(dbase, {2, 3, 5, 7});
  tensor_upload(t4, base.data());

  // CPU description of transpose(t4, 1, 3): shape (2,7,5,3), strides written out by hand.
  HostView tv;
  tv.shape[0] = 2; tv.shape[1] = 7; tv.shape[2] = 5; tv.shape[3] = 3;
  tv.strides[0] = 105; tv.strides[1] = 1; tv.strides[2] = 7; tv.strides[3] = 35;
  Tensor tt = transpose(t4, 1, 3);

  // 4. Non-contiguous view: download (gather) and copy into a contiguous tensor.
  std::vector<float> got(210);
  tensor_download(tt, got.data());
  ok &= all_close(got, gather_ref(base, tv), 0.f, 0.f, "view/transpose download");
  DeviceBuffer<float> dout(210);
  Tensor out = make_tensor(dout, {2, 7, 5, 3});
  tensor_copy(out, tt);
  tensor_download(out, got.data());
  ok &= all_close(got, gather_ref(base, tv), 0.f, 0.f, "view/transpose copy");

  // 5. Slice of dim 2, indices [1, 4): shape (2,3,3,7), offset 7.
  HostView sv;
  sv.offset = 7;
  sv.shape[0] = 2; sv.shape[1] = 3; sv.shape[2] = 3; sv.shape[3] = 7;
  sv.strides[0] = 105; sv.strides[1] = 35; sv.strides[2] = 7; sv.strides[3] = 1;
  std::vector<float> sgot(2 * 3 * 3 * 7);
  tensor_download(slice(t4, 2, 1, 3), sgot.data());
  ok &= all_close(sgot, gather_ref(base, sv), 0.f, 0.f, "view/slice download");

  // 6. Fill through a strided view: only the slice changes, the rest is untouched.
  tensor_fill(slice(t4, 2, 1, 3), -2.f);
  std::vector<float> want = base;
  scatter_ref(want, sv, std::vector<float>(sgot.size(), -2.f));
  tensor_download(t4, got.data());
  ok &= all_close(got, want, 0.f, 0.f, "view/slice fill");

  // 7. Upload into a non-contiguous view (scatter), then read the whole buffer back.
  auto y = random_vector(210, 99);
  tensor_upload(tt, y.data());
  scatter_ref(want, tv, y);
  tensor_download(t4, got.data());
  ok &= all_close(got, want, 0.f, 0.f, "view/transpose upload");

  std::printf("%s\n", ok ? "ALL PASS" : "SOME TESTS FAILED");
  return ok ? 0 : 1;
}
