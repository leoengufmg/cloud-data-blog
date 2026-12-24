// Token + position embedding forward: a gather from wte, a contiguous read of wpe, one add.
#include <cmath>
#include "common.cuh"
#include "embedding.cuh"

namespace {

constexpr int kBlock = 256;

// Thread idx owns out[idx], with idx = (b * T + t) * C + c. Consecutive threads take
// consecutive c, so a warp reads 32 neighboring floats of one wte row and one wpe row
// and writes 32 neighboring floats of out: every access is coalesced.
__global__ void embedding_forward_kernel(float* out, const int32_t* tokens, const float* wte,
                                         const float* wpe, int T, int C, int V, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t bt = idx / C;    // row of out: position b * T + t
  int c = (int)(idx % C);  // channel
  int t = (int)(bt % T);   // position in the sequence
  int tok = tokens[bt];
  if (tok < 0 || tok >= V) {  // never index wte with a bad id
    out[idx] = NAN;
    return;
  }
  out[idx] = wte[(int64_t)tok * C + c] + wpe[(int64_t)t * C + c];
}

}  // namespace

void embedding_forward(float* out, const int32_t* tokens, const float* wte, const float* wpe,
                       int B, int T, int C, int V) {
  if (B <= 0 || T <= 0 || C <= 0 || V <= 0 || !out || !tokens || !wte || !wpe) {
    std::fprintf(stderr, "embedding_forward: sizes must be positive and pointers non-null\n");
    std::exit(EXIT_FAILURE);
  }
  int64_t n = (int64_t)B * T * C;
  int64_t blocks = (n + kBlock - 1) / kBlock;
  if (blocks > 0x7fffffff) {
    std::fprintf(stderr, "embedding_forward: B * T * C too large for a 1D grid\n");
    std::exit(EXIT_FAILURE);
  }
  embedding_forward_kernel<<<(unsigned int)blocks, kBlock>>>(out, tokens, wte, wpe, T, C, V, n);
  CUDA_CHECK_LAUNCH();
}
