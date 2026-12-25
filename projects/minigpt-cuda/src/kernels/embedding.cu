// Token + position embeddings. Forward: a gather from wte, a contiguous read of wpe, one add.
// Backward: a scatter-add into dwte (atomicAdd) and a sum over the batch into dwpe.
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

// Thread idx owns dout[idx] and adds it to row tokens[bt] of dwte. Several (b, t) rows can
// hold the same id, so several threads may update the same dwte address: a plain += would
// lose updates, atomicAdd makes each read-modify-write indivisible. Bad ids add nothing.
__global__ void embedding_backward_dwte_kernel(float* dwte, const float* dout,
                                               const int32_t* tokens, int C, int V, int64_t n) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  int64_t bt = idx / C;    // row of dout: position b * T + t
  int c = (int)(idx % C);  // channel
  int tok = tokens[bt];
  if (tok < 0 || tok >= V) return;  // never index dwte with a bad id
  atomicAdd(&dwte[(int64_t)tok * C + c], dout[idx]);
}

// Thread idx = t * C + c owns dwpe[t, c] and sums dout[b, t, c] over the batch in a register,
// b = 0, 1, ..., B - 1 in that order. One owner per output: no atomics, and the result is
// the same on every run. Consecutive threads read consecutive c, so loads are coalesced.
__global__ void embedding_backward_dwpe_kernel(float* dwpe, const float* dout, int B,
                                               int64_t TC) {
  int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= TC) return;
  float sum = 0.f;
  for (int b = 0; b < B; ++b) sum += dout[b * TC + idx];
  dwpe[idx] += sum;
}

// Grid size for n threads of kBlock, or exit if it does not fit a 1D grid.
unsigned int grid_for(int64_t n, const char* who) {
  int64_t blocks = (n + kBlock - 1) / kBlock;
  if (blocks > 0x7fffffff) {
    std::fprintf(stderr, "%s: too many elements for a 1D grid\n", who);
    std::exit(EXIT_FAILURE);
  }
  return (unsigned int)blocks;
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

void embedding_backward_dwte(float* dwte, const float* dout, const int32_t* tokens, int B, int T,
                             int C, int V) {
  if (B <= 0 || T <= 0 || C <= 0 || V <= 0 || !dwte || !dout || !tokens) {
    std::fprintf(stderr, "embedding_backward_dwte: sizes must be positive, pointers non-null\n");
    std::exit(EXIT_FAILURE);
  }
  int64_t n = (int64_t)B * T * C;
  embedding_backward_dwte_kernel<<<grid_for(n, "embedding_backward_dwte"), kBlock>>>(
      dwte, dout, tokens, C, V, n);
  CUDA_CHECK_LAUNCH();
}

void embedding_backward_dwpe(float* dwpe, const float* dout, int B, int T, int C) {
  if (B <= 0 || T <= 0 || C <= 0 || !dwpe || !dout) {
    std::fprintf(stderr, "embedding_backward_dwpe: sizes must be positive, pointers non-null\n");
    std::exit(EXIT_FAILURE);
  }
  int64_t TC = (int64_t)T * C;
  embedding_backward_dwpe_kernel<<<grid_for(TC, "embedding_backward_dwpe"), kBlock>>>(
      dwpe, dout, B, TC);
  CUDA_CHECK_LAUNCH();
}

void embedding_backward(float* dwte, float* dwpe, const float* dout, const int32_t* tokens,
                        int B, int T, int C, int V) {
  embedding_backward_dwte(dwte, dout, tokens, B, T, C, V);
  embedding_backward_dwpe(dwpe, dout, B, T, C);
}
