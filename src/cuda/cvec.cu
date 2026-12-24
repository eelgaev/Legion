// A control vector applied to a sub-layer's output before it is written to the residual stream
// (src/model/core/cvec.rs, `--control-vector`), in place, one CTA per token:
//
//   add:      x += c * v
//   project:  x -= c * sum_k (h . v_k) v_k      (v_k = sqrt(alpha_k) * unit direction), h = x, or
//             x - base where x already holds the residual the output was added to
//
// with c the token's own factor: tokens of sequences with different settings share a launch, and
// a token with c == 0 is left alone. Plain SIMT code, the same on every target. Rust launches it.

#include "ggml-cuda/common.cuh"

extern "C" {

// Must match src/model/core/cvec.rs (`Args`).
struct legion_cvec {
    float *       x;     // token t's [e] at x + t * x_ld
    const float * dirs;  // [e, r]
    const float * coef;  // [n]
    const float * base;  // null, or token t's [e] at base + t * base_ld
    long long     x_ld, base_ld;
    int           e, r, project;
};
}

namespace {

constexpr int CVEC_THREADS = 512;
constexpr int CVEC_MAX_RANK = 16;  // MAX_RANK in cvec.rs

__global__ void __launch_bounds__(CVEC_THREADS) cvec_kernel(const legion_cvec p) {
    __shared__ float s_sum[CVEC_THREADS / WARP_SIZE];
    const long long t = blockIdx.x;
    const int tid = threadIdx.x;
    float * x = p.x + p.x_ld * t;
    const float * b = p.base ? p.base + p.base_ld * t : nullptr;
    const float c = p.coef[t];
    if (c == 0.0f) {
        return;
    }
    float f[CVEC_MAX_RANK];
    for (int k = 0; k < p.r; ++k) {
        f[k] = c;
        if (p.project) {
            const float * v = p.dirs + (long long) p.e * k;
            float dot = 0.0f;
            for (int i = tid; i < p.e; i += CVEC_THREADS) {
                dot += (b ? x[i] - b[i] : x[i]) * v[i];
            }
            dot = block_reduce<block_reduce_method::SUM, CVEC_THREADS>(dot, s_sum);
            f[k] = -c * dot;
            __syncthreads();
        }
    }
    for (int i = tid; i < p.e; i += CVEC_THREADS) {
        float h = x[i];
        for (int k = 0; k < p.r; ++k) {
            h += f[k] * p.dirs[(long long) p.e * k + i];
        }
        x[i] = h;
    }
}

}  // namespace

// The kernel as the CUDA runtime knows it, for Rust's launch (see gate_q8.cu).
extern "C" const void * const legion_cvec_kernel = reinterpret_cast<const void *>(&cvec_kernel);
