// The routed experts of a prompt step under `--tp 2 --tp-prefill experts` (#1465): this rank's
// experts whole, `down(act(up x))` over the (token, choice) pairs the router gave them, and their
// weighted sum. Kernel bodies only: the plan, the launches (through `legion_whole_experts_kernels`)
// and the cuBLAS products are in src/model/core/whole_experts/cuda.rs. Plain SIMT code, valid on
// every target.
//
// An expert's weights come as two halves (one a rank): of `up` the first and the last half of its
// rows, of `down` of its columns. `dequant` writes a half's MXFP4 blocks (ggml-cuda's
// dequantize_mxfp4, MIT) as F16 into its place in the whole matrix.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/dequantize.cuh"
#include "relu_clamp.cuh"

#include <cstdint>

namespace {

// Pair p's input as F16: x16 [n_pairs][width] from x [n][width], the pair's token pairs[p] / used.
// Grid (n_pairs, ceil(width / 256)), 256 threads.
__global__ void __launch_bounds__(256)
    gather(const float * x, half * x16, const int * pairs, const int width, const int used) {
    const int i = 256 * blockIdx.y + threadIdx.x;
    if (i >= width) {
        return;
    }
    const int p = blockIdx.x;
    x16[(int64_t) p * width + i] = ggml_cuda_cast<half>(x[(int64_t) (pairs[p] / used) * width + i]);
}

// A half's MXFP4 rows of `cols` values (a multiple of 256) at `w`, one after the other, to F16 rows
// `ld` values apart. Grid ceil(rows cols / 2048), 256 threads: 8 groups of 256 values a CTA.
__global__ void __launch_bounds__(256)
    dequant(const char * w, half * y, const int rows, const int cols, const int ld) {
    const int64_t g   = (int64_t) 8 * blockIdx.x + threadIdx.x / 32;
    const int     per = cols / QK_K;
    if (g >= (int64_t) rows * per) {
        return;
    }
    dequantize_mxfp4(w, g, y + (g / per) * ld + (g % per) * QK_K, threadIdx.x % 32);
}

// The clamped squared ReLU of n values, F32 to F16. Grid ceil(n / 256), 256 threads.
__global__ void __launch_bounds__(256) act(const float * h, half * y, const int64_t n, const float inv, const float c) {
    const int64_t i = (int64_t) 256 * blockIdx.x + threadIdx.x;
    if (i < n) {
        y[i] = ggml_cuda_cast<half>(relu_clamp_sqr(h[i], inv, c));
    }
}

// Token t's weighted sum over its choices this rank computed, in choice order: place [n][used] names
// each one's row of out [n_pairs][width], -1 for the other rank's. Grid (n, ceil(width / 256)), 256
// threads.
__global__ void __launch_bounds__(256) weighted_sum(const float * out,
                                                    const float * weights,
                                                    const int *   place,
                                                    float *       dst,
                                                    const int     width,
                                                    const int     used) {
    const int i = 256 * blockIdx.y + threadIdx.x;
    if (i >= width) {
        return;
    }
    const int64_t t   = blockIdx.x;
    float         sum = 0.0f;
    for (int j = 0; j < used; ++j) {
        const int p = place[t * used + j];
        if (p >= 0) {
            sum += weights[t * used + j] * out[(int64_t) p * width + i];
        }
    }
    dst[t * width + i] = sum;
}

}  // namespace

// The kernels as the CUDA runtime knows them (their host stubs), for Rust's cudaLaunchKernel.
extern "C" const void * const legion_whole_experts_kernels[4] = {
    reinterpret_cast<const void *>(&gather),
    reinterpret_cast<const void *>(&dequant),
    reinterpret_cast<const void *>(&act),
    reinterpret_cast<const void *>(&weighted_sum),
};
