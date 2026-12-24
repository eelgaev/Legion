// NemoChonk's clamped squared ReLU (#1414, src/model/nemochonk/act.rs): relu(c * tanh(x / c))^2 over a
// contiguous F32 tensor in one launch, for ggml's five nodes (scale, tanh, scale, relu, sqr), with
// their bits (relu_clamp.cuh; the same --use_fast_math as ggml-cuda).

#include "relu_clamp.cuh"

#include <cstdint>
#include <cuda_runtime.h>

namespace {

__global__ void relu_clamp_sqr_kernel(const float * x, float * y, const int64_t n, const float inv, const float c) {
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = relu_clamp_sqr(x[i], inv, c);
    }
}

__global__ void relu_clamp_sqr_kernel4(const float4 * x, float4 * y, const int64_t n4, const float inv, const float c) {
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = x[i];
        y[i] = make_float4(relu_clamp_sqr(v.x, inv, c), relu_clamp_sqr(v.y, inv, c), relu_clamp_sqr(v.z, inv, c),
                           relu_clamp_sqr(v.w, inv, c));
    }
}

}  // namespace

// Returns a cudaError_t.
extern "C" int legion_relu_clamp_sqr(const float * x, float * y, int64_t n, float inv, float c, void * stream) {
    auto s = (cudaStream_t) stream;
    if (n <= 0) {
        return cudaSuccess;
    }
    constexpr int threads = 256;
    const bool vec = n % 4 == 0 && (uintptr_t) x % 16 == 0 && (uintptr_t) y % 16 == 0;
    const int64_t work = vec ? n / 4 : n;
    const int64_t blocks = (work + threads - 1) / threads;
    const int grid = (int) (blocks < 4096 ? blocks : 4096);
    if (vec) {
        relu_clamp_sqr_kernel4<<<grid, threads, 0, s>>>((const float4 *) x, (float4 *) y, work, inv, c);
    } else {
        relu_clamp_sqr_kernel<<<grid, threads, 0, s>>>(x, y, n, inv, c);
    }
    return cudaGetLastError();
}
