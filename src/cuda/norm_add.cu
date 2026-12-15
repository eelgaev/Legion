// norm_add (#1131): add(mul(rms_norm(x, eps), w), a) for a few rows, with the bits of ggml-cuda's
// fused rms_norm + mul + add (norm.cu's rms_norm_f32<1024, true, true> for rows of 1024 columns
// or more, <256, ...> below), but each row spread over several blocks.
//
// ggml-cuda runs one block a row, so a decode step's norm of 1-4 rows of 5,376 columns runs on
// 1-4 of the GPU's SMs. Here every block of a row computes the row's sum of squares exactly as
// ggml's one block does (the same threads over the same columns, warp_reduce_sum, the warp sums
// reduced by warp 0), so all of them get the same scale, and each writes only its own slice of
// the columns, every element by ggml's expression `scale * x * w + a`.

#include <cuda_runtime.h>
#include <stdint.h>

extern "C" {

struct legion_norm_add {
    const float * x;  // [ncols, n_rows]: row r at x + r * x_ld
    int64_t x_ld;
    const float * w;  // [ncols]
    const float * a;  // [ncols, n_rows]: row r at a + r * a_ld
    int64_t a_ld;
    float * out;      // [ncols, n_rows] contiguous
    int32_t ncols, n_rows, parts;
    float eps;
};

int legion_norm_add_launch(const legion_norm_add * p, void * stream);

}  // extern "C"

namespace {

// ggml-cuda's warp_reduce_sum (common.cuh): butterfly over the 32 lanes.
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(0xffffffff, x, offset, 32);
    }
    return x;
}

// Block (part, row): the row's scale in ggml's order, then the part's slice of the columns.
template <int BLOCK>
__global__ void norm_add_kernel(legion_norm_add p) {
    __shared__ float s_sum[32];
    const int64_t row = blockIdx.y;
    const int tid = threadIdx.x;
    const float * x = p.x + row * p.x_ld;
    float tmp = 0.0f;
    for (int col = tid; col < p.ncols; col += BLOCK) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    tmp = warp_sum(tmp);
    if (BLOCK > 32) {
        if (tid % 32 == 0) {
            s_sum[tid / 32] = tmp;
        }
        __syncthreads();
        tmp = tid % 32 < BLOCK / 32 ? s_sum[tid % 32] : 0.0f;
        tmp = warp_sum(tmp);
    }
    const int ncols = p.ncols;
    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + p.eps);
    const int slice = (ncols + p.parts - 1) / p.parts;
    const int lo = blockIdx.x * slice;
    const int hi = min(ncols, lo + slice);
    const float * a = p.a + row * p.a_ld;
    float * out = p.out + row * (int64_t) ncols;
    for (int col = lo + tid; col < hi; col += BLOCK) {
        out[col] = scale * x[col] * p.w[col] + a[col];
    }
}

}  // namespace

int legion_norm_add_launch(const legion_norm_add * p, void * stream) {
    if (p->ncols < 1 || p->n_rows < 1 || p->n_rows > 65535 || p->parts < 1) {
        return -1;
    }
    const dim3 grid((unsigned) p->parts, (unsigned) p->n_rows, 1);
    if (p->ncols < 1024) {
        norm_add_kernel<256><<<grid, 256, 0, (cudaStream_t) stream>>>(*p);
    } else {
        norm_add_kernel<1024><<<grid, 1024, 0, (cudaStream_t) stream>>>(*p);
    }
    return (int) cudaGetLastError();
}
