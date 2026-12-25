// norm_add (#1131): add(mul(rms_norm(x, eps), w), a) for a few rows, with the bits of ggml-cuda's
// fused rms_norm + mul + add (norm.cu's rms_norm_f32<1024, true, true> for rows of 1024 columns
// or more, <256, ...> below), but each row spread over several blocks.
//
// ggml-cuda runs one block a row, so a decode step's norm of 1-4 rows of 5,376 columns runs on
// 1-4 of the GPU's SMs. Here every block of a row computes the row's sum of squares exactly as
// ggml's one block does (the same threads over the same columns, warp_reduce_sum, the warp sums
// reduced by warp 0), so all of them get the same scale, and each writes only its own slice of
// the columns, every element by ggml's expression `scale * x * w + a`.

#include <cuda_bf16.h>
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

// norm_add_norm: norm_add, optionally times a scalar, then the next norm of the result:
// r = add(mul(rms_norm(x, eps), w), a) [* s], h = mul(rms_norm(r, eps2), w2). Each element of r
// and h has the bits ggml-cuda gives the same nodes (the fused rms_norm + mul + add, the
// broadcast mul by s, the fused rms_norm + mul): r's sum of squares runs over the same
// threads and columns as ggml's norm of r would, from the same values.
struct legion_norm_add_norm {
    const float * x;  // [ncols, n_rows]: row r at x + r * x_ld
    int64_t x_ld;
    const float * w;  // [ncols]
    const float * a;  // [ncols, n_rows]: row r at a + r * a_ld
    int64_t a_ld;
    const float * s;  // [1] or null (no scale)
    const float * w2; // [ncols]
    float * out;      // r [ncols, n_rows] contiguous, then h [ncols, n_rows] contiguous
    void * out_bf16;  // h as BF16 [ncols, n_rows] contiguous (ggml-cuda's cast of it), or null
    int32_t ncols, n_rows, parts;
    float eps, eps2;  // of x's norm and of r's
};

int legion_norm_add_norm_launch(const legion_norm_add_norm * p, void * stream);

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

// ggml-cuda's block_reduce<SUM, BLOCK> (common.cuh) into `s_sum`, every thread getting the sum.
template <int BLOCK>
__device__ __forceinline__ float block_sum(float tmp, float * s_sum) {
    tmp = warp_sum(tmp);
    if (BLOCK > 32) {
        const int tid = threadIdx.x;
        if (tid % 32 == 0) {
            s_sum[tid / 32] = tmp;
        }
        __syncthreads();
        tmp = tid % 32 < BLOCK / 32 ? s_sum[tid % 32] : 0.0f;
        tmp = warp_sum(tmp);
    }
    return tmp;
}

// Block (part, row) of norm_add_norm, ncols <= BLOCK * ITEMS: both sums of squares in ggml's
// order (r kept in registers, thread t holding columns t, t + BLOCK, ...), then the part's
// slice of r and h. BF16: h's cast too (a kernel of its own, so a V100's keeps its registers).
template <int BLOCK, int ITEMS, bool BF16>
__global__ void __launch_bounds__(BLOCK) norm_add_norm_kernel(legion_norm_add_norm p) {
    __shared__ float s_sum[32];
    __shared__ float s_sum2[32];
    const int64_t row = blockIdx.y;
    const int tid = threadIdx.x;
    const int ncols = p.ncols;
    const float * x = p.x + row * p.x_ld;
    const float * a = p.a + row * p.a_ld;
    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += BLOCK) {
        const float xi = x[col];
        tmp += xi * xi;
    }
    tmp = block_sum<BLOCK>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + p.eps);
    const bool has_s = p.s != nullptr;
    const float s = has_s ? *p.s : 0.0f;
    float r[ITEMS];
    float tmp2 = 0.0f;
#pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        const int col = tid + k * BLOCK;
        if (col < ncols) {
            float v = scale * x[col] * p.w[col] + a[col];
            if (has_s) {
                v = v * s;
            }
            r[k] = v;
            tmp2 += v * v;
        }
    }
    tmp2 = block_sum<BLOCK>(tmp2, s_sum2);
    const float scale2 = rsqrtf(tmp2 / ncols + p.eps2);
    const int slice = (ncols + p.parts - 1) / p.parts;
    const int lo = blockIdx.x * slice;
    const int hi = min(ncols, lo + slice);
    float * out = p.out + row * (int64_t) ncols;
    float * out2 = p.out + ((int64_t) p.n_rows + row) * ncols;
#pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        const int col = tid + k * BLOCK;
        if (col >= lo && col < hi) {
            out[col] = r[k];
            const float h = scale2 * r[k] * p.w2[col];
            out2[col] = h;
            if constexpr (BF16) {
                ((__nv_bfloat16 *) p.out_bf16)[row * (int64_t) ncols + col] = __float2bfloat16(h);
            }
        }
    }
}

}  // namespace

template <bool BF16>
static void norm_add_norm_start(const legion_norm_add_norm & p, dim3 grid, cudaStream_t st) {
    if (p.ncols < 1024) {
        norm_add_norm_kernel<256, 4, BF16><<<grid, 256, 0, st>>>(p);
    } else {
        norm_add_norm_kernel<1024, 8, BF16><<<grid, 1024, 0, st>>>(p);
    }
}

int legion_norm_add_norm_launch(const legion_norm_add_norm * p, void * stream) {
    if (p->ncols < 1 || p->n_rows < 1 || p->n_rows > 65535 || p->parts < 1 || p->ncols > 8192) {
        return -1;
    }
    const dim3 grid((unsigned) p->parts, (unsigned) p->n_rows, 1);
    if (p->out_bf16) {
        norm_add_norm_start<true>(*p, grid, (cudaStream_t) stream);
    } else {
        norm_add_norm_start<false>(*p, grid, (cudaStream_t) stream);
    }
    return (int) cudaGetLastError();
}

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
