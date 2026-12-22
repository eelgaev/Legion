// NemoChonk's hyper-connection stream update and the reads after it, small steps (decode, MTP
// verify): one launch per sub-layer instead of ggml's mix matmul, write matmul, add, and per
// read a matmul and an RMS norm (with its weight). The Rust side (src/model/nemochonk/hc.rs)
// launches the kernel itself; the graph it replaces is `write` / `read` / `normed` in
// src/model/nemochonk.rs:
//
//   streams'[c][i] = sum_j mix[c][j] * streams[j][i] + w[c] * out[i]     (c, j < 3)
//   read_r[i]      = sum_c rw_r[c] * streams'[c][i]
//   normed_r[i]    = rsqrt(mean(read_r²) + eps) * read_r[i] * norm_r[i]  (or read_r alone)
//
// Meant as ggml-cuda's bits (both built with --use_fast_math; greedy text still leaves ggml's
// after a few hundred tokens in some chats, so the op is opt-in): the matmuls are cuBLAS
// Sgemm calls of K = 3 (ggml's op_mul_mat_cublas) whose sums a V100 with CUDA 12.4's cuBLAS was
// measured to form as an FMA chain from 0 (the 3 x 3 mix; a read of more than 8192 values) or
// as two products added unfused, then the third (a read of up to 8192 values, e * n: the GEMV
// kernel); a
// write is one product. The norm is ggml's rms_norm_f32 at 1024 threads (norm.cu, MIT): each
// thread's squares over columns tid, tid + 1024, ..., ggml's block_reduce, then
// `scale * x * w`.
//
// One CTA of 1024 threads per token. Output, all contiguous: streams' [3, e, n], then each read
// [e, n].

#include "ggml-cuda/common.cuh"

#include <cstdint>

extern "C" {

// Must match src/model/nemochonk/hc.rs (`Hc`).
struct legion_nc_hc {
    const float * streams;  // [3, e, n] (the 3 streams of a value side by side)
    const float * mix;      // [3, 3]: row c (streams' c) at mix + 3 c
    const float * w;        // [3]
    const float * out;      // the sub-layer's output, token t at out + t * out_ld
    const float * rw[2];    // the reads' weights [3]
    const float * norm[2];  // their norm weights [e] (null: no norm)
    void *        q8[2];    // null, or the read's Q8_1 blocks as ggml's quantize_q8_1 writes them
    float *       dst;
    long long     out_ld;
    int           e, n, reads, fused_read;  // fused_read: the read's FMA chain (e * n > 8192)
    float         eps;
};
}

namespace {

constexpr int NC_HC_THREADS = 1024;
constexpr int NC_HC_MAX_COLS = 4;  // e up to 4096

__global__ void __launch_bounds__(NC_HC_THREADS) nc_hc_kernel(const legion_nc_hc p) {
    __shared__ float s_sum[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    const long long e = p.e, n = p.n;
    const float * s = p.streams + 3 * e * t;
    const float * o = p.out + p.out_ld * t;
    float * ds = p.dst + 3 * e * t;
    float m[9], wv[3];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        m[i] = p.mix[i];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        wv[i] = p.w[i];
    }
    float ns[NC_HC_MAX_COLS][3];
#pragma unroll
    for (int j = 0; j < NC_HC_MAX_COLS; ++j) {
        const int col = tid + j * NC_HC_THREADS;
        if (col < p.e) {
            const float s0 = s[3 * col], s1 = s[3 * col + 1], s2 = s[3 * col + 2];
            const float oc = o[col];
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                float acc = fmaf(m[3 * c], s0, 0.0f);
                acc = fmaf(m[3 * c + 1], s1, acc);
                acc = fmaf(m[3 * c + 2], s2, acc);
                const float wr = fmaf(wv[c], oc, 0.0f);
                ns[j][c] = __fadd_rn(acc, wr);
                ds[3 * col + c] = ns[j][c];
            }
        }
    }
    for (int r = 0; r < p.reads; ++r) {
        const float rw0 = p.rw[r][0], rw1 = p.rw[r][1], rw2 = p.rw[r][2];
        float v[NC_HC_MAX_COLS];
        float tmp = 0.0f;
#pragma unroll
        for (int j = 0; j < NC_HC_MAX_COLS; ++j) {
            const int col = tid + j * NC_HC_THREADS;
            if (col < p.e) {
                if (p.fused_read) {
                    float acc = fmaf(rw0, ns[j][0], 0.0f);
                    acc = fmaf(rw1, ns[j][1], acc);
                    v[j] = fmaf(rw2, ns[j][2], acc);
                } else {
                    v[j] = __fadd_rn(__fadd_rn(__fmul_rn(rw0, ns[j][0]), __fmul_rn(rw1, ns[j][1])),
                                     __fmul_rn(rw2, ns[j][2]));
                }
                const float xi = v[j];
                tmp += xi * xi;
            }
        }
        float * dr = p.dst + 3 * e * n + r * e * n + e * t;
        if (p.norm[r] == nullptr) {
#pragma unroll
            for (int j = 0; j < NC_HC_MAX_COLS; ++j) {
                const int col = tid + j * NC_HC_THREADS;
                if (col < p.e) {
                    dr[col] = v[j];
                }
            }
            continue;
        }
        tmp = block_reduce<block_reduce_method::SUM, NC_HC_THREADS>(tmp, s_sum);
        const int ncols = p.e;
        const float mean = tmp / ncols;
        const float scale = rsqrtf(mean + p.eps);
#pragma unroll
        for (int j = 0; j < NC_HC_MAX_COLS; ++j) {
            const int col = tid + j * NC_HC_THREADS;
            if (col < p.e) {
                const float y = scale * v[j] * p.norm[r][col];
                dr[col] = y;
                if (p.q8[r] != nullptr) {
                    // quantize_q8_1 (quantize.cu): a warp is one block of 32 values (e % 32 == 0).
                    float amax = warp_reduce_max<QK8_1>(fabsf(y));
                    const float sum = warp_reduce_sum<QK8_1>(y);
                    const float d = amax / 127.0f;
                    const int8_t q = amax == 0.0f ? 0 : roundf(y / d);
                    block_q8_1 * b = (block_q8_1 *) p.q8[r] + (long long) t * (e / QK8_1) + col / QK8_1;
                    b->qs[col % QK8_1] = q;
                    if (col % QK8_1 == 0) {
                        b->ds = make_half2(d, sum);
                    }
                }
            }
        }
        __syncthreads();
    }
}

}  // namespace

// The kernel as the CUDA runtime knows it, for Rust's launch (see gate_q8.cu).
extern "C" const void * const legion_nc_hc_kernel = reinterpret_cast<const void *>(&nc_hc_kernel);
