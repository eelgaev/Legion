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
// On compute capability 8.9 (measured on an L40S with CUDA 13.5's cuBLAS, 1 to 64 tokens of 1024 to
// 4096 values) the mix is a TF32 GEMM: one mma.sync.m16n8k8 of operands rounded as CUTLASS's
// round_half_ulp_truncate, here with the same instruction on the same operands (`mix_tf32`; an FMA
// chain below about 3000 values), and a read is (0 and 2 unfused) + 1, or from about 3760 values
// fma(1, 0) + 2 (`read`). The Rust side checks the linked cuBLAS once at load.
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
    int           e, n, reads;
    int           read;      // how a read adds its three products (READ_*)
    int           mix_tf32;  // nonzero: the mix as cuBLAS's TF32 GEMM (sm_80+), else an FMA chain
    float         eps;
};
}

namespace {

constexpr int NC_HC_THREADS = 1024;
constexpr int NC_HC_MAX_COLS = 4;  // e up to 4096

// The orders cuBLAS adds a read's products p0, p1, p2 in (`Hc::read` in hc.rs).
constexpr int READ_ADD_012 = 0;  // (p0 + p1) + p2, each product rounded
constexpr int READ_CHAIN   = 1;  // fma(2, fma(1, p0))
constexpr int READ_ADD_021 = 2;  // (p0 + p2) + p1, each product rounded
constexpr int READ_FMA_ADD = 3;  // fma(1, p0) + p2, p2 rounded

__device__ __forceinline__ float nc_read(int how, const float (&w)[3], const float (&s)[3]) {
    switch (how) {
        case READ_CHAIN:
            return fmaf(w[2], s[2], fmaf(w[1], s[1], fmaf(w[0], s[0], 0.0f)));
        case READ_ADD_021:
            return __fadd_rn(__fadd_rn(__fmul_rn(w[0], s[0]), __fmul_rn(w[2], s[2])), __fmul_rn(w[1], s[1]));
        case READ_FMA_ADD:
            return __fadd_rn(fmaf(w[1], s[1], __fmul_rn(w[0], s[0])), __fmul_rn(w[2], s[2]));
        default:
            return __fadd_rn(__fadd_rn(__fmul_rn(w[0], s[0]), __fmul_rn(w[1], s[1])), __fmul_rn(w[2], s[2]));
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// A TF32 operand as CUTLASS rounds it (round_half_ulp_truncate; the tensor core ignores the low 13
// bits).
__device__ __forceinline__ uint32_t nc_tf32(float v) {
    return isfinite(v) ? __float_as_uint(v) + 0x1000u : __float_as_uint(v);
}

// mix * streams of a warp's 32 columns, thread `lane` holding column `lane`'s streams `s` and
// getting its three sums in `out`: two m16n8k8 TF32 products (16 columns each) from 0.
__device__ __forceinline__ void nc_mix_tf32(const float (&m)[9], const float * s, int cols, int lane,
                                            float (&out)[3]) {
    const int g = lane / 4, t = lane % 4;
    float d[2][4];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int c0 = 16 * half + g, c1 = c0 + 8;
        const uint32_t a0 = t < 3 && c0 < cols ? nc_tf32(s[3 * c0 + t]) : 0u;
        const uint32_t a1 = t < 3 && c1 < cols ? nc_tf32(s[3 * c1 + t]) : 0u;
        const uint32_t b0 = t < 3 && g < 3 ? nc_tf32(m[3 * g + t]) : 0u;
        const uint32_t z  = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            d[half][i] = 0.0f;
        }
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
            "{%0, %1, %2, %3};\n"
            : "+f"(d[half][0]), "+f"(d[half][1]), "+f"(d[half][2]), "+f"(d[half][3])
            : "r"(a0), "r"(a1), "r"(z), "r"(z), "r"(b0), "r"(z));
    }
    // Column r of a product: sums 0 and 1 in lane 4 (r % 8), sum 2 in the lane after it, the lower
    // or upper pair of registers by r / 8.
    const int r = lane % 16, from = 4 * (r % 8);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float x0 = __shfl_sync(0xffffffffu, d[half][2 * h], from);
            const float x1 = __shfl_sync(0xffffffffu, d[half][2 * h + 1], from);
            const float x2 = __shfl_sync(0xffffffffu, d[half][2 * h], from + 1);
            if (lane / 16 == half && r / 8 == h) {
                out[0] = x0;
                out[1] = x1;
                out[2] = x2;
            }
        }
    }
}
#endif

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
        float mx[3] = { 0.0f, 0.0f, 0.0f };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const int first = col & ~31;  // the warp's first column
        if (p.mix_tf32 && first < p.e) {
            nc_mix_tf32(m, s + 3 * first, p.e - first, tid % 32, mx);
        }
#endif
        if (col < p.e) {
            const float oc = o[col];
            if (!p.mix_tf32) {
                const float s0 = s[3 * col], s1 = s[3 * col + 1], s2 = s[3 * col + 2];
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    float acc = fmaf(m[3 * c], s0, 0.0f);
                    acc = fmaf(m[3 * c + 1], s1, acc);
                    mx[c] = fmaf(m[3 * c + 2], s2, acc);
                }
            }
#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const float wr = fmaf(wv[c], oc, 0.0f);
                ns[j][c] = __fadd_rn(mx[c], wr);
                ds[3 * col + c] = ns[j][c];
            }
        }
    }
    for (int r = 0; r < p.reads; ++r) {
        const float rw[3] = { p.rw[r][0], p.rw[r][1], p.rw[r][2] };
        float v[NC_HC_MAX_COLS];
        float tmp = 0.0f;
#pragma unroll
        for (int j = 0; j < NC_HC_MAX_COLS; ++j) {
            const int col = tid + j * NC_HC_THREADS;
            if (col < p.e) {
                v[j] = nc_read(p.read, rw, ns[j]);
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
