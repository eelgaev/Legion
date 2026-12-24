// A MoE layer's F32 router logits `w @ x` with the bits of ggml-cuda's cuBLAS TF32 GEMM (#1402;
// semantics, the switch and the shapes it is taken for in src/model/core/router_tf32.rs).
//
// ggml-cuda runs an F32 router of more than 16 tokens as cublasSgemm with TF32 tensor-op math.
// On a GB10 at 4,096 tokens (Qwen4-35B-A3B's 256 x 2,048 router, one `--prompt-step-grid` cell)
// cuBLAS runs a CUTLASS kernel of 256 x 128 tiles (cutlass_80_tensorop_s1688gemm_256x128_16x3)
// with a serial split-K: ~0.22-0.27 ms a cell, and a 16K-token step runs one such call per cell
// plus concats of their logits. Measured against it (`legion router-tf32-bench --check`, every
// logit's bits): each output is the sum, in k order, of 6 chains over k slices of 352 values (the
// last 288), each slice one chain of mma.sync.m16n8k8 TF32 products from 0, the activations rounded
// to TF32 to nearest even; at 12,288 tokens one chain over all of k. Here the same arithmetic: the
// same instruction on the same operands in the same order gives the same bits, whatever the tile
// shape, the output's place in its tile or the number of tokens in the launch. So one launch covers
// all of a step's cells in tiles that fill the GPU.
//
// The weights are the router's BF16 copy (every value of the F32 router exact in BF16,
// src/model/core/router_bf16.rs): widened back to its F32 bits, a value exact in TF32 too, so the
// rounding does not touch it. The activations are rounded to TF32 by `round`: 2 to nearest even
// (cuBLAS's, the launches of the model), 0 the raw F32 bits (the tensor core ignores the low 13)
// and 1 CUTLASS's round_half_ulp_truncate (+0x1000) for the tools that find the order.
//
// A tail: the logits of a step's last tokens that cuBLAS computes in a call of another size (whose
// order may differ) are copied in after the chain's tokens.

#include "device_cache.cuh"

#include <atomic>
#include <cstdint>

extern "C" {

struct legion_router_tf32 {
    const uint16_t * w;  // BF16 [n_expert][k_embd]: row e at w + e * w_ld
    int64_t w_ld;
    const float * x;  // F32 [n_tok][k_embd]: token t at x + t * x_ld
    int64_t x_ld;
    float * out;         // F32 [n_tok + n_tail][n_expert], contiguous
    const float * tail;  // F32 [n_tail][n_expert], contiguous: copied after the chain's tokens
    int32_t k_embd, n_expert, n_tok, n_tail;
    int32_t round;   // the activations' TF32 rounding (see the top)
    int32_t kslice;  // k slices of this many values (a multiple of 8) each their own chain, added in order; 0: one
};

int legion_router_tf32_launch(const legion_router_tf32 * p, void * stream);

// Whether the current device runs the kernel (compute capability 8.0+ and this binary's sm_80+
// code for it).
int legion_router_tf32_supported(void);

// Tools and tests: the tile shape launches take from now on (0: chosen by the step, 1: 128 x 128
// of 8 warps, 2: 64 x 64 of 4 warps, 3: 128 x 128 of 4 warps, 4: 256 x 64 of 8 warps); the
// shape changes the speed only.
void legion_router_tf32_force_shape(int shape);

}  // extern "C"

namespace {

// BM expert rows x BN tokens a block, warps of WM x WN, K steps of BK through an S-stage
// cp.async ring.
template <int BM, int BN, int BK, int S, int WM, int WN> struct Shape {
    static constexpr int NWM = BM / WM, NWN = BN / WN, NT = 32 * NWM * NWN;
    static constexpr int MI = WM / 16, NI = WN / 8;
    static constexpr int LW = BK + 8;  // BF16 values per weight row in shared memory
    static constexpr int LX = BK + 4;  // floats per token row in shared memory
    static constexpr int WST = BM * LW * 2, XST = BN * LX * 4;
    static constexpr int SMEM = S * (WST + XST);
    static constexpr int WP = BM * BK / 8;  // 16-byte pieces of a weight stage
    static constexpr int XP = BN * BK / 4;  // 16-byte pieces of a token stage
    static_assert(WM % 16 == 0 && WN % 8 == 0 && BK % 8 == 0, "whole fragments");
    static_assert(WP % NT == 0 && XP % NT == 0, "whole copies per thread");
    static_assert(S >= 2, "a stage in flight while one is read");
};

__device__ __forceinline__ void cp16(void * s, const void * g, bool ok) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(s);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(a), "l"(g), "r"(ok ? 16 : 0));
}

// An activation's TF32 operand (see the top for `R`).
template <int R> __device__ __forceinline__ uint32_t tf32(float v) {
    const uint32_t b = __float_as_uint(v);
    if constexpr (R == 0) {
        return b;
    } else if constexpr (R == 1) {
        return isfinite(v) ? b + 0x1000u : b;
    } else {
        return isfinite(v) ? b + 0x0fffu + ((b >> 13) & 1u) : b;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_tf32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// SL: k slices (p.kslice) whose chains are added in order.
template <int BM, int BN, int BK, int S, int WM, int WN, int R, bool SL>
__global__ void __launch_bounds__(Shape<BM, BN, BK, S, WM, WN>::NT, 1) router_tf32(const legion_router_tf32 p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using G = Shape<BM, BN, BK, S, WM, WN>;
    constexpr int MI = G::MI, NI = G::NI, LW = G::LW, LX = G::LX, NT = G::NT;
    extern __shared__ __align__(16) char rt_sm[];
    uint16_t * wsm = (uint16_t *) rt_sm;              // [S][BM][LW]
    float *    xsm = (float *) (rt_sm + S * G::WST);  // [S][BN][LX]
    const int  tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int  g = lane / 4, t = lane % 4;
    // Row tiles fastest: the blocks that run together read the same tokens.
    const int     tm = (p.n_expert + BM - 1) / BM;
    const int64_t m0 = (int64_t) (blockIdx.x % tm) * BM, n0 = (int64_t) (blockIdx.x / tm) * BN;
    const int     wm = warp / G::NWN, wn = warp % G::NWN;
    auto          load = [&](int64_t k0, int s) {
#pragma unroll
        for (int j = 0; j < G::WP / NT; j++) {
            const int  c = tid + NT * j, row = c / (BK / 8), q = c % (BK / 8);
            const bool ok = m0 + row < p.n_expert;
            cp16(wsm + (s * BM + row) * LW + 8 * q, p.w + (ok ? m0 + row : 0) * p.w_ld + k0 + 8 * q, ok);
        }
#pragma unroll
        for (int j = 0; j < G::XP / NT; j++) {
            const int  c = tid + NT * j, tok = c / (BK / 4), q = c % (BK / 4);
            const bool ok = n0 + tok < p.n_tok;
            cp16(xsm + (s * BN + tok) * LX + 4 * q, p.x + (ok ? n0 + tok : 0) * p.x_ld + k0 + 4 * q, ok);
        }
    };
    // acc: the current slice's chain; tot: the finished slices' sum (SL).
    float acc[MI][NI][4], tot[SL ? MI : 1][SL ? NI : 1][4];
#pragma unroll
    for (int a = 0; a < MI; a++) {
#pragma unroll
        for (int b = 0; b < NI; b++) {
#pragma unroll
            for (int e = 0; e < 4; e++) {
                acc[a][b][e] = 0.0f;
            }
        }
    }
    bool first = true;
    // A slice done: its chain into tot (the first one as it is), the next chain from 0.
    auto flush = [&]() {
        if constexpr (SL) {
#pragma unroll
            for (int a = 0; a < MI; a++) {
#pragma unroll
                for (int b = 0; b < NI; b++) {
#pragma unroll
                    for (int e = 0; e < 4; e++) {
                        tot[a][b][e] = first ? acc[a][b][e] : tot[a][b][e] + acc[a][b][e];
                        acc[a][b][e] = 0.0f;
                    }
                }
            }
            first = false;
        }
    };
    const int nk = p.k_embd / BK;
#pragma unroll
    for (int s = 0; s < S - 1; s++) {
        if (s < nk) {
            load((int64_t) s * BK, s);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }
    for (int kt = 0; kt < nk; kt++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(S - 2));
        __syncthreads();
        if (kt + S - 1 < nk) {
            load((int64_t) (kt + S - 1) * BK, (kt + S - 1) % S);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        const int        s  = kt % S;
        const uint16_t * ws = wsm + s * BM * LW;
        const float *    xs = xsm + s * BN * LX;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 8) {
            if (SL && kt * BK + kk > 0 && (kt * BK + kk) % p.kslice == 0) {
                flush();
            }
            // m16n8k8 TF32 fragments: A (row g / g + 8, k t / t + 4), B (k t / t + 4, token g).
            uint32_t fa[MI][4], fb[NI][2];
#pragma unroll
            for (int a = 0; a < MI; a++) {
                const uint16_t * pa = ws + (WM * wm + 16 * a + g) * LW + kk + t;
                fa[a][0]            = (uint32_t) pa[0] << 16;
                fa[a][1]            = (uint32_t) pa[8 * LW] << 16;
                fa[a][2]            = (uint32_t) pa[4] << 16;
                fa[a][3]            = (uint32_t) pa[8 * LW + 4] << 16;
            }
#pragma unroll
            for (int b = 0; b < NI; b++) {
                const float * px = xs + (WN * wn + 8 * b + g) * LX + kk + t;
                fb[b][0]         = tf32<R>(px[0]);
                fb[b][1]         = tf32<R>(px[4]);
            }
#pragma unroll
            for (int a = 0; a < MI; a++) {
#pragma unroll
                for (int b = 0; b < NI; b++) {
                    mma_tf32(acc[a][b], fa[a], fb[b][0], fb[b][1]);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    if constexpr (SL) {
        flush();
    }
#pragma unroll
    for (int a = 0; a < MI; a++) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int64_t row = m0 + WM * wm + 16 * a + g + 8 * h;
            if (row >= p.n_expert) {
                continue;
            }
#pragma unroll
            for (int b = 0; b < NI; b++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int64_t tok = n0 + WN * wn + 8 * b + 2 * t + e;
                    if (tok < p.n_tok) {
                        float v;
                        if constexpr (SL) {
                            v = tot[a][b][2 * h + e];
                        } else {
                            v = acc[a][b][2 * h + e];
                        }
                        p.out[tok * p.n_expert + row] = v;
                    }
                }
            }
        }
    }
#else
    __trap();
#endif
}

// Launches router_tf32<...> for `p`; false when the device refuses the shared memory or the
// grid does not fit.
template <int BM, int BN, int BK, int S, int WM, int WN, int R, bool SL>
bool launch_r(const legion_router_tf32 & p, cudaStream_t st) {
    using G = Shape<BM, BN, BK, S, WM, WN>;
    static std::atomic<int8_t> smem[GGML_CUDA_MAX_DEVICES];
    if (p.k_embd % BK != 0 ||
        !legion_device::smem_opt_in(smem, router_tf32<BM, BN, BK, S, WM, WN, R, SL>, G::SMEM)) {
        return false;
    }
    const int64_t tiles = ((p.n_expert + BM - 1) / BM) * (((int64_t) p.n_tok + BN - 1) / BN);
    if (tiles > INT32_MAX) {
        return false;
    }
    router_tf32<BM, BN, BK, S, WM, WN, R, SL><<<(unsigned) tiles, G::NT, G::SMEM, st>>>(p);
    return true;
}

// The model's rounding (2) in every shape, sliced or not.
template <int BM, int BN, int BK, int S, int WM, int WN> bool launch(const legion_router_tf32 & p, cudaStream_t st) {
    return p.kslice > 0 ? launch_r<BM, BN, BK, S, WM, WN, 2, true>(p, st) :
                          launch_r<BM, BN, BK, S, WM, WN, 2, false>(p, st);
}

std::atomic<int> g_force_shape{ 0 };

}  // namespace

int legion_router_tf32_supported(void) {
    static std::atomic<int> state[GGML_CUDA_MAX_DEVICES];  // 0 unknown, 1 yes, 2 no
    const int               dev = legion_device::current();
    if (dev < 0) {
        return 0;
    }
    int st = state[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        st = legion_device::compute_capability() >= 80 &&
                     legion_device::sm80_code(router_tf32<128, 128, 32, 3, 64, 32, 2, false>) ?
                 1 :
                 2;
        state[dev].store(st, std::memory_order_relaxed);
    }
    return st == 1 ? 1 : 0;
}

int legion_router_tf32_launch(const legion_router_tf32 * p, void * stream) {
    // 16-byte rows: whole cp.async pieces from aligned starts.
    if (p->n_tok < 1 || p->n_tail < 0 || p->n_expert < 1 || p->k_embd < 32 || p->k_embd % 32 != 0 ||
        p->w_ld % 8 != 0 || p->x_ld % 4 != 0 || (uintptr_t) p->w % 16 != 0 || (uintptr_t) p->x % 16 != 0 ||
        (p->n_tail > 0 && p->tail == nullptr) || p->kslice < 0 || p->kslice % 8 != 0 || p->round < 0 ||
        p->round > 2) {
        return -1;
    }
    const cudaStream_t s = (cudaStream_t) stream;
    bool               ok;
    if (p->round != 2) {
        // Tools (the other roundings, to find cuBLAS's): 64 x 64 tiles.
        const bool sl = p->kslice > 0;
        ok            = p->round == 0 ? (sl ? launch_r<64, 64, 32, 3, 32, 32, 0, true>(*p, s) :
                                              launch_r<64, 64, 32, 3, 32, 32, 0, false>(*p, s)) :
                                        (sl ? launch_r<64, 64, 32, 3, 32, 32, 1, true>(*p, s) :
                                              launch_r<64, 64, 32, 3, 32, 32, 1, false>(*p, s));
    } else {
        // The shape changes the speed only (see the top). 64 x 64 tiles by default: on a GB10 with
        // 256 experts the fastest of the four at 4,096, 12,288 and 16,384 tokens (the TF32 mma rate
        // bounds them all, ~19-21 TFLOPS).
        int shape = g_force_shape.load(std::memory_order_relaxed);
        if (shape == 0) {
            shape = 2;
        }
        if (shape == 2) {
            ok = launch<64, 64, 32, 3, 32, 32>(*p, s);
        } else if (shape == 3) {
            ok = launch<128, 128, 32, 3, 64, 64>(*p, s);
        } else if (shape == 4) {
            ok = launch<256, 64, 32, 3, 64, 32>(*p, s);
        } else {
            ok = launch<128, 128, 32, 3, 64, 32>(*p, s);
        }
    }
    if (!ok) {
        return -2;
    }
    if (p->n_tail > 0) {
        const size_t      bytes = (size_t) p->n_tail * (size_t) p->n_expert * sizeof(float);
        const cudaError_t e =
            cudaMemcpyAsync(p->out + (int64_t) p->n_tok * p->n_expert, p->tail, bytes, cudaMemcpyDeviceToDevice, s);
        if (e != cudaSuccess) {
            return (int) e;
        }
    }
    return (int) cudaGetLastError();
}

void legion_router_tf32_force_shape(int shape) {
    g_force_shape.store(shape, std::memory_order_relaxed);
}
