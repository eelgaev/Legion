// The routed experts' whole FFN of a step of 2-8 tokens in one launch (#1375): for NVFP4 expert
// stacks with per-expert scales or without, ggml's
//
//   up   = mul_mat_id(w_up,   x, ids) [* s_up[e]]
//   gate = mul_mat_id(w_gate, x, ids) [* s_gate[e]]
//   down = mul_mat_id(w_down, silu(gate) * up, ids) [* s_down[e]]
//
// as ggml-cuda computes it at those sizes (quantize_q8_1 of x, mul_mat_vec_q_moe of gate and up,
// silu and mul, quantize_q8_1 of the product, mul_mat_vec_q_moe of down), bit for bit, without
// the launches in between: the host side is in src/model/core/nvfp4_once.rs (`ffn_id`).
//
// - Every CTA builds the step's routing plan (nvfp4_plan.cuh) in shared memory from the ids and
//   quantizes x into shared memory, ggml's quantize_q8_1 value for value (a warp per 32-value
//   block, ggml's warp reductions, d = amax / 127, q = roundf(x / d)): no quantize launch and
//   no plan from another kernel.
// - Then the warps take work items from one counter: first every (expert, 2 rows) item of the
//   gate and up matmuls, then every (expert, rows) item of down. The gate/up items are
//   nvfp4_once.cu's `warp_item` for the SwiGLU pair (ggml's per-pair sums in ggml's warp
//   layout and order, the expert's rows read once for all its pairs, ggml's scale and SwiGLU
//   epilogue); their outputs go to a device-global F32 buffer. Each 32-row block of an
//   expert's outputs counts its finished items; the warp that finishes a block's last item
//   quantizes that block for every pair of the expert (quantize_q8_1 again, into a global Q8_1
//   buffer) and counts it for the expert.
// - A down item loads its weights first, then waits until every block of its expert is
//   quantized, then adds ggml's per-pair sums (one K step: rows of at most 16 blocks; with
//   HALF, rows of at most 8, each half warp takes rows of its own, as nvfp4_once.cu's `mv1`
//   does: ggml's first reduction step adds the idle lanes' zeros) and the scale.
// - Deadlock-free on any grid: the counter hands out every gate/up item before any down item,
//   and a gate/up item never waits, so every item a down item waits for is held by a running
//   warp. The first item of each warp is its number in the grid (no counter round trip), so
//   the launcher keeps the grid within one wave of resident CTAs.
// - The last warp to leave puts the counters back to 0 for the next launch, which waits for
//   this one (griddepcontrol.wait) before it reads them.

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/vecdotq.cuh"
#include "ggml-cuda/unary.cuh"
#include "nvfp4_plan.cuh"

#include <cstdint>

extern "C" {
struct legion_nvfp4_ffn {
    const float *   x;        // F32 [n_tok][k]
    int64_t         x_nb2;    // floats between x's tokens
    const void *    wu;       // NVFP4 [n_expert][f][k / 64]: up
    const void *    wg;       // NVFP4, wu's shape and strides: gate
    int64_t         wu_nb1;   // blocks between rows
    int64_t         wu_nb2;   // blocks between experts
    const float *   s_u;      // F32 [n_expert] or null
    const float *   s_g;
    const void *    wd;       // NVFP4 [n_expert][rows][f / 64]: down
    int64_t         wd_nb1;
    int64_t         wd_nb2;
    const float *   s_d;
    const int32_t * ids;      // I32 [n_tok][n_used]
    int64_t         ids_nb1;  // ints between tokens
    float *         dst;      // F32 [n_tok][n_used][rows]
    int64_t         dst_nb1;  // floats between slots
    int64_t         dst_nb2;  // floats between tokens
    int32_t         k;        // a multiple of 64
    int32_t         f;        // a multiple of 64, at most FFN_MAX_F
    int32_t         rows;     // a multiple of 16
    int32_t         n_used;
    int32_t         n_tok;
    int32_t         n_expert;
};
}

namespace {

constexpr int MAX_PAIRS = nvfp4_plan::MAX_PAIRS;
// src/model/core/nvfp4_once.rs's FFN_MAX_F: the experts' width.
constexpr int FFN_MAX_F  = 1024;
constexpr int FFN_MAX_FB = FFN_MAX_F / QK8_1;

// The SwiGLU's outputs per pair (F32, ggml's `silu(gate) * up` node) and their Q8_1 blocks.
__device__ float      ffn_h[MAX_PAIRS * FFN_MAX_F];
__device__ block_q8_1 ffn_hq[MAX_PAIRS * FFN_MAX_FB];
// The work counter, the warps that left, the finished gate/up items of each (expert, 32-row
// block) and the quantized blocks of each expert (expert = index d of the plan).
__device__ unsigned int ffn_next;
__device__ unsigned int ffn_exit;
__device__ unsigned int ffn_blk[MAX_PAIRS * FFN_MAX_FB];
__device__ unsigned int ffn_ready[MAX_PAIRS];

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

__device__ __forceinline__ unsigned int ld_acquire(const unsigned int * a) {
    unsigned int v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
    return v;
}

// ggml's quantize_q8_1 of one 32-value block, a value per lane, into `y`.
__device__ __forceinline__ void quantize_block(const float xi, block_q8_1 * y, const int lane) {
    float amax = fabsf(xi);
    float sum  = xi;
    amax = warp_reduce_max<QK8_1>(amax);
    sum  = warp_reduce_sum<QK8_1>(sum);
    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);
    y->qs[lane] = q;
    if (lane == 0) {
        y->ds = make_half2(d, sum);
    }
}

// A Q8_1 block's d and its ints l .. l + 7, from shared memory or (CG) through L2 only.
template <bool CG>
__device__ __forceinline__ float q8_d(const block_q8_1 * b) {
    if constexpr (CG) {
        return __low2float(__ldcg((const half2 *) &b->ds));
    } else {
        return __low2float(b->ds);
    }
}

template <bool CG>
__device__ __forceinline__ int q8_int(const block_q8_1 * b, const int i) {
    if constexpr (CG) {
        return __ldcg((const int *) b->qs + i);
    } else {
        return get_int_b4(b->qs, i);
    }
}

// vec_dot_nvfp4_q8_1 of one row's decoded K step (v, dw: sub-steps s of iqs kqs + 2 s and
// kqs + 2 s + 1, scale kqs / 2 + s) and a pair's Q8_1 block of this lane (ints 4 s .. 4 s + 3).
template <bool CG>
__device__ __forceinline__ float dot(const int2 (&v)[2][2], const float (&dw)[2], const block_q8_1 * bq8) {
    const float yd = q8_d<CG>(bq8);
    float sum = 0.0f;
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int i8 = 4 * s;
        int sumi = ggml_cuda_dp4a(v[s][0].x, q8_int<CG>(bq8, i8 + 0), 0);
        sumi = ggml_cuda_dp4a(v[s][0].y, q8_int<CG>(bq8, i8 + 2), sumi);
        sumi = ggml_cuda_dp4a(v[s][1].x, q8_int<CG>(bq8, i8 + 1), sumi);
        sumi = ggml_cuda_dp4a(v[s][1].y, q8_int<CG>(bq8, i8 + 3), sumi);

        const float dd = dw[s] * yd;
        sum += dd * float(sumi);
    }
    return sum;
}

// One K step's weight words of a block (the qs ints kqs .. kqs + 3, the four UE4M3 scales)
// decoded: E2M1 values and the two scales this lane takes.
__device__ __forceinline__ void decode(const int (&wq)[4], const uint32_t wd, const int kqs, int2 (&v)[2][2], float (&dw)[2]) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        v[s][0] = get_int_from_table_16(wq[2*s + 0], kvalues_mxfp4);
        v[s][1] = get_int_from_table_16(wq[2*s + 1], kvalues_mxfp4);
        const int is = (kqs >> 1) + s;
        dw[s] = ggml_cuda_ue4m3_to_fp32((uint8_t) (wd >> (8 * is)));
    }
}

__device__ __forceinline__ void load(const block_nvfp4 * b, const int kqs, int (&wq)[4], uint32_t & wd) {
    wd = *(const uint32_t *) b->d;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        wq[l] = get_int_b4(b->qs, kqs + l);
    }
}

// A gate/up item: expert e's up and gate rows row0 .. row0 + RPW - 1 for its c pairs (plan q[off ..]),
// USERS pairs per pass, the pairs' x from `xq` (shared memory, xb blocks a token): nvfp4_once.cu's
// warp_item<2, USERS, PRE> with its outputs into ffn_h.
template <int RPW, int USERS, bool PRE>
__device__ __forceinline__ void gu_item(const legion_nvfp4_ffn & p, const nvfp4_plan::plan_t & plan,
        const block_q8_1 * xq, const int e, const int c, const int off, const int row0, const int lane) {
    constexpr int qk  = QK_NVFP4;
    constexpr int qi  = QI_NVFP4;
    constexpr int vdr = VDR_NVFP4_Q8_1_MMVQ;
    constexpr int blocks_per_iter = vdr * WARP_SIZE / qi;
    constexpr int MATS = 2;
    static_assert(vdr == 4 && qi == 8, "the loads below are ggml's NVFP4 MMVQ layout");

    const int blocks_per_row_x = p.k / qk;
    const int xb = p.k / QK8_1;
    const int stride_row_x = (int) p.wu_nb1;
    const int kb_lane = lane / (qi/vdr);
    const int kqs     = vdr * (lane % (qi/vdr));
    const block_nvfp4 * vx[MATS];
    vx[0] = (const block_nvfp4 *) p.wu + (int64_t) e * p.wu_nb2 + (int64_t) row0 * stride_row_x;
    vx[1] = (const block_nvfp4 *) p.wg + (int64_t) e * p.wu_nb2 + (int64_t) row0 * stride_row_x;

    for (int u0 = 0; u0 < c; u0 += USERS) {
        int  qs[USERS];
        bool has[USERS];
        const block_q8_1 * y[USERS];
#pragma unroll
        for (int u = 0; u < USERS; ++u) {
            has[u] = u0 + u < c;
            qs[u]  = has[u] ? plan.q[off + u0 + u] : 0;
            y[u]   = xq + (qs[u] / p.n_used) * xb;
        }

        float tmp[MATS][RPW][USERS];
#pragma unroll
        for (int m = 0; m < MATS; ++m) {
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
#pragma unroll
                for (int u = 0; u < USERS; ++u) {
                    tmp[m][i][u] = 0.0f;
                }
            }
        }

        for (int kbx = kb_lane; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            int      wq[MATS][RPW][4];
            uint32_t wd[MATS][RPW];
#pragma unroll
            for (int m = 0; m < MATS; ++m) {
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    load(vx[m] + i * stride_row_x + kbx, kqs, wq[m][i], wd[m][i]);
                }
            }
            if constexpr (PRE) {
                int2  v[MATS][RPW][2][2];
                float dw[MATS][RPW][2];
#pragma unroll
                for (int m = 0; m < MATS; ++m) {
#pragma unroll
                    for (int i = 0; i < RPW; ++i) {
                        decode(wq[m][i], wd[m][i], kqs, v[m][i], dw[m][i]);
                    }
                }
#pragma unroll
                for (int u = 0; u < USERS; ++u) {
                    if (!has[u]) {
                        continue;
                    }
#pragma unroll
                    for (int m = 0; m < MATS; ++m) {
#pragma unroll
                        for (int i = 0; i < RPW; ++i) {
                            tmp[m][i][u] += dot<false>(v[m][i], dw[m][i], y[u] + kby + (kqs >> 2));
                        }
                    }
                }
            } else {
#pragma unroll
                for (int m = 0; m < MATS; ++m) {
#pragma unroll
                    for (int i = 0; i < RPW; ++i) {
                        int2  v[2][2];
                        float dw[2];
                        decode(wq[m][i], wd[m][i], kqs, v, dw);
#pragma unroll
                        for (int u = 0; u < USERS; ++u) {
                            if (has[u]) {
                                tmp[m][i][u] += dot<false>(v, dw, y[u] + kby + (kqs >> 2));
                            }
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int u = 0; u < USERS; ++u) {
            if (!has[u]) {
                continue;
            }
#pragma unroll
            for (int m = 0; m < MATS; ++m) {
#pragma unroll
                for (int i = 0; i < RPW; ++i) {
                    tmp[m][i][u] = warp_reduce_sum<WARP_SIZE>(tmp[m][i][u]);
                }
            }
            float * h = ffn_h + (int64_t) qs[u] * p.f + row0;
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                if (lane != i) {
                    continue;
                }
                float result = tmp[0][i][u];
                if (p.s_u) {
                    result *= p.s_u[e];
                }
                float gate_value = tmp[1][i][u];
                if (p.s_g) {
                    gate_value *= p.s_g[e];
                }
                h[i] = ggml_cuda_op_silu_single(gate_value) * result;
            }
        }
    }
}

// A down item: expert e's rows row0 .. (G lanes a row group: with G 16 each half warp takes
// DRPW rows of its own at row0 + DRPW * (lane / 16)) for its c pairs, the weights of the one K
// step loaded before the wait for the expert's quantized SwiGLU outputs (expert index d).
template <int G, int DRPW>
__device__ __forceinline__ void dn_item(const legion_nvfp4_ffn & p, const nvfp4_plan::plan_t & plan,
        const int d, const int e, const int c, const int off, const int row0_item, const int lane, int & seen) {
    constexpr int qk  = QK_NVFP4;
    constexpr int qi  = QI_NVFP4;
    constexpr int vdr = VDR_NVFP4_Q8_1_MMVQ;

    const int sub = lane % G;
    const int blocks_per_row_x = p.f / qk;
    const int fb = p.f / QK8_1;
    const int stride_row_x = (int) p.wd_nb1;
    const int kbx = sub / (qi/vdr);
    const int kqs = vdr * (sub % (qi/vdr));
    const int row0 = row0_item + (lane / G) * DRPW;
    const bool busy = kbx < blocks_per_row_x;
    const block_nvfp4 * vx = (const block_nvfp4 *) p.wd + (int64_t) e * p.wd_nb2 + (int64_t) row0 * stride_row_x;

    int      wq[DRPW][4];
    uint32_t wd[DRPW];
#pragma unroll
    for (int i = 0; i < DRPW; ++i) {
        if (busy) {
            load(vx + i * stride_row_x + kbx, kqs, wq[i], wd[i]);
        } else {
            wd[i] = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                wq[i][l] = 0;
            }
        }
    }

    // The expert's SwiGLU outputs, quantized (once seen, the warp's next items of the same
    // expert skip the check; the activations are read through L2).
    if (seen != d) {
        if (lane == 0) {
            while (ld_acquire(&ffn_ready[d]) < (unsigned int) fb) {
                __nanosleep(32);
            }
        }
        __syncwarp();
        seen = d;
    }
    const float s = p.s_d ? p.s_d[e] : 1.0f;

    for (int u = 0; u < c; ++u) {
        const int q = plan.q[off + u];
        float tmp[DRPW];
#pragma unroll
        for (int i = 0; i < DRPW; ++i) {
            tmp[i] = 0.0f;
        }
        if (busy) {
            const block_q8_1 * bq8 = ffn_hq + (int64_t) q * fb + kbx * (qk/QK8_1) + (kqs >> 2);
#pragma unroll
            for (int i = 0; i < DRPW; ++i) {
                int2  v[2][2];
                float dw[2];
                decode(wq[i], wd[i], kqs, v, dw);
                tmp[i] += dot<true>(v, dw, bq8);
            }
        }
#pragma unroll
        for (int i = 0; i < DRPW; ++i) {
            tmp[i] = warp_reduce_sum<G>(tmp[i]);
        }
        float * dst = p.dst + (int64_t) (q / p.n_used) * p.dst_nb2 + (int64_t) (q % p.n_used) * p.dst_nb1 + row0;
#pragma unroll
        for (int i = 0; i < DRPW; ++i) {
            if (sub == i) {
                float result = tmp[i];
                if (p.s_d) {
                    result *= s;
                }
                dst[i] = result;
            }
        }
    }
}

// The fused FFN: NWF warps a CTA (a flat block of NWF * 32 threads, as the plan's builder wants);
// gate/up items of GR rows as nvfp4_once.cu's hybrid kernel picks their pass (one pair on the
// one-pair body, 2 on two a pass, more on UMAX a pass); down items of DRPW rows per half warp
// (HALF: rows of at most 8 blocks) or per warp.
template <int NWF, int UMAX, int GR, bool HALF, int DRPW>
__global__ void __launch_bounds__(NWF * WARP_SIZE, 16 / NWF) ffn(const legion_nvfp4_ffn p) {
    static_assert(NWF * WARP_SIZE >= MAX_PAIRS, "the plan takes a thread per pair");
    static_assert(QK8_1 % GR == 0, "a 32-row block holds whole gate/up items");
    constexpr int TPB = QK8_1 / GR;  // gate/up items per 32-row block
    __shared__ nvfp4_plan::plan_t plan;
    extern __shared__ int4 smem[];  // x's Q8_1 blocks: n_tok * k / 32
    block_q8_1 * xq = reinterpret_cast<block_q8_1 *>(smem);

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;

    pdl_wait();
    nvfp4_plan::build(plan, p.ids, p.ids_nb1, p.n_used, p.n_tok, p.n_expert);

    // x as Q8_1, ggml's quantize_q8_1 (4 blocks in flight a warp).
    const int xb  = p.k / QK8_1;
    const int nxb = p.n_tok * xb;
    for (int b0 = warp; b0 < nxb; b0 += 4 * NWF) {
        float xv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + j * NWF;
            const int t = b / xb;
            xv[j] = b < nxb ? p.x[t * p.x_nb2 + (b - t * xb) * QK8_1 + lane] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = b0 + j * NWF;
            if (b < nxb) {
                quantize_block(xv[j], xq + b, lane);
            }
        }
    }
    __syncthreads();

    constexpr int DG    = HALF ? WARP_SIZE / 2 : WARP_SIZE;
    constexpr int DROWS = DRPW * (WARP_SIZE / DG);
    const int n        = plan.n;
    const int gu_tiles = p.f / GR;
    const int dn_tiles = p.rows / DROWS;
    const int fb       = p.f / QK8_1;
    const int n_gu     = n * gu_tiles;
    const int n_items  = n_gu + n * dn_tiles;
    const int n_warps  = gridDim.x * NWF;

    int seen = -1;  // the expert whose down items this warp knows are ready
    int item = blockIdx.x * NWF + warp;
    while (item < n_items) {
        int next = 0;
        if (lane == 0) {
            next = n_warps + (int) atomicAdd(&ffn_next, 1u);
        }
        if (item < n_gu) {
            const int d    = item / gu_tiles;
            const int row0 = (item - d * gu_tiles) * GR;
            const int e = plan.e[d], c = plan.c[d], off = plan.off[d];
            if (c == 1) {
                gu_item<GR, 1, true>(p, plan, xq, e, c, off, row0, lane);
            } else if (UMAX == 2 || c == 2) {
                gu_item<GR, 2, false>(p, plan, xq, e, c, off, row0, lane);
            } else {
                gu_item<GR, UMAX, false>(p, plan, xq, e, c, off, row0, lane);
            }
            // This item's outputs out, then its block's count; the block's last item quantizes
            // the block for every pair of the expert and counts it for the expert.
            __threadfence();
            __syncwarp();
            const int b = row0 / QK8_1;
            unsigned int done = 0;
            if (lane == 0) {
                done = atomicAdd(&ffn_blk[d * FFN_MAX_FB + b], 1u);
            }
            done = __shfl_sync(0xffffffff, done, 0);
            if (done == TPB - 1) {
                __threadfence();
                for (int u = 0; u < c; ++u) {
                    const int q = plan.q[off + u];
                    const float hv = __ldcg(ffn_h + (int64_t) q * p.f + b * QK8_1 + lane);
                    quantize_block(hv, ffn_hq + (int64_t) q * fb + b, lane);
                }
                __threadfence();
                __syncwarp();
                if (lane == 0) {
                    atomicAdd(&ffn_ready[d], 1u);
                }
            }
        } else {
            const int i    = item - n_gu;
            const int d    = i / dn_tiles;
            const int row0 = (i - d * dn_tiles) * DROWS;
            dn_item<DG, DRPW>(p, plan, d, plan.e[d], plan.c[d], plan.off[d], row0, lane, seen);
        }
        item = __shfl_sync(0xffffffff, next, 0);
    }

    // The last warp out puts the counters back.
    unsigned int out = 0;
    if (lane == 0) {
        __threadfence();
        out = atomicAdd(&ffn_exit, 1u);
    }
    out = __shfl_sync(0xffffffff, out, 0);
    if (out == (unsigned int) n_warps - 1) {
        __threadfence();
        for (int j = lane; j < n * FFN_MAX_FB; j += WARP_SIZE) {
            if (j % FFN_MAX_FB < fb) {
                ffn_blk[j] = 0;
            }
        }
        for (int j = lane; j < n; j += WARP_SIZE) {
            ffn_ready[j] = 0;
        }
        if (lane == 0) {
            ffn_next = 0;
            ffn_exit = 0;
        }
        __threadfence();
    }
    pdl_launch_dependents();
}

}  // namespace

// The kernels as the CUDA runtime knows them, in the order of src/model/core/nvfp4_once.rs's
// `Ffn::kernel`, all of 16 warps a CTA: for gate/up items of 2 and 4 rows, down on half warps
// (rows of up to 8 blocks) of 8 and 16 rows each, then on whole warps (rows of up to 16 blocks)
// of 8 rows.
#define LEGION_NVFP4_FFN_GR(GR)                                        \
    reinterpret_cast<const void *>(&ffn<16, 4, GR, true, 8>),          \
    reinterpret_cast<const void *>(&ffn<16, 4, GR, true, 16>),         \
    reinterpret_cast<const void *>(&ffn<16, 4, GR, false, 8>)

extern "C" const void * const legion_nvfp4_ffn_kernels[2 * 3] = {
    LEGION_NVFP4_FFN_GR(2),
    LEGION_NVFP4_FFN_GR(4),
};
