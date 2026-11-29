// The stream-k pieces of ggml-cuda's MMQ (third_party/ggml/src/ggml-cuda/mmq.cuh, MIT) for a dense
// matmul, shared by Legion's MMQ ops on ggml's grid (src/cuda/q8_mmq.cu, src/cuda/q40_mmq.cu):
// where a CTA's K range starts, and the fixup of split tiles as a launch of its own. Included
// inside each file's anonymous namespace, after its includes of ggml-cuda/common.cuh. `P` is the
// op's launch struct: its fields `part`, `dst`, `k`, `n`, `rows`, `ntiles`.

#pragma once

// mul_mat_q's first K block of CTA `b` of `grid` (kbc, moved back to its K iteration).
__device__ __forceinline__ int kstart(const int b, const int grid, const int64_t total, const int bpt, const int bpi) {
    int kbc = int64_t(b) * total / grid;
    kbc -= (kbc % bpt) % bpi;
    return kbc;
}

// The fixup of split tiles as a launch of its own after a matmul that leaves the pieces (q8_mmq:
// `mm<J, fallback, true, false>`, `fast` without the count, #858; q40_mmq: `mm`): ggml's
// mul_mat_q_stream_k_fixup (mmq.cuh, MIT) for a dense matmul. Grid (CTAs of the matmul,
// 128 / 32), 32 x 4 threads: the CTA b holding a tile's end
// (its K range starts inside the tile and reaches the tile's end) adds the partial sums of the
// CTAs before it, nearest first, for 32 rows of the tile and its J columns:
// dst = last + (((0 + P[b - 1]) + P[b - 2]) + ...), ggml's order, so ggml's bits. Where a tile
// is split over many CTAs the add-up runs on 4 CTAs per tile at once instead of on the one
// that counts last.
template <int J, typename P>
__global__ void __launch_bounds__(128) split_fixup(const P p) {
    constexpr int I   = 128;
    constexpr int NW  = 4;
    constexpr int BPI = 8;  // K blocks per iteration (MMQ_ITER_K / 32: Q8_0 and Q4_0)
    float sum[J / NW] = {0.0f};
    const int i = blockIdx.y * 32 + threadIdx.x;
    const int grid = gridDim.x;
    const int bpt = p.k / 32;
    const int64_t total = (int64_t) p.ntiles * bpt;
    const int b0 = blockIdx.x;
    const int kbc0      = kstart(b0,     grid, total, bpt, BPI);
    const int kbc0_stop = kstart(b0 + 1, grid, total, bpt, BPI);
    if (kbc0 == kbc0_stop || kbc0 % bpt == 0 || (kbc0 / bpt == kbc0_stop / bpt && kbc0_stop % bpt != 0)) {
        return;  // no data, the tile's start, or not the tile's end
    }
    // ggml walks back one CTA at a time (CTA bidx: no K blocks, skip it; else add its partial
    // sum; stop after the CTA holding the tile's start), each step a K-range division and an
    // L2 read the next step waits for. Here (#858) the 32 lanes of a warp find the next 32
    // CTAs' ranges at once, a ballot picks the CTAs the walk adds (with data, up to the first
    // that holds the tile's start), and up to FB of their partial sums are read at once before
    // they are added, nearest first: ggml's order, so ggml's sums.
    constexpr int FB = J / NW <= 4 ? 8 : J / NW <= 10 ? 4 : J / NW <= 16 ? 2 : 1;
    const int lane = threadIdx.x;
    const int tile0 = kbc0 / bpt;
    bool any = false;
    for (int base = b0 - 1; base >= 0; base -= 32) {
        const int b = base - lane;
        int kbc = 0, kbc_stop = 0;
        if (b >= 0) {
            kbc      = kstart(b,     grid, total, bpt, BPI);
            kbc_stop = kstart(b + 1, grid, total, bpt, BPI);
        }
        const bool data  = b >= 0 && kbc != kbc_stop;
        const bool start = data && (kbc % bpt == 0 || kbc / bpt < tile0);
        const unsigned int has   = __ballot_sync(0xFFFFFFFF, data);
        const unsigned int stops = __ballot_sync(0xFFFFFFFF, start);
        // The lanes up to the first that holds the tile's start (all 32 if none does).
        const unsigned int upto = stops ? ((stops & (0u - stops)) << 1) - 1u : 0xFFFFFFFFu;
        unsigned int take = has & upto;
        any = any || take != 0;
        while (take) {
            int c[FB];
#pragma unroll
            for (int u = 0; u < FB; u++) {
                c[u] = take ? base - (__ffs(take) - 1) : -1;
                take &= take - 1;
            }
            float val[FB][J / NW];
#pragma unroll
            for (int u = 0; u < FB; u++) {
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += NW) {
                    val[u][j0 / NW] = c[u] >= 0
                        ? __ldcg(p.part + (int64_t) c[u] * (J * I) + (j0 + threadIdx.y) * I + i)
                        : 0.0f;
                }
            }
#pragma unroll
            for (int u = 0; u < FB; u++) {
                if (c[u] < 0) {
                    break;
                }
#pragma unroll
                for (int j0 = 0; j0 < J; j0 += NW) {
                    sum[j0 / NW] += val[u][j0 / NW];
                }
            }
        }
        if (stops) {
            break;
        }
    }
    if (!any) {
        return;
    }
    const int ntx = (p.n + J - 1) / J;
    const int t = kbc0 / bpt, jt = t % ntx, it = t / ntx;
    float * dst = p.dst + (int64_t) jt * J * p.rows + it * I;
    if (i > p.rows - it * I - 1) {
        return;
    }
    const int j_max = p.n - jt * J - 1;
#pragma unroll
    for (int j0 = 0; j0 < J; j0 += NW) {
        const int j = j0 + threadIdx.y;
        if (j > j_max) {
            return;
        }
        dst[(int64_t) j * p.rows + i] += sum[j0 / NW];
    }
}
