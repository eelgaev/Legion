// A MoE router's selection from its logits, shared by fused.cu (router_topk, router_weights) and
// router_mv.cu (the router matmul and the selection in one kernel, #836): one body, so both give
// the same bits.

#pragma once

#include <climits>
#include <cmath>
#include <cstdint>

namespace router_select {

constexpr int MAX_PER_LANE = 16;  // n_expert <= 512

// A logit: CG through L2 only (__ldcg), for logits other CTAs of the same grid wrote.
template <bool CG>
__device__ __forceinline__ float logit(const float * l, int e) {
    if constexpr (CG) {
        return __ldcg(l + e);
    } else {
        return l[e];
    }
}

// One warp (all 32 lanes call it): the k largest of the n_expert logits l into ids[0..k), in
// descending order of value (ties: the lower id first). Each lane holds n_expert / 32 logits;
// k rounds of a warp argmax. Lane 0 writes ids. Lane r (r < 32) gets round r's logit in `pick`
// (every lane holds the round's winner after the butterfly), so topk_weights_warp needs no
// second read of the logits.
template <bool CG>
__device__ __forceinline__ void topk_warp_picks(const float * l, int n_expert, int k, int32_t * ids, int lane,
                                                float & pick) {
    const int per = (n_expert + 31) / 32;
    float v[MAX_PER_LANE];
#pragma unroll
    for (int i = 0; i < MAX_PER_LANE; i++) {
        const int e = lane + 32 * i;
        v[i] = i < per && e < n_expert ? logit<CG>(l, e) : -INFINITY;
    }
    for (int r = 0; r < k; r++) {
        // this lane's best (lowest id on ties: ids grow with i)
        float bv = -INFINITY;
        int be = INT_MAX;
#pragma unroll
        for (int i = 0; i < MAX_PER_LANE; i++) {
            const int e = lane + 32 * i;
            if (i < per && e < n_expert && (v[i] > bv || (v[i] == bv && e < be))) {
                bv = v[i];
                be = e;
            }
        }
#pragma unroll
        for (int m = 16; m >= 1; m /= 2) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
            }
        }
        if (lane == 0) {
            ids[r] = be;
        }
        if (lane == r) {
            pick = bv;
        }
        // take it out
        if (be % 32 == lane) {
#pragma unroll
            for (int i = 0; i < MAX_PER_LANE; i++) {
                if (lane + 32 * i == be) {
                    v[i] = -INFINITY;
                }
            }
        }
    }
}

template <bool CG>
__device__ __forceinline__ void topk_warp(const float * l, int n_expert, int k, int32_t * ids, int lane) {
    float pick = 0.0f;
    topk_warp_picks<CG>(l, n_expert, k, ids, lane, pick);
}

// One thread: the softmax probabilities of the k experts ids over the logits l, normalized over
// the k (the softmax denominator cancels: w_j = e^(l_j - l_max) / sum over the k of the same).
template <bool CG>
__device__ __forceinline__ void weights_token(const float * l, const int32_t * ids, int k, float * w) {
    const float m = logit<CG>(l, ids[0]);
    float sum = 0.0f;
    for (int j = 0; j < k; j++) {
        sum += expf(logit<CG>(l, ids[j]) - m);
    }
    for (int j = 0; j < k; j++) {
        w[j] = expf(logit<CG>(l, ids[j]) - m) / sum;
    }
}

// One warp (all 32 lanes call it): topk_warp, then weights_token's weights into w[0..k) from
// the picked logits the lanes hold (k <= 32) instead of 2k dependent reads of ids and logits
// on one thread: the same values, the same expf terms summed in the same order, so the same
// bits (#814: the V100's router_weights spent ~5 us a layer on those reads).
template <bool CG>
__device__ __forceinline__ void topk_weights_warp(const float * l, int n_expert, int k, int32_t * ids, float * w,
                                                  int lane) {
    float pick = -INFINITY;
    topk_warp_picks<CG>(l, n_expert, k, ids, lane, pick);
    if (k > 32) {
        __syncwarp();
        if (lane == 0) {
            weights_token<CG>(l, ids, k, w);
        }
        return;
    }
    const float m = __shfl_sync(0xffffffffu, pick, 0);
    const float e = expf(pick - m);
    float sum = 0.0f;
    for (int j = 0; j < k; j++) {
        sum += __shfl_sync(0xffffffffu, e, j);
    }
    if (lane < k) {
        w[lane] = e / sum;
    }
}

// topk_weights_warp for non-NaN logits with PER per lane (n_expert <= 32 * PER, PER 8 or 16), in
// fewer cycles a round (#1265): each lane sorts its logits once (a bitonic network over 64-bit
// keys: the logit's order-preserving bits, -0 as +0 so that the two tie as in the comparisons
// above, then the id's complement, so a larger key is a larger logit or a tie with a lower id),
// and each of the k rounds takes the heads' best with two warp reductions (redux.sync: the
// largest logit, then the lowest id holding it) instead of a scan and a 5-step butterfly; the
// winning lane pops its head. The same ids, and the same picked logits (a +0 for a -0, which
// leaves e^(l - m) unchanged) into the same weight arithmetic: the same bits. Compute
// capability 8.0+ (redux.sync).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
template <int PER, bool CG>
__device__ __forceinline__ void topk_weights_warp_sorted(const float * l, int n_expert, int k, int32_t * ids,
                                                         float * w, int lane) {
    static_assert(PER == 8 || PER == 16, "PER");
    uint64_t c[PER];
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int e = lane + 32 * i;
        // Padding: key 0, below every logit's (-inf's is 0x007fffff), and the highest ids.
        uint32_t key = 0;
        if (e < n_expert) {
            uint32_t u = __float_as_uint(logit<CG>(l, e));
            u          = (u & 0x7fffffffu) == 0 ? 0u : u;
            key        = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            // A NaN (never picked above while other logits remain) last, with the padding.
            key        = (u & 0x7fffffffu) > 0x7f800000u ? 0u : key;
        }
        c[i] = ((uint64_t) key << 32) | (uint32_t) ~e;
    }
    // Descending.
#pragma unroll
    for (int kk = 2; kk <= PER; kk <<= 1) {
#pragma unroll
        for (int j = kk >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int i = 0; i < PER; i++) {
                const int p = i ^ j;
                if (p > i) {
                    const uint64_t a = c[i], b = c[p];
                    const bool     sw = (i & kk) == 0 ? a < b : a > b;
                    c[i]              = sw ? b : a;
                    c[p]              = sw ? a : b;
                }
            }
        }
    }
    float pick = -INFINITY;
    for (int r = 0; r < k; r++) {
        const uint32_t hk = (uint32_t) (c[0] >> 32);
        const uint32_t m  = __reduce_max_sync(0xffffffffu, hk);
        const uint32_t ne = __reduce_max_sync(0xffffffffu, hk == m ? (uint32_t) c[0] : 0u);
        const int      e  = (int) ~ne;
        if (lane == 0) {
            ids[r] = e;
        }
        if (lane == r) {
            pick = __uint_as_float((m & 0x80000000u) ? (m & 0x7fffffffu) : ~m);
        }
        if ((e & 31) == lane) {
#pragma unroll
            for (int i = 0; i < PER - 1; i++) {
                c[i] = c[i + 1];
            }
            c[PER - 1] = 0;
        }
    }
    if (k > 32) {
        __syncwarp();
        if (lane == 0) {
            weights_token<CG>(l, ids, k, w);
        }
        return;
    }
    const float m = __shfl_sync(0xffffffffu, pick, 0);
    const float x = expf(pick - m);
    float       sum = 0.0f;
    for (int j = 0; j < k; j++) {
        sum += __shfl_sync(0xffffffffu, x, j);
    }
    if (lane < k) {
        w[lane] = x / sum;
    }
}

// The same with 32-bit keys and no sort (half the registers): each round takes the lane's
// largest key, the warp's largest of those (redux.sync), then the lowest id holding it (the
// lane's lowest slot with that key, redux.sync), and the winner zeroes that slot.
// BALLOT: the round's winning lane, when one lane alone holds the largest key (a ballot), writes
// the id itself and the second reduction runs only on ties.
template <int PER, bool CG, bool BALLOT = false>
__device__ __forceinline__ void topk_weights_warp_keys(const float * l, int n_expert, int k, int32_t * ids,
                                                       float * w, int lane) {
    static_assert(PER == 8 || PER == 16, "PER");
    uint32_t c[PER];
#pragma unroll
    for (int i = 0; i < PER; i++) {
        const int e = lane + 32 * i;
        uint32_t key = 0;
        if (e < n_expert) {
            uint32_t u = __float_as_uint(logit<CG>(l, e));
            u          = (u & 0x7fffffffu) == 0 ? 0u : u;
            key        = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
            key        = (u & 0x7fffffffu) > 0x7f800000u ? 0u : key;
        }
        c[i] = key;
    }
    float pick = -INFINITY;
    for (int r = 0; r < k; r++) {
        uint32_t t[PER / 2];
#pragma unroll
        for (int i = 0; i < PER / 2; i++) {
            t[i] = max(c[2 * i], c[2 * i + 1]);
        }
#pragma unroll
        for (int s = PER / 4; s >= 1; s /= 2) {
#pragma unroll
            for (int i = 0; i < s; i++) {
                t[i] = max(t[2 * i], t[2 * i + 1]);
            }
        }
        const uint32_t m = __reduce_max_sync(0xffffffffu, t[0]);
        uint32_t       slot = PER;
#pragma unroll
        for (int i = PER - 1; i >= 0; i--) {
            slot = c[i] == m ? i : slot;
        }
        uint32_t e;
        if constexpr (BALLOT) {
            const uint32_t holders = __ballot_sync(0xffffffffu, t[0] == m);
            if (__popc(holders) == 1) {
                // Only the holder needs the id: it writes it and pops below.
                e = lane + 32 * slot;
                if (t[0] == m) {
                    ids[r] = (int32_t) e;
                } else {
                    e = 0xffffffffu;
                }
            } else {
                e = __reduce_min_sync(0xffffffffu, slot < PER ? lane + 32 * slot : 0xffffffffu);
                if (lane == 0) {
                    ids[r] = (int32_t) e;
                }
            }
        } else {
            e = __reduce_min_sync(0xffffffffu, slot < PER ? lane + 32 * slot : 0xffffffffu);
            if (lane == 0) {
                ids[r] = (int32_t) e;
            }
        }
        if (lane == r) {
            pick = __uint_as_float((m & 0x80000000u) ? (m & 0x7fffffffu) : ~m);
        }
#pragma unroll
        for (int i = 0; i < PER; i++) {
            c[i] = e == (uint32_t) (lane + 32 * i) ? 0u : c[i];
        }
    }
    if (k > 32) {
        __syncwarp();
        if (lane == 0) {
            weights_token<CG>(l, ids, k, w);
        }
        return;
    }
    const float m = __shfl_sync(0xffffffffu, pick, 0);
    const float x = expf(pick - m);
    float       sum = 0.0f;
    for (int j = 0; j < k; j++) {
        sum += __shfl_sync(0xffffffffu, x, j);
    }
    if (lane < k) {
        w[lane] = x / sum;
    }
}
#endif

}  // namespace router_select
