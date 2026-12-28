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

// A lane's best logit so far: its value and expert id (-inf and INT_MAX: none).
struct Best {
    float v;
    int   e;
};

// The better of two: the bigger value, on ties the lower id. No NaN gets in here (lane_best).
__device__ __forceinline__ Best better(const Best a, const Best b) {
    return b.v > a.v || (b.v == a.v && b.e < a.e) ? b : a;
}

// The best of a lane's logits v (expert lane + 32 * i at i, up to n_expert): up to 8 in a tree
// three comparisons deep, more one after another (a tree of 16 took longer). A NaN never wins.
template <int N>
__device__ __forceinline__ Best lane_best(const float (&v)[N], int n_expert, int lane) {
    if constexpr (N > 8) {
        Best best{-INFINITY, INT_MAX};
#pragma unroll
        for (int i = 0; i < N; i++) {
            const int e = lane + 32 * i;
            if (e < n_expert && (v[i] > best.v || (v[i] == best.v && e < best.e))) {
                best = Best{v[i], e};
            }
        }
        return best;
    }
    Best b[N];
#pragma unroll
    for (int i = 0; i < N; i++) {
        const int e = lane + 32 * i;
        b[i] = e < n_expert && v[i] == v[i] ? Best{v[i], e} : Best{-INFINITY, INT_MAX};
    }
#pragma unroll
    for (int m = N / 2; m >= 1; m /= 2) {
#pragma unroll
        for (int i = 0; i < m; i++) {
            b[i] = better(b[i], b[i + m]);
        }
    }
    return b[0];
}

// topk_warp_picks for at most 32 * N experts.
template <bool CG, int N>
__device__ __forceinline__ void topk_warp_picks_n(const float * l, int n_expert, int k, int32_t * ids, int lane,
                                                  float & pick) {
    float v[N];
#pragma unroll
    for (int i = 0; i < N; i++) {
        const int e = lane + 32 * i;
        v[i] = e < n_expert ? logit<CG>(l, e) : -INFINITY;
    }
    // Only the lane whose logit a round takes looks for its best again.
    Best best = lane_best<N>(v, n_expert, lane);
    for (int r = 0; r < k; r++) {
        float top = best.v;
#pragma unroll
        for (int m = 16; m >= 1; m /= 2) {
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, m));
        }
        const unsigned at = __ballot_sync(0xffffffffu, best.v == top && best.e != INT_MAX);
        // All logits NaN (no value ever beats -inf): no expert won, so take expert r, a valid
        // and distinct id, instead of INT_MAX, which the expert matmuls would index with
        // (#1266). The same on every lane; finite or -inf logits always pick an expert. Nothing
        // is taken out then, so the next round picks r + 1.
        const bool none = at == 0u;
        int be = r;
        if (!none) {
            int from = __ffs(at) - 1;
            be = __shfl_sync(0xffffffffu, best.e, from);
            if ((at & (at - 1u)) != 0u) {
                // Equal values on several lanes: the lowest id.
                be = (at >> lane) & 1u ? best.e : INT_MAX;
#pragma unroll
                for (int m = 16; m >= 1; m /= 2) {
                    be = min(be, __shfl_xor_sync(0xffffffffu, be, m));
                }
                from = be % 32;
            }
            top = __shfl_sync(0xffffffffu, best.v, from);
        }
        if (lane == 0) {
            ids[r] = be;
        }
        if (lane == r) {
            pick = top;
        }
        // take it out
        if (!none && be % 32 == lane) {
#pragma unroll
            for (int i = 0; i < N; i++) {
                if (lane + 32 * i == be) {
                    v[i] = -INFINITY;
                }
            }
            best = lane_best<N>(v, n_expert, lane);
        }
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
    if (n_expert <= 32 * 8) {
        topk_warp_picks_n<CG, 8>(l, n_expert, k, ids, lane, pick);
    } else {
        topk_warp_picks_n<CG, MAX_PER_LANE>(l, n_expert, k, ids, lane, pick);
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

}  // namespace router_select
