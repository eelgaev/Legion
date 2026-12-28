// NemoChonk's MoE routing of one token from its logits (sigmoid, the selection bias, the k highest,
// their weights) for nc_ops.cu: the bits of the ggml-cuda nodes it replaces (src/model/nemochonk/
// ops.rs names them).

#pragma once

#include "ggml-cuda/common.cuh"

#include <cmath>
#include <cstdint>

namespace nc_router_select {

// What the selection needs beside the logits.
struct args {
    const float * bias;  // [n_expert]
    int32_t norm, scaled;
    float clamp_min, scale;
};

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__host__ __device__ constexpr int nc_log2(int x) {
    return x <= 1 ? 0 : 1 + nc_log2(x / 2);
}

// Whether ggml-cuda's bitonic_step (argsort.cu, descending) swaps the pair (lo, hi), lo the
// lower column, `up` when (lo & k) == 0. Ids at or past n are the padding columns.
__device__ __forceinline__ bool nc_bitonic_swap(float xl, int il, float xh, int ih, int n, bool up) {
    return up ? (il >= n || (ih < n && xl < xh)) : (ih >= n || (il < n && xl > xh));
}

// A logit: through L2 (CG) where other CTAs of the same grid wrote it.
template <bool CG> __device__ __forceinline__ float logit(const float * l, int e) {
    if constexpr (CG) {
        return __ldcg(l + e);
    } else {
        return l[e];
    }
}

// The first k ranks of ggml-cuda's descending bitonic argsort network over the scores x
// (k_argsort_f32_i32: the row padded to a power of 2, the same compare-exchanges in the same
// stages), so tied scores come out in its order, not a stable one. Column c = lane * P + i lives in
// register i of lane `lane`: stages with j < P swap inside a lane, the others across lanes
// lane ^ (j / P), both lanes taking the same decision. Every compare-exchange of the network is a
// function of the pair only and a stage's pairs are disjoint, so the order the threads run them in
// does not matter: these are its bits. Returns the expert of rank `lane` (k <= 32).
template <int P> __device__ __noinline__ int bitonic_rank(float (&x)[P], int n_expert, int lane) {
    constexpr int W = 32 * P;  // the padded row
    int id[P];
#pragma unroll
    for (int i = 0; i < P; ++i) {
        id[i] = lane * P + i;
    }
    constexpr int LW = nc_log2(W);
    // Shift-counted loops so that every stage unrolls (x and id stay in registers).
#pragma unroll
    for (int lk = 1; lk <= LW; ++lk) {
#pragma unroll
        for (int lj = lk - 1; lj >= 0; --lj) {
            const int k = 1 << lk, j = 1 << lj;
            if (j < P) {
#pragma unroll
                for (int i = 0; i < P; ++i) {
                    if ((i & j) == 0) {
                        const int h = i | j;
                        const bool up = ((lane * P + i) & k) == 0;
                        if (nc_bitonic_swap(x[i], id[i], x[h], id[h], n_expert, up)) {
                            const float tx = x[i];
                            x[i] = x[h];
                            x[h] = tx;
                            const int ti = id[i];
                            id[i] = id[h];
                            id[h] = ti;
                        }
                    }
                }
            } else {
                const int m = j / P;
                const bool is_lo = (lane & m) == 0;
                const bool up = (((is_lo ? lane : lane ^ m) * P) & k) == 0;
#pragma unroll
                for (int i = 0; i < P; ++i) {
                    const float ox = __shfl_xor_sync(0xffffffff, x[i], m);
                    const int oi = __shfl_xor_sync(0xffffffff, id[i], m);
                    const bool sw = is_lo ? nc_bitonic_swap(x[i], id[i], ox, oi, n_expert, up) :
                                            nc_bitonic_swap(ox, oi, x[i], id[i], n_expert, up);
                    if (sw) {
                        x[i] = ox;
                        id[i] = oi;
                    }
                }
            }
        }
    }
    // Rank r is column r: register r % P of lane r / P.
    int mine = 0;
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const int o = __shfl_sync(0xffffffff, id[i], lane / P);
        if (lane % P == i) {
            mine = o;
        }
    }
    return mine;
}

// One warp (all 32 lanes call it) routes one token: the k <= 32 experts of the highest
// sigmoid(l) + bias into ids[0..k), descending, and their weights into w[0..k). 32 * P is the row
// padded to ggml-cuda's power of 2.
//
// k + 1 rounds of a warp maximum find the k highest scores and the one after them. Where they are
// all distinct their order is the only descending one, so it is the argsort's; where two are equal
// (or a score is not a number) the argsort's own network decides (bitonic_rank).
template <int P, bool CG>
__device__ __forceinline__ void route(const float * l, const args & a, int n_expert, int k, int32_t * ids, float * w,
                                      int lane) {
    float x[P], y[P];  // the scores and the logits
    bool odd = false;
#pragma unroll
    for (int i = 0; i < P; ++i) {
        const int e = lane * P + i;
        const bool in = e < n_expert;
        y[i] = in ? logit<CG>(l, e) : 0.0f;
        x[i] = in ? nc_sigmoid(y[i]) + a.bias[e] : 0.0f;
        // Not finite: the integer test, which --use_fast_math does not drop.
        odd |= in && (__float_as_uint(x[i]) & 0x7f800000u) == 0x7f800000u;
    }
    float v[P];
#pragma unroll
    for (int i = 0; i < P; ++i) {
        v[i] = lane * P + i < n_expert ? x[i] : -INFINITY;
    }
    int mine = 0;          // lane r: rank r's expert and logit
    float mine_l = 0.0f;
    float before = 0.0f;   // the last round's maximum
    const int rounds = k < n_expert ? k + 1 : k;
    for (int r = 0; r < rounds; ++r) {
        float bv = v[0];
        int bi = 0;
#pragma unroll
        for (int i = 1; i < P; ++i) {
            if (v[i] > bv) {
                bv = v[i];
                bi = i;
            }
        }
        float top = bv;
#pragma unroll
        for (int m = 16; m >= 1; m /= 2) {
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, m));
        }
        odd |= r > 0 && top == before;
        before = top;
        const unsigned owners = __ballot_sync(0xffffffffu, bv == top);
        const int owner = owners != 0 ? __ffs(owners) - 1 : 0;
        const int e = __shfl_sync(0xffffffffu, lane * P + bi, owner);
        const float le = __shfl_sync(0xffffffffu, y[bi], owner);
        if (lane == r) {
            mine = e;
            mine_l = le;
        }
        if (lane == owner) {
#pragma unroll
            for (int i = 0; i < P; ++i) {
                if (i == bi) {
                    v[i] = -INFINITY;
                }
            }
        }
    }
    if (__any_sync(0xffffffffu, odd)) {
        mine = bitonic_rank<P>(x, n_expert, lane);
        mine_l = lane < k ? logit<CG>(l, mine) : 0.0f;
    }
    float wv = lane < k ? nc_sigmoid(mine_l) : 0.0f;
    if (a.norm) {
        float sum = warp_reduce_sum(wv);
        sum = fminf(fmaxf(sum, a.clamp_min), INFINITY);
        wv = wv / sum;
    }
    if (a.scaled) {
        const float zero = 0.0f;
        wv = a.scale * wv + zero;
    }
    if (lane < k) {
        ids[lane] = mine;
        w[lane] = wv;
    }
}

}  // namespace nc_router_select
