// `--tp-moe-ep-balance` (#1456): which rank computes each routed expert of a step when every
// rank holds all of them (the host side, the rule and its CPU form are in
// src/model/core/tp_ep/balance.rs). Kernels only.
//
// One CTA: the step's pairs counted per expert in shared memory, each used expert's place in
// the order "most pairs first, then the lower id", and from the place its rank; then every
// pair's id and router weight, or -1 and 0 for a pair another rank computes.

#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int MAX_EXPERTS = 1024;  // balance::MAX_EXPERTS
constexpr int THREADS     = 512;   // balance::THREADS

struct legion_ep_balance {
    const int32_t * ids;   // [n_used, n]: pair (j, t) at ids + j * ids_s0 + t * ids_s1
    int64_t         ids_s0;
    int64_t         ids_s1;
    const float *   w;     // the router weights, the same way
    int64_t         w_s0;
    int64_t         w_s1;
    const int32_t * rows;  // [n]: rows whose entry is another row are padding; null: none
    int32_t *       out_ids;  // [n * n_used] contiguous
    float *         out_w;    // [n * n_used] contiguous
    int32_t         n_used;
    int32_t         n;
    int32_t         n_expert;
    int32_t         rank;
    int32_t         ranks;
};

__global__ void __launch_bounds__(THREADS) ep_balance_kernel(const legion_ep_balance p) {
    __shared__ int cnt[MAX_EXPERTS];
    __shared__ int own[MAX_EXPERTS];
    const int tid   = threadIdx.x;
    const int pairs = p.n_used * p.n;
    for (int e = tid; e < p.n_expert; e += THREADS) {
        cnt[e] = 0;
    }
    __syncthreads();
    for (int i = tid; i < pairs; i += THREADS) {
        const int t = i / p.n_used, j = i % p.n_used;
        if (p.rows && p.rows[t] != t) {
            continue;
        }
        const int e = p.ids[j * p.ids_s0 + t * p.ids_s1];
        if (e >= 0 && e < p.n_expert) {
            atomicAdd(&cnt[e], 1);
        }
    }
    __syncthreads();
    for (int e = tid; e < p.n_expert; e += THREADS) {
        const int c = cnt[e];
        int       r = e % p.ranks;  // only padding rows chose it: its pairs are skipped anyway
        if (c > 0) {
            int place = 0;
            for (int f = 0; f < p.n_expert; ++f) {
                const int d = cnt[f];
                place += d > c || (d == c && f < e);
            }
            const int in = place % p.ranks;
            r            = (place / p.ranks) & 1 ? p.ranks - 1 - in : in;
        }
        own[e] = r;
    }
    __syncthreads();
    for (int i = tid; i < pairs; i += THREADS) {
        const int  t = i / p.n_used, j = i % p.n_used;
        const int  e    = p.ids[j * p.ids_s0 + t * p.ids_s1];
        const bool mine = e >= 0 && e < p.n_expert && own[e] == p.rank;
        p.out_ids[i]    = mine ? e : -1;
        p.out_w[i]      = mine ? p.w[j * p.w_s0 + t * p.w_s1] : 0.0f;
    }
}

}  // namespace

// The kernel as the CUDA runtime knows it (its host stub), for Rust's cudaLaunchKernel.
extern "C" const void * const legion_ep_balance_kernel = reinterpret_cast<const void *>(&ep_balance_kernel);
