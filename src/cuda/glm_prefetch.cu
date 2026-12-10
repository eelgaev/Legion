// GLM-5.3-Flash's parallel decode, `--glm-prefetch` (#747): layer L + 1's likely uncached
// experts copied into VRAM while layer L finishes. Kernels only; the Rust side
// (src/model/glm5next/par/prefetch.rs, src/model/core/expert_mv/ahead.rs) launches them with
// cudaLaunchKernel and owns the memory (a staging ring per GPU, laid out by
// src/residency/ep_prefetch.rs).
//
// - `route_kernel` (side stream): the next layer's router applied to this layer's FFN input,
//   sigmoid plus bias, top n_used per token, as router_ids_kernel in glm5next.cu selects. A warp
//   per expert computes its logit for every token; the last CTA to finish picks the top experts
//   and writes them rank-major (all tokens' first choices, then their second ones, ...), raw and
//   as this GPU's tiered ids (its own experts only, -1 for the others). A guess only: its bits
//   never reach the step's results.
// - `match_kernel` (compute stream, after the copies): the staging slot of each of the real
//   step's pairs, -1 where the guess did not stage its expert.
// - `cached_kernel` (compute stream, `--glm-pair-balance`): the owners' cached experts plus the
//   ones the guess stages on their owner, from inputs every GPU of the pair has alike.
//
// `--expert-prefetch` (#1371, src/model/core/expert_ahead.rs) uses them for one GPU's expert
// cache: `route_kernel` on the side stream with no bias (posting each guess to a mailbox),
// `copier_kernel` (below) copying on a side stream for the whole step, and `match_kernel` taking
// the staged slots only once the half's landed flag holds the layer's tag: nothing waits.

#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int ROUTE_WARPS  = 8;   // experts per CTA
constexpr int ROUTE_TOKENS = 16;  // most tokens of a predicted step
constexpr int ROUTE_RT     = 16;  // experts per lane in the selection: up to 512

__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + expf(-x));
}

struct Route {
    const float *   x;       // [n][k] F32
    const float *   w;       // [n_expert][k] F32 (the router's ne0 = k)
    const float *   bias;    // [n_expert], or null: none (top n_used of the logits)
    const int32_t * table;   // the next layer's lookup table on this GPU, [n_expert]
    float *         logits;  // scratch [n][n_expert]
    int32_t *       raw;     // out: [n_used][n] expert ids
    int32_t *       tiered;  // out: [n_used][n] tiered ids of the owned experts, -1 for the others
    uint32_t *      done;    // CTAs finished; the last one resets it
    int32_t         k, n_expert, n_used, n;
    int32_t         lo, hi;  // this GPU's experts
    // `--expert-prefetch`: the copier's mailbox (null: GLM's, no post). After the selection the
    // last CTA writes the request's record into `rec[seq % 2]` and then raises `seq` by one.
    uint32_t *      seq;
    int64_t *       rec;     // [2][REC]
    const char *    src[3];  // the layer's tiered gate, up and down stacks
    int64_t         nb2[3];
    int32_t         vram_below, layer;
};

// A request's record (`--expert-prefetch`): the layer, its guess's pairs, the VRAM slots, the
// stacks and their experts' bytes.
constexpr int REC = 9;

__global__ void __launch_bounds__(ROUTE_WARPS * 32) route_kernel(const Route r) {
    const int lane = threadIdx.x % 32;
    const int e    = blockIdx.x * ROUTE_WARPS + threadIdx.x / 32;
    if (e < r.n_expert) {
        float acc[ROUTE_TOKENS];
#pragma unroll
        for (int t = 0; t < ROUTE_TOKENS; t++) {
            acc[t] = 0.0f;
        }
        const float4 * w = (const float4 *) (r.w + (int64_t) e * r.k);
        for (int i = lane; i < r.k / 4; i += 32) {
            const float4 a = __ldg(w + i);
#pragma unroll
            for (int t = 0; t < ROUTE_TOKENS; t++) {
                if (t < r.n) {
                    const float4 b = ((const float4 *) (r.x + (int64_t) t * r.k))[i];
                    acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                }
            }
        }
#pragma unroll
        for (int t = 0; t < ROUTE_TOKENS; t++) {
            float v = acc[t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, o);
            }
            if (lane == 0 && t < r.n) {
                r.logits[t * r.n_expert + e] = v;
            }
        }
    }
    // The last CTA selects (threadfence reduction, as CUDA's sample of it).
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(r.done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) {
        return;
    }
    __threadfence();
    for (int t = threadIdx.x / 32; t < r.n; t += ROUTE_WARPS) {
        const float * lg = r.logits + t * r.n_expert;
        float         sc[ROUTE_RT];
        uint32_t      taken = 0;
#pragma unroll
        for (int q = 0; q < ROUTE_RT; q++) {
            const int i = lane + 32 * q;
            sc[q]       = i < r.n_expert ? sigm(__ldcg(lg + i)) + (r.bias ? r.bias[i] : 0.0f) : -INFINITY;
            if (i >= r.n_expert) {
                taken |= 1u << q;
            }
        }
        for (int j = 0; j < r.n_used; j++) {
            float bv = -INFINITY;
            int   bi = INT32_MAX;
#pragma unroll
            for (int q = 0; q < ROUTE_RT; q++) {
                if (!(taken >> q & 1) && (sc[q] > bv || bi == INT32_MAX)) {
                    bv = sc[q];
                    bi = lane + 32 * q;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int   oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (oi != INT32_MAX && (bi == INT32_MAX || ov > bv || (ov == bv && oi < bi))) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                const bool ok           = bi >= 0 && bi < r.n_expert;
                r.raw[j * r.n + t]      = ok ? bi : -1;
                r.tiered[j * r.n + t]   = ok && bi >= r.lo && bi < r.hi ? r.table[bi] : -1;
            }
            if (bi != INT32_MAX && bi % 32 == lane) {
                taken |= 1u << (bi / 32);
            }
        }
    }
    if (r.seq != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            // The guess is written (the CTA's barrier, then a fence): the record, then the post.
            __threadfence();
            const uint32_t s   = *(volatile uint32_t *) r.seq + 1;
            int64_t *      out = r.rec + (s % 2) * REC;
            const int64_t  v[REC] = { r.layer, (int64_t) r.n_used * r.n, r.vram_below, (int64_t) r.src[0],
                                      (int64_t) r.src[1], (int64_t) r.src[2], r.nb2[0], r.nb2[1], r.nb2[2] };
            for (int i = 0; i < REC; i++) {
                ((volatile int64_t *) out)[i] = v[i];
            }
            __threadfence();
            asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(r.seq), "r"(s) : "memory");
        }
    }
    if (threadIdx.x == 0) {
        *r.done = 0;
    }
}

// `--expert-prefetch`: one CTA on a side stream for a whole step, launched before it. It takes
// the newest request the route kernels posted, picks the guess's first `cap` distinct uncached
// experts (tiered ids at or past `vram_below`) in rank order, writes each guess pair's slot
// (-1: none), copies the experts' gate, up and down bytes from host memory into the slots, and
// then sets the half's landed flag to the layer's tag (layer + 1). It ends when `stop` is set,
// or after `idle_ns` without a new request. A request's half (layer % 2) is only rewritten by the
// route kernel two layers on, which runs after the layer's match: so a flag the match sees set
// means the copies of exactly that layer's guess are in.
struct Copier {
    const uint32_t * seq;
    const int64_t *  rec;
    const uint32_t * stop;
    char *           ring;
    int64_t          half, guess, table, slots, slot, flag_at;
    int32_t          cap;
    int64_t          idle_ns;
    uint32_t *       stats;  // `LEGION_DEBUG_EXPERT_AHEAD` (null: none): [5] requests taken, [6] experts copied
};

constexpr int COPIER_THREADS = 1024;
constexpr int COPIER_CAP     = 16;
constexpr int COPIER_UNROLL  = 8;

__device__ __forceinline__ uint32_t ld_acquire(const uint32_t * p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint64_t global_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void __launch_bounds__(COPIER_THREADS) copier_kernel(const Copier c) {
    __shared__ int64_t  rec[REC];
    __shared__ int      go;
    __shared__ int32_t  chosen[COPIER_CAP];
    __shared__ int      n_chosen;
    uint32_t            done = 0;
    for (;;) {
        if (threadIdx.x == 0) {
            const uint64_t t0 = global_ns();
            go                = 0;
            for (;;) {
                if (ld_acquire(c.stop) != 0) {
                    break;
                }
                const uint32_t s = ld_acquire(c.seq);
                if (s != done) {
                    for (int i = 0; i < REC; i++) {
                        rec[i] = ((const volatile int64_t *) c.rec)[(s % 2) * REC + i];
                    }
                    done = s;
                    go   = 1;
                    break;
                }
                if (global_ns() - t0 > (uint64_t) c.idle_ns) {
                    break;
                }
                __nanosleep(500);
            }
        }
        __syncthreads();
        if (!go) {
            return;
        }
        const int     layer = (int) rec[0];
        char *        half  = c.ring + (layer % 2) * c.half;
        const int     n_g   = (int) rec[1];
        if (threadIdx.x == 0) {
            const int32_t * guess = (const int32_t *) (half + c.guess);
            int32_t *       table = (int32_t *) (half + c.table);
            int             k     = 0;
            for (int g = 0; g < n_g; g++) {
                const int e = ((const volatile int32_t *) guess)[g];
                int       s = -1;
                if (e >= (int) rec[2]) {
                    for (int j = 0; j < k; j++) {
                        if (chosen[j] == e) {
                            s = j;
                        }
                    }
                    if (s < 0 && k < c.cap && k < COPIER_CAP) {
                        chosen[k] = e;
                        s         = k++;
                    }
                }
                table[g] = s;
            }
            n_chosen = k;
            if (c.stats != nullptr) {
                c.stats[5] += 1;
                c.stats[6] += k;
            }
        }
        __syncthreads();
        for (int j = 0; j < n_chosen; j++) {
            int64_t off = 0;
            for (int g = 0; g < 3; g++) {
                const int64_t nb  = rec[6 + g];
                const int4 *  src = (const int4 *) ((const char *) rec[3 + g] + chosen[j] * nb);
                int4 *        dst = (int4 *) (half + c.slots + j * c.slot + off);
                const int64_t n16 = nb / 16;
                for (int64_t i0 = threadIdx.x; i0 < n16; i0 += (int64_t) COPIER_THREADS * COPIER_UNROLL) {
                    int4 v[COPIER_UNROLL];
#pragma unroll
                    for (int u = 0; u < COPIER_UNROLL; u++) {
                        const int64_t i = i0 + (int64_t) u * COPIER_THREADS;
                        if (i < n16) {
                            v[u] = src[i];
                        }
                    }
#pragma unroll
                    for (int u = 0; u < COPIER_UNROLL; u++) {
                        const int64_t i = i0 + (int64_t) u * COPIER_THREADS;
                        if (i < n16) {
                            dst[i] = v[u];
                        }
                    }
                }
                off += nb;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"((uint32_t *) (half + c.flag_at)),
                         "r"((uint32_t) layer + 1)
                         : "memory");
        }
        __syncthreads();
    }
}

struct Match {
    const int32_t * ids;     // the step's tiered ids, [n_tok][n_used], ids_nb1 bytes per token
    int64_t         ids_nb1;
    int32_t         n_used, n_tok;
    const int32_t * guess;   // the staged guess: tiered ids, n_guess
    const int32_t * slot;    // stage_copy's slot per guess pair (-1: none)
    int32_t         n_guess;
    int32_t         vram_below;
    int32_t *       out;     // [n_tok * n_used]
    // `--expert-prefetch`: the half's landed flag (null: the stream waited for the copies), and
    // the value it holds once this layer's copies are in. Otherwise every pair reads in place.
    const uint32_t * flag;
    uint32_t         tag;
    // `LEGION_DEBUG_EXPERT_AHEAD`: counters (null: none): matches, matches landed, the step's
    // missed pairs, those the guess staged, those read staged (landed).
    uint32_t *       stats;
};

// One CTA.
__global__ void match_kernel(const Match m) {
    __shared__ bool landed;
    if (threadIdx.x == 0) {
        uint32_t f = m.tag;
        if (m.flag != nullptr) {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(m.flag) : "memory");
        }
        landed = f == m.tag;
    }
    __syncthreads();
    const int n_pairs = m.n_used * m.n_tok;
    for (int q = threadIdx.x; q < n_pairs; q += blockDim.x) {
        const int e = *(const int32_t *) ((const char *) m.ids + (q / m.n_used) * m.ids_nb1 + (q % m.n_used) * 4);
        int       s = -1;
        if ((landed || m.stats != nullptr) && e >= m.vram_below) {
            for (int g = 0; g < m.n_guess; g++) {
                if (m.guess[g] == e && m.slot[g] >= 0) {
                    s = m.slot[g];
                    break;
                }
            }
        }
        if (m.stats != nullptr && e >= m.vram_below) {
            atomicAdd(m.stats + 2, 1u);
            atomicAdd(m.stats + 3, s >= 0 ? 1u : 0u);
            atomicAdd(m.stats + 4, s >= 0 && landed ? 1u : 0u);
        }
        m.out[q] = landed ? s : -1;
    }
    if (m.stats != nullptr && threadIdx.x == 0) {
        atomicAdd(m.stats + 0, 1u);
        atomicAdd(m.stats + 1, landed ? 1u : 0u);
    }
}

struct Cached {
    const int32_t * cached;  // [n_expert]: the owners' cached experts (1) or not (0)
    const int32_t * raw;     // the guess, n_guess expert ids, rank-major
    int32_t         n_guess, n_expert;
    int32_t         lo, mid, hi;  // the pair's experts, the second GPU's first
    int32_t         cap;          // experts a GPU stages per layer
    int32_t *       out;          // [n_expert]
};

// One CTA. Ranks as stage_copy does: a GPU's uncached guessed experts in the order of their
// first guess pairs take its slots while they last.
__global__ void cached_kernel(const Cached c) {
    for (int e = threadIdx.x; e < c.n_expert; e += blockDim.x) {
        c.out[e] = c.cached[e];
    }
    __syncthreads();
    if (threadIdx.x != 0) {
        return;
    }
    int used[2] = { 0, 0 };
    for (int g = 0; g < c.n_guess; g++) {
        const int e = c.raw[g];
        if (e < c.lo || e >= c.hi || c.out[e] != 0) {
            continue;
        }
        const int side = e < c.mid ? 0 : 1;
        if (used[side] < c.cap) {
            used[side]++;
            c.out[e] = 1;
        }
    }
}

}  // namespace

// The kernels as the CUDA runtime knows them, for Rust's cudaLaunchKernel (see gate_q8.cu).
extern "C" const void * const legion_glm_prefetch_route_kernel  = reinterpret_cast<const void *>(&route_kernel);
extern "C" const void * const legion_glm_prefetch_match_kernel  = reinterpret_cast<const void *>(&match_kernel);
extern "C" const void * const legion_glm_prefetch_cached_kernel = reinterpret_cast<const void *>(&cached_kernel);
extern "C" const void * const legion_glm_prefetch_copier_kernel = reinterpret_cast<const void *>(&copier_kernel);
