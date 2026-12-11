// A MoE layer's routed experts in one launch (#1371, `legion serve --expert-mv-glu-down`): the
// SwiGLU op's tiles (gate and up) and the down op's tiles in one grid, the down tiles after the
// gate/up ones. A down CTA issues its tile's loads first, then waits until every gate/up tile of
// its pair has written its rows (a completion counter per pair), then quantizes its users'
// columns of the SwiGLU result into shared memory as quantize_x does and computes the tile from
// there (rows_dot's XS). So the down weights stream in while the gate/up tiles finish, and the
// quantize_x launch and the second launch's ramp are gone. Every gate/up row is computed by
// tile_one as before; every down row by the same lanes, units and shuffles as the down op's
// tile kernel (a row's sums do not depend on the tile's size); every Q8_1 block by quantize_x's
// arithmetic: the same bits.
//
// The down CTAs only wait on gate/up CTAs, which come first in the grid: the GPU dispatches a
// grid's CTAs in order, so every CTA a down CTA waits on is resident or done by then. The wait is
// still bounded (SPIN_MAX), so a broken assumption gives wrong numbers rather than a hung GPU.

#include "kernels.cuh"

extern "C" {

struct legion_expert_glu_down {
    legion_expert_mv gu;  // the SwiGLU op's launch (its activations quantized already)
    legion_expert_mv dn;  // the down op's: x is gu's dst, n_x == n_used
    int32_t tiles_gu, tiles_dn;
    int32_t xs_cols;      // activation columns of a down CTA's shared memory (users at once)
    int32_t dn_tile;      // bytes of a down tile (dn.rows_per_cta rows), 16-byte aligned
};

// Whether the two ops' types have the fused kernel (Q5_K gate/up with Q5_K or Q6_K down).
int legion_expert_glu_down_supported(int gu_type, int dn_type);

// Returns a cudaError_t.
int legion_expert_glu_down_launch(int gu_type, int dn_type, const legion_expert_glu_down * p, int smem,
                                  void * stream);

}  // extern "C"

namespace {

constexpr int GD_PAIRS = 512;  // the most pairs a step has (stage_copy's STAGE_PAIRS)
constexpr long long SPIN_MAX = 1LL << 22;  // ~1 s of 256 ns sleeps

// Per pair: the gate/up CTAs done, and the down CTAs past their wait (the last one sets both back
// to 0 for the next launch; launches of one device run in stream order).
__device__ unsigned int gd_gu_done[GD_PAIRS];
__device__ unsigned int gd_dn_seen[GD_PAIRS];

// Whether the pair's CTAs compute anything (tile_one's early returns, part 0, no staging).
__device__ __forceinline__ bool pair_works(const legion_expert_mv & p, int pair, int & e) {
    e = expert_of(p, pair);
    if (e < 0 || e >= p.n_w) {
        return false;
    }
    return find_users<MAX_USERS>(p, pair, e, 0).n > 0;
}

// quantize_x's Q8_1 blocks of the users' columns (pairs us.q[0..us.n)) of p.x into xs, read
// through L2 (the gate/up CTAs that wrote them ran on other SMs).
__device__ __forceinline__ void quantize_users(const legion_expert_mv & p, const Users & us, block_q8_1 * xs) {
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    const int xcols = p.k / QK8_1;
    for (int u = 0; u < us.n; u++) {
        const int c = (us.q[u] / p.n_used) * p.n_x + (p.n_x == 1 ? 0 : us.q[u] % p.n_used);
        const float * col = (const float *) ((const char *) p.x + (c / p.n_x) * p.x_nb2 + (c % p.n_x) * p.x_nb1);
        for (int base = warp * WARP_SIZE; base < p.k; base += THREADS) {
            const int el      = base + lane;
            const float xi    = __ldcg(col + el);
            float amax        = fabsf(xi);
            float sum         = xi;
            amax              = warp_reduce_max<QK8_1>(amax);
            sum               = warp_reduce_sum<QK8_1>(sum);
            const float d     = amax / 127.0f;
            const int8_t q    = amax == 0.0f ? 0 : roundf(xi / d);
            block_q8_1 * b    = xs + u * xcols + el / QK8_1;
            b->qs[el % QK8_1] = q;
            if (el % QK8_1 == 0) {
                b->ds = make_half2(d, sum);
            }
        }
    }
}

// A down tile (tile_one's tile path for a single matrix, part 0): the loads, the wait for the
// pair's gate/up tiles, then the dot products from shared memory.
template <ggml_type type, int DOTS>
__device__ __forceinline__ void down_tile(const legion_expert_glu_down & g, char * tile, int pair, int tx) {
    constexpr int MAX_LOADS = TILE_MAX / (16 * THREADS);
    const legion_expert_mv & p = g.dn;
    int e;
    if (!pair_works(p, pair, e)) {
        return;  // uniform: no gate/up CTA of the pair counts either
    }
    Users us          = find_users<MAX_USERS>(p, pair, e, 0);
    const int r0      = tx * p.rows_per_cta;
    const int nrows   = min(p.rows_per_cta, p.rows - r0);
    const char * src  = p.w + (int64_t) e * p.w_nb2 + (int64_t) r0 * p.w_nb1;
    const int chunks  = nrows * (int) p.w_nb1 / 16;
    block_q8_1 * xs   = (block_q8_1 *) (tile + g.dn_tile);
    uint4 v[MAX_LOADS];
#pragma unroll
    for (int i = 0; i < MAX_LOADS; i++) {
        const int c = threadIdx.x + i * THREADS;
        if (c < chunks) {
            v[i] = __ldg((const uint4 *) src + c);
        }
    }
#pragma unroll
    for (int i = 0; i < MAX_LOADS; i++) {
        const int c = threadIdx.x + i * THREADS;
        if (c < chunks) {
            ((uint4 *) tile)[c] = v[i];
        }
    }
    if (threadIdx.x == 0) {
        long long spins = 0;
        while (*(volatile unsigned int *) &gd_gu_done[pair] < (unsigned int) g.tiles_gu && spins++ < SPIN_MAX) {
            __nanosleep(256);
        }
        __threadfence();
    }
    __syncthreads();
    for (int skip = 0;;) {
        quantize_users(p, us, xs);
        __syncthreads();
        rows_dot_any<type, false, DOTS, MAX_USERS, true>(p, tile, nullptr, nrows, r0, us, xs);
        skip += MAX_USERS;
        if (skip >= us.total) {
            break;
        }
        __syncthreads();  // xs is rewritten for the next chunk
        us = find_users<MAX_USERS>(p, pair, e, skip);
    }
    if (threadIdx.x == 0) {
        if (atomicAdd(&gd_dn_seen[pair], 1u) == (unsigned int) g.tiles_dn - 1) {
            gd_dn_seen[pair] = 0;
            gd_gu_done[pair] = 0;
        }
    }
}

// CTA b < tiles_gu * pairs: gate/up tile b % tiles_gu of pair b / tiles_gu (expert_mv_tile's grid
// in row-major order); the rest: down tiles alike.
template <ggml_type GT, int GDOTS, ggml_type DT, int DDOTS>
__global__ void __launch_bounds__(THREADS, 1024 / THREADS) expert_glu_down(const legion_expert_glu_down g) {
    extern __shared__ __align__(16) char tile[];
    const int pairs = g.gu.n_used * g.gu.n_tok;
    const int n_gu  = g.tiles_gu * pairs;
    const int b     = blockIdx.x;
    if (b < n_gu) {
        const int pair = b / g.tiles_gu;
        int e;
        const bool works = pair_works(g.gu, pair, e);
        tile_one<GT, true, GDOTS, 0, MAX_USERS>(g.gu, tile, pair, b % g.tiles_gu);
        if (works) {
            __threadfence();
            __syncthreads();
            if (threadIdx.x == 0) {
                atomicAdd(&gd_gu_done[pair], 1u);
            }
        }
        return;
    }
    const int d = b - n_gu;
    down_tile<DT, DDOTS>(g, tile, d / g.tiles_dn, d % g.tiles_dn);
}

template <ggml_type GT, ggml_type DT>
int launch_pair(const legion_expert_glu_down & g, int smem, cudaStream_t s) {
    // tile_one's dot products as launch() picks them with DOT_AUTO (the only mode taken here).
    constexpr int GDOTS = 1;  // auto_once<GT, true>: Q4_K / Q5_K gate/up decoded once
    constexpr int DDOTS = 0;  // auto_once<DT, false> for Q5_K and Q6_K: one vec_dot per user
    const int pairs = g.gu.n_used * g.gu.n_tok;
    const int grid  = (g.tiles_gu + g.tiles_dn) * pairs;
    if (smem > 48 * 1024) {
        const cudaError_t e = cudaFuncSetAttribute(expert_glu_down<GT, GDOTS, DT, DDOTS>,
                                                   cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) {
            return (int) e;
        }
    }
    expert_glu_down<GT, GDOTS, DT, DDOTS><<<grid, THREADS, smem, s>>>(g);
    return (int) cudaGetLastError();
}

}  // namespace

int legion_expert_glu_down_supported(int gu_type, int dn_type) {
    return gu_type == GGML_TYPE_Q5_K && (dn_type == GGML_TYPE_Q5_K || dn_type == GGML_TYPE_Q6_K) ? 1 : 0;
}

int legion_expert_glu_down_launch(int gu_type, int dn_type, const legion_expert_glu_down * p, int smem,
                                  void * stream) {
    const legion_expert_glu_down & g = *p;
    if (!legion_expert_glu_down_supported(gu_type, dn_type) || g.gu.n_used * g.gu.n_tok > GD_PAIRS ||
        g.tiles_gu < 1 || g.tiles_dn < 1 || g.dn.k % QK8_1 != 0 || g.xs_cols < 1 || g.xs_cols > MAX_USERS ||
        g.dn_tile % 16 != 0 || g.dn_tile + g.xs_cols * (g.dn.k / QK8_1) * (int) sizeof(block_q8_1) > smem ||
        g.gu.n_used != g.dn.n_used || g.gu.n_tok != g.dn.n_tok || g.gu.ids != g.dn.ids || g.gu.n_w != g.dn.n_w ||
        g.gu.id_base != g.dn.id_base || g.gu.id_map != g.dn.id_map || g.gu.n_map != g.dn.n_map ||
        g.dn.x != g.gu.dst || g.dn.n_x != g.dn.n_used || g.gu.w2 == nullptr || g.dn.w2 != nullptr) {
        return (int) cudaErrorInvalidValue;
    }
    // Only the plain tile path of both ops (tile_one's part 0 with nothing staged, split or skipped).
    for (const legion_expert_mv * o : {&g.gu, &g.dn}) {
        if (o->part != 0 || o->stage != nullptr || o->vram_kernel != 0 || o->vram_pf != 0 || o->link_ctas != 0 ||
            o->halves != 0 || o->pad_rows != nullptr || o->zero_skipped != 0 || o->dot != DOT_AUTO ||
            o->pipe_tiles != 0 || o->q4k_units != 0) {
            return (int) cudaErrorInvalidValue;
        }
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (dn_type == GGML_TYPE_Q6_K) {
        return launch_pair<GGML_TYPE_Q5_K, GGML_TYPE_Q6_K>(g, smem, s);
    }
    return launch_pair<GGML_TYPE_Q5_K, GGML_TYPE_Q5_K>(g, smem, s);
}
