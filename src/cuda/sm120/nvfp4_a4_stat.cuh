// nvfp4_a4.cu: the grouped (routed experts') W4A4 GEMM with activation-stationary token tiles
// (#1375, `legion serve --nvfp4-a4-expert-stationary`).
//
// Not a standalone header: nvfp4_a4.cu includes it inside its anonymous namespace, after
// nvfp4_a4_tma.cuh (the TMA helpers, a4_tma_map). The kernel body is built only with
// LEGION_FP4_MMA (sm_120a / sm_121a), as the other W4A4 kernels.
//
// nvfp4_a4_gemm's grouped tiles are one CTA per (row tile, token tile): at a MoE expert's short
// k each tile copies its 64 tokens' activation rows again, so every (token, expert) pair's row
// is read once per row tile of its expert (Qwen4-35B-A3B: 8 times for the fused gate/up GEMM,
// 16 times for the down GEMM), and on the GB10 those gathered 16-byte pieces, not the weight
// stream, are what the tiles wait on. Here a CTA takes a token tile (one expert's up to 16 * NT
// pairs) and keeps its activations in shared memory for the whole k (the codes with each
// token's 16-byte chunk c at c ^ (token % 8), so the eight rows of an ldmatrix land in distinct
// bank groups; the scale words block-major, a block's tokens side by side), then walks all the
// expert's row tiles over them, streaming only the weights: a producer warp (warp 8) issues one
// TMA box per weight operand and stage (128 rows, or the gate's and the up weight's 64, of KB
// blocks as stored, LDW bytes a row) from 2D maps over all experts' rows (KB 4; at KB 2 it and
// three copy warps copy the rows 8 bytes at a time instead, see tma_w), into ST stages on
// full / empty mbarriers, and resolves the next token tile (find_tile) into a two-slot ring of
// the tokens' decode scales and output offsets. The 8 MMA warps copy a token tile's
// activations in (16-byte cp.async for the codes, plain loads for the scales), then run
// nvfp4_a4_gemm's fragments and MMAs (MI 2: 4 warps over the rows x 2 over the tokens) row
// tile after row tile, and each row tile's epilogue. One CTA per SM, persistent over the token
// tiles (expert after expert, so the CTAs on one expert's token tiles stream its rows from L2
// side by side). Every output takes the same MMAs in the same k order and the same epilogue
// arithmetic: the same bits as nvfp4_a4_gemm's grouped tiles.
//
// STG (BF16 outputs, act 2): each warp's outputs go through a small piece of shared memory, one
// n8 token tile at a time, and leave as 16-byte stores of whole runs of a token's rows (32 or 64
// bytes) instead of the MMA layout's 2-byte stores (8 rows of a token per 16 bytes, four tokens
// per instruction). The same values at the same places.
namespace a4a {
constexpr int MI = 2, WN = 2, BM = 128, WARPS = 8, COPIERS = 3;
// A stage's weight rows by TMA boxes only when a row's KB blocks are whole 16-byte pieces (KB %
// 4 == 0): a box must start 16-byte aligned, and KB 2's 72-byte steps are not (an illegal
// instruction parameter on the GB10). Else the producer warp and COPIERS copy warps fill the
// stages with 8-byte cp.async.
template <int KB> __host__ __device__ constexpr bool tma_w() {
    return KB * 36 % 16 == 0;
}
template <int KB> __host__ __device__ constexpr int threads() {
    return (WARPS + 1 + (tma_w<KB>() ? 0 : COPIERS)) * 32;
}
// Shared memory bytes of a weight row's KB blocks: as stored, rounded up to 16 (80 bytes at KB
// 2, so a fragment's eight rows g and four lanes t read 32 distinct banks).
template <int KB> __host__ __device__ constexpr int ldw() {
    return (KB * 36 + 15) / 16 * 16;
}
// Shared memory: the ST weight stages, the codes (BN x k / 2 bytes), the scale words (k / 64 x
// BN), then STG's 8 warps' pieces (8 tokens x (rows + 8) BF16 each).
template <int NT, int KB, int ST, bool GLU, bool STG> struct Geo {
    static constexpr int BN = 16 * NT, LDW = ldw<KB>(), STAGE = BM * LDW;
    static constexpr int R = GLU ? 8 * MI : 16 * MI;  // a warp's output rows
    static constexpr int OUT = STG ? WARPS * 8 * (R + 8) * 2 : 0;
    static_assert(STAGE % 128 == 0 && (BM / 2 * LDW) % 128 == 0, "TMA alignment");
    // Bytes for k (a multiple of 256); + 128 to align the stages.
    static constexpr int64_t smem(int64_t k) { return ST * STAGE + BN * (k / 2) + BN * (k / 16) + OUT + 128; }
};
struct Maps {
    CUtensorMap w, w2;
};
}  // namespace a4a

#ifdef LEGION_FP4_MMA
// a4_epilogue's grouped BF16 outputs (act 2; GLU: silu(gate) * up) of this warp through `stage`
// (8 x (R + 8) BF16), one n8 token tile at a time, each token's R rows out as R / 8 16-byte
// stores. Needs every row of the tile below p.m, 16-byte aligned rows (p.m % 8 == 0) and dst.
template <int MI, int NT, bool GLU>
__device__ __forceinline__ void a4a_epilogue_b16(const legion_nvfp4_a4 & p, const float (&acc)[MI][NT][4], int64_t m0,
                                                 int n_tok, const float * x_dec, const int64_t * d_off, float sc,
                                                 float sc2, int wm, int wn, int lane, __nv_bfloat16 * stage) {
    constexpr int R = GLU ? 8 * MI : 16 * MI, LDS = R + 8, Q = R / 8, MO = GLU ? MI / 2 : MI;
    const int g = lane / 4, t = lane % 4;
    const int64_t rbase = m0 + wm * R;
    __nv_bfloat16 * dst = (__nv_bfloat16 *) p.dst;
#pragma unroll
    for (int j = 0; j < NT; j++) {
        const int tk0 = wn * 8 * NT + j * 8;
        if (tk0 >= n_tok) {
            break;
        }
#pragma unroll
        for (int i = 0; i < MO; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = i * 16 + g + (e / 2) * 8, tl = t * 2 + e % 2, tk = tk0 + tl;
                float v;
                if (GLU) {
                    // As a4_epilogue's: ggml-cuda's silu, then its mul.
                    const float gate = acc[i][j][e] * sc * x_dec[tk];
                    const float up = acc[i + MI / 2][j][e] * sc2 * x_dec[tk];
                    v = gate / (1.0f + expf(-gate)) * up;
                } else {
                    v = acc[i][j][e] * sc * x_dec[tk];
                }
                stage[tl * LDS + r] = __float2bfloat16_rn(v);
            }
        __syncwarp();
        if (lane < 8 * Q) {
            const int tl = lane / Q, c = lane % Q, tk = tk0 + tl;
            if (tk < n_tok) {
                *(uint4 *) (dst + d_off[tk] + rbase + c * 8) = *(const uint4 *) (stage + tl * LDS + c * 8);
            }
        }
        __syncwarp();
    }
}
#endif

template <int NT, int KB, int ST, bool GLU, bool PF, bool STG>
__global__ void __launch_bounds__(a4a::threads<KB>(), 1)
    nvfp4_a4_grouped_stat(const legion_nvfp4_a4 p, const __grid_constant__ a4a::Maps maps) {
#ifdef LEGION_FP4_MMA
    using namespace a4a;
    using namespace legion_tma;
    using G = Geo<NT, KB, ST, GLU, STG>;
    constexpr bool TMAW = tma_w<KB>();
    constexpr int NP = threads<KB>() - WARPS * 32;  // the producer's threads
    static_assert(TMAW || KB % 2 == 0, "8-byte weight copies");
    constexpr int BN = G::BN, LDW = G::LDW, STAGE = G::STAGE, XR = BN / 32;
    constexpr int BM_OUT = GLU ? BM / 2 : BM;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    // The static arrays come first, so the dynamic base is not 128-aligned whatever its
    // declaration says (the empty asm hides the declared alignment).
    uint32_t base = saddr(smem_raw);
    asm volatile("" : "+r"(base));
    unsigned char * smem = smem_raw + ((128 - (base & 127)) & 127);
    const int64_t nblk = p.k / 64, steps = nblk / KB, row_b = p.k / 2;
    unsigned char * codes = smem + ST * STAGE;
    uint32_t * scw = (uint32_t *) (codes + BN * row_b);
    __nv_bfloat16 * ostage = (__nv_bfloat16 *) ((unsigned char *) scw + BN * nblk * 4);
    __shared__ uint64_t full[ST], empty[ST], meta_full[2], meta_empty[2];
    __shared__ float x_dec[2][BN];
    __shared__ int64_t d_off[2][BN];
    __shared__ int32_t x_rows[2][BN];
    __shared__ int32_t info[2][2];  // expert (-1: no more tiles), tokens
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;

    if (threadIdx.x == 0) {
        prefetch_map(&maps.w);
        if (GLU) {
            prefetch_map(&maps.w2);
        }
#pragma unroll
        for (int s = 0; s < ST; s++) {
            bar_init(full + s, TMAW ? 1 : NP);
            bar_init(empty + s, WARPS);
        }
        for (int s = 0; s < 2; s++) {
            bar_init(meta_full + s, 1);
            bar_init(meta_empty + s, WARPS);
        }
        bar_init_fence();
    }
    __syncthreads();

    if (warp >= WARPS) {
        // The producer warp (warp 8; and, without TMA, the copy warps after it): token tile
        // after token tile, each one's row tiles' weight stages.
        const bool lead = warp == WARPS;
        const int pt = threadIdx.x - WARPS * 32;  // 0 .. NP - 1
        int64_t gstep = 0;
        const int64_t row_bytes = nblk * 36;
        auto prefetch_rows = [&](int e, int64_t m0) {
            for (int r = lane; r < BM; r += 32) {
                const uint8_t * wt = GLU && r >= BM / 2 ? p.w2 : p.w;
                const int64_t row = GLU ? m0 + r % (BM / 2) : m0 + r;
                if (row < p.m) {
                    const uint8_t * a = wt + (int64_t) e * p.w_e + row * p.w_ld;
                    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(a), "r"((uint32_t) row_bytes));
                }
            }
        };
        for (int it = 0;; it++) {
            const int64_t tl = blockIdx.x + (int64_t) it * gridDim.x;
            const int slot = it & 1;
            int e = -1;
            if (lead) {
                int first = 0, count = 0;
                const bool more = tl < p.tiles_n && find_tile(p.plan, p.n_expert, BN, (int) tl, lane, e, first, count);
                if (it >= 2) {
                    bar_wait(meta_empty + slot, (uint32_t) ((it >> 1) - 1) & 1);
                }
                if (!more) {
                    if (lane == 0) {
                        info[slot][0] = -1;
                        bar_arrive(meta_full + slot);
                    }
                    break;
                }
#pragma unroll
                for (int h = 0; h < XR; h++) {
                    const int i = lane + 32 * h;
                    if (i < count) {
                        const int q = p.plan[p.n_expert + 1 + first + i];  // token * n_used + slot
                        const int tk = q / p.n_used, sl = q % p.n_used;
                        const int xr = tk * p.n_x + (p.n_x == 1 ? 0 : sl);
                        x_rows[slot][i] = xr;
                        x_dec[slot][i] = p.pw ? p.xd[xr] * p.pw[q] : p.xd[xr];
                        d_off[slot][i] = (int64_t) q * p.m;
                    } else {
                        x_rows[slot][i] = -1;
                        x_dec[slot][i] = 0.0f;
                        d_off[slot][i] = 0;
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    info[slot][0] = e;
                    info[slot][1] = count;
                    bar_arrive(meta_full + slot);  // releases the writes above
                }
            } else {
                // A copy warp: the lead's token tile.
                bar_wait(meta_full + slot, (uint32_t) (it >> 1) & 1);
                e = info[slot][0];
                if (e < 0) {
                    break;
                }
            }
            if (PF && lead) {
                prefetch_rows(e, 0);
            }
            const uint8_t * we = p.w + (int64_t) e * p.w_e;
            const uint8_t * we2 = GLU ? p.w2 + (int64_t) e * p.w_e : we;
            for (int rt = 0; rt < p.tiles_m; rt++) {
                const int64_t m0 = (int64_t) rt * BM_OUT;
                if (PF && lead && rt + 1 < p.tiles_m) {
                    prefetch_rows(e, m0 + BM_OUT);
                }
                const int row0 = (int) ((int64_t) e * p.m + m0);  // in the maps' rows of all experts
                for (int64_t step = 0; step < steps; step++, gstep++) {
                    const int stage = (int) (gstep % ST);
                    if (gstep >= ST) {
                        bar_wait(empty + stage, (uint32_t) (gstep / ST - 1) & 1);
                    }
                    unsigned char * s = smem + stage * STAGE;
                    if (TMAW) {
                        if (lane == 0) {
                            // The MMA warps' reads of the stage (generic proxy) before the copies' writes.
                            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                            bar_expect_tx(full + stage, (uint32_t) STAGE);
                            tma_2d(s, &maps.w, (int) (step * KB * 36), row0, full + stage);
                            if (GLU) {
                                tma_2d(s + BM / 2 * LDW, &maps.w2, (int) (step * KB * 36), row0, full + stage);
                            }
                        }
                        __syncwarp();
                    } else {
                        // 8-byte cp.async of the rows' KB blocks as stored (rows past m zero-filled),
                        // each thread's completing on the stage's barrier.
                        constexpr int PER = KB * 36 / 8;
                        for (int c = pt; c < BM * PER; c += NP) {
                            const int r = c / PER, wd = c % PER;
                            const int64_t row = GLU ? m0 + r % (BM / 2) : m0 + r;
                            const uint8_t * wt = GLU && r >= BM / 2 ? we2 : we;
                            const bool ok = row < p.m;
                            cp_async8(s + r * LDW + wd * 8, ok ? wt + row * p.w_ld + step * (KB * 36) + wd * 8 : p.w, ok);
                        }
                        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(saddr(full + stage))
                                     : "memory");
                    }
                }
            }
        }
        return;
    }

    // The MMA warps: 4 over the weight rows x 2 over the tokens.
    const int g = lane / 4, t = lane % 4, wm = warp / WN, wn = warp % WN;
    auto a_base = [&](int i) { return GLU ? i * (BM / 2) + wm * 16 : wm * 16 * MI + i * 16; };
    const int b_tok = wn * 8 * NT + lane / 16 * 8 + lane % 8, b_half = (lane / 8) % 2;
    const int sb_tok = wn * 8 * NT + g;
    const uint32_t codes_s = saddr(codes);
    struct Frag {
        uint32_t a[MI][4], b[NT][2], sa[MI], sb[NT];
    };
    int n_tok = 0;
    auto live = [&](int j) { return wn * 8 * NT + j * 8 < n_tok; };
    // Block `blk` of the stage `st`'s weights and block `gb` of k of the resident activations.
    auto fragments = [&](const unsigned char * st, int blk, int64_t gb, Frag & f) {
#pragma unroll
        for (int i = 0; i < MI; i++) {
            const unsigned char * r = st + (a_base(i) + g) * LDW + blk * 36 + 4 + t * 4;
            f.a[i][0] = *(const uint32_t *) r;
            f.a[i][1] = *(const uint32_t *) (r + 8 * LDW);
            f.a[i][2] = *(const uint32_t *) (r + 16);
            f.a[i][3] = *(const uint32_t *) (r + 8 * LDW + 16);
            f.sa[i] = *(const uint32_t *) (st + (a_base(i) + g + (t % 2) * 8) * LDW + blk * 36);
        }
#pragma unroll
        for (int jj = 0; jj < NT / 2; jj++) {
            if (!live(2 * jj)) {
                break;
            }
            const int tok = b_tok + jj * 16;
            const uint32_t addr = codes_s + (uint32_t) (tok * row_b) + (uint32_t) ((((int) gb * 2 + b_half) ^ (tok & 7)) * 16);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(f.b[2 * jj][0]), "=r"(f.b[2 * jj][1]), "=r"(f.b[2 * jj + 1][0]), "=r"(f.b[2 * jj + 1][1])
                         : "r"(addr));
        }
#pragma unroll
        for (int j = 0; j < NT; j++) {
            if (live(j)) {
                f.sb[j] = scw[gb * BN + sb_tok + j * 8];
            }
        }
    };

    const int64_t chunks = row_b / 16;  // 16-byte code pieces a token (a multiple of 8)
    int64_t gstep = 0;
    for (int it = 0;; it++) {
        const int slot = it & 1;
        bar_wait(meta_full + slot, (uint32_t) (it >> 1) & 1);
        const int e = info[slot][0];
        if (e < 0) {
            break;
        }
        n_tok = info[slot][1];
        const float sc = p.scale ? p.scale[e] : 1.0f;
        const float sc2 = GLU && p.scale2 ? p.scale2[e] : 1.0f;
        // The token tile's activations, whole: after every MMA warp is done with the last one's.
        asm volatile("bar.sync 1, %0;\n" ::"n"(WARPS * 32) : "memory");
        for (int64_t c = threadIdx.x; c < BN * chunks; c += WARPS * 32) {
            const int i = (int) (c / chunks), ch = (int) (c % chunks);
            const int xr = x_rows[slot][i];
            const bool ok = xr >= 0;
            cp_async16(codes + (int64_t) i * row_b + ((ch ^ (i & 7)) * 16), ok ? p.xq + (int64_t) xr * p.xq_ld + ch * 16 : p.xq,
                       ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        for (int64_t c = threadIdx.x; c < BN * (nblk / 4); c += WARPS * 32) {
            const int i = (int) (c % BN), q = (int) (c / BN);
            const int xr = x_rows[slot][i];
            uint4 v = make_uint4(0, 0, 0, 0);
            if (xr >= 0) {
                v = *(const uint4 *) (p.xs + (int64_t) xr * p.xs_ld + q * 16);
            }
            scw[(q * 4 + 0) * BN + i] = v.x;
            scw[(q * 4 + 1) * BN + i] = v.y;
            scw[(q * 4 + 2) * BN + i] = v.z;
            scw[(q * 4 + 3) * BN + i] = v.w;
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        asm volatile("bar.sync 1, %0;\n" ::"n"(WARPS * 32) : "memory");

        for (int rt = 0; rt < p.tiles_m; rt++) {
            const int64_t m0 = (int64_t) rt * BM_OUT;
            float acc[MI][NT][4];
#pragma unroll
            for (int i = 0; i < MI; i++)
#pragma unroll
                for (int j = 0; j < NT; j++)
#pragma unroll
                    for (int v = 0; v < 4; v++) acc[i][j][v] = 0.0f;
            for (int64_t step = 0; step < steps; step++, gstep++) {
                const int stage = (int) (gstep % ST);
                bar_wait(full + stage, (uint32_t) (gstep / ST) & 1);
                const unsigned char * st = smem + stage * STAGE;
                if (live(0)) {
                    Frag f[2];
                    fragments(st, 0, step * KB, f[0]);
#pragma unroll
                    for (int b = 0; b < KB; b++) {
                        if (b + 1 < KB) {
                            fragments(st, b + 1, step * KB + b + 1, f[(b + 1) % 2]);
                        }
                        const Frag & c = f[b % 2];
#pragma unroll
                        for (int i = 0; i < MI; i++)
#pragma unroll
                            for (int j = 0; j < NT; j++) {
                                if (live(j)) {
                                    mma_fp4(acc[i][j], c.a[i], c.b[j][0], c.b[j][1], c.sa[i], c.sb[j]);
                                }
                            }
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    bar_arrive(empty + stage);
                }
            }
            if (STG) {
                a4a_epilogue_b16<MI, NT, GLU>(p, acc, m0, n_tok, x_dec[slot], d_off[slot], sc, sc2, wm, wn, lane,
                                              ostage + warp * 8 * (G::R + 8));
            } else {
                a4_epilogue<MI, NT, true, GLU, false>(p, acc, m0, 0, n_tok, x_dec[slot], d_off[slot], sc, sc2, wm, wn,
                                                      g, t);
            }
        }
        __syncwarp();
        if (lane == 0) {
            bar_arrive(meta_empty + slot);
        }
    }
    // The plan's skipped pairs (ids of -1; nvfp4_a4_gemm's CTAs past the last tile): zeros, the
    // pairs split over the CTAs, unless nothing reads them (#1176).
    const int routed = p.plan[p.n_expert];
    const int skipped = (int) p.n - routed;
    if (skipped > 0 && !p.unread_skips) {
        for (int j = blockIdx.x; j < skipped; j += gridDim.x) {
            const int64_t off = (int64_t) p.plan[p.n_expert + 1 + routed + j] * p.m;
            for (int64_t r = threadIdx.x; r < p.m; r += WARPS * 32) {
                if (p.act == 0) {
                    ((float *) p.dst)[off + r] = 0.0f;
                } else {
                    ((__nv_bfloat16 *) p.dst)[off + r] = __float2bfloat16_rn(0.0f);
                }
            }
        }
    }
#else
    __trap();  // launched only where nvfp4_a4_probe answers 1
#endif
}

// nvfp4_a4_grouped_stat for a grouped GEMM (SwiGLU or plain) with k % 256 == 0, 16-byte
// aligned weight rows, experts stored back to back (w_e == m * w_ld) and its shared memory
// within the 99 KiB a CTA may have; -1 otherwise or when a tensor map cannot be made (nothing
// launched). STG only for BF16 outputs (act 2) of whole row tiles (m % 64 or 128 == 0); a
// launch that asks for it otherwise takes the plain epilogue. One CTA per SM (or per token tile
// when there are fewer).
template <int NT, int KB, int ST, bool PF, bool STG> int grouped_stat(const legion_nvfp4_a4 & p0, cudaStream_t st) {
    legion_nvfp4_a4 p = p0;
    const uint64_t bases = (uint64_t) (uintptr_t) p.w | (uint64_t) (uintptr_t) p.w2 | (uint64_t) p.w_ld;
    if (!p.plan || p.k % 256 != 0 || bases % 16 != 0 || p.w_e != p.m * p.w_ld || p.m <= 0 || p.n_expert <= 0 ||
        p.m * p.n_expert > INT32_MAX || p.k / 2 > p.xq_ld || p.k / 16 > p.xs_ld || p.xs_ld % 16 != 0 ||
        p.xq_ld % 16 != 0 || ((uintptr_t) p.xs & 15) != 0 || p.n * p.n_x > INT32_MAX) {
        return -1;
    }
    const bool glu = p.w2 != nullptr;
    const int bm_out = glu ? a4a::BM / 2 : a4a::BM;
    const int64_t smem = glu ? a4a::Geo<NT, KB, ST, true, STG>::smem(p.k) : a4a::Geo<NT, KB, ST, false, STG>::smem(p.k);
    if (smem + 3 * 1024 > 99 * 1024) {
        return -1;  // + the static arrays
    }
    a4a::Maps maps;
    const int64_t row_bytes = p.k / 64 * 36;
    const int64_t all = p.m * p.n_expert;
    const int rows = glu ? a4a::BM / 2 : a4a::BM;
    if (!a4_tma_map(&maps.w, p.w, row_bytes, all, p.w_ld, a4a::ldw<KB>(), rows, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        (glu && !a4_tma_map(&maps.w2, p.w2, row_bytes, all, p.w_ld, a4a::ldw<KB>(), rows, CU_TENSOR_MAP_SWIZZLE_NONE))) {
        return -1;
    }
    if (!glu) {
        maps.w2 = maps.w;
    }
    static int sms = 0;
    if (sms <= 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
            cudaGetLastError();
            sms = 0;
            return -1;
        }
    }
    // Token tiles of 16 * NT pairs: the full ones, at most one partial one per expert, and a spare.
    constexpr int BN = 16 * NT;
    p.tiles_m = (int32_t) ((p.m + bm_out - 1) / bm_out);
    p.tiles_n = (int32_t) (p.n / BN + (p.n < p.n_expert ? p.n : p.n_expert) + 1);
    const unsigned grid = (unsigned) (p.tiles_n < sms ? p.tiles_n : sms);
    const bool stg = STG && p.act == 2 && p.m % bm_out == 0 && p.m % 8 == 0 && ((uintptr_t) p.dst & 15) == 0;
    auto go = [&](auto kernel) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
        kernel<<<grid, a4a::threads<KB>(), (size_t) smem, st>>>(p, maps);
    };
    if (glu) {
        stg ? go(nvfp4_a4_grouped_stat<NT, KB, ST, true, PF, STG>) : go(nvfp4_a4_grouped_stat<NT, KB, ST, true, PF, false>);
    } else {
        stg ? go(nvfp4_a4_grouped_stat<NT, KB, ST, false, PF, STG>)
            : go(nvfp4_a4_grouped_stat<NT, KB, ST, false, PF, false>);
    }
    return status();
}

// The stationary tile picked for LEGION_NVFP4_A4_STAT | 4: the SwiGLU 2 stages of 2 blocks (its
// 64 tokens' activations take 72 KiB at k 2048), the plain GEMM 3 stages of 4 blocks; whole-row
// L2 prefetches one row tile ahead, staged BF16 stores. Bits 12-14 of nt (the bench): 0x1000
// no prefetch, 0x2000 the plain epilogue, 0x4000 the plain GEMM's 128-token tile.
int grouped_stat_pick(const legion_nvfp4_a4 & p, int nt, cudaStream_t st) {
    const bool pf = !(nt & 0x1000), stg = !(nt & 0x2000), wide = (nt & 0x4000) != 0;
    if (p.w2) {
        if (wide) {
            return -1;
        }
        if (pf) {
            return stg ? grouped_stat<4, 2, 2, true, true>(p, st) : grouped_stat<4, 2, 2, true, false>(p, st);
        }
        return stg ? grouped_stat<4, 2, 2, false, true>(p, st) : grouped_stat<4, 2, 2, false, false>(p, st);
    }
    if (wide) {
        return stg ? grouped_stat<8, 4, 3, true, true>(p, st) : grouped_stat<8, 4, 3, true, false>(p, st);
    }
    if (pf) {
        return stg ? grouped_stat<4, 4, 3, true, true>(p, st) : grouped_stat<4, 4, 3, true, false>(p, st);
    }
    return stg ? grouped_stat<4, 4, 3, false, true>(p, st) : grouped_stat<4, 4, 3, false, false>(p, st);
}
