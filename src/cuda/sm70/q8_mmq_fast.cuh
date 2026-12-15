// q8_mmq.cu, sm_70 (V100): the op's streaming Q8_0 matmul (`fast` in sm80/q8_mmq_fast.cuh) for
// tiles of 8 or 16 columns (MTP verify steps of 9-16 tokens, #1210) on dp4a, with ggml's MMQ
// bits on a V100.
//
// Not a standalone header: sm80/q8_mmq_fast.cuh includes it (inside q8_mmq.cu's anonymous
// namespace) after `FastPair`, and its `fast` kernel calls `fast70` where __CUDA_ARCH__ is 7.x. The
// quantization (`fquant`), the K slot order, the grid, the stream-k pieces and the fixup are
// the sm_80 kernel's; only the products differ.
//
// The bits. On a V100 ggml's MMQ for Q8_0 runs the same config as on Ampere (mmq.cuh picks
// mmq-config-ampere for cc >= 7.0) without the int8 MMA: the tile is loaded in the dp4a layout
// and ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a (mmq-vec-dot.cuh) adds, for every output and every
// Q8_0 block of K in order, vec_dot_q8_0_q8_1_impl<float, 8> (vecdotq.cuh):
// `sum += dA*dB * ((float) C)`, C the block's exact integer dot product (8 dp4a), dA the
// weight's scale (F16 -> F32) and dB the activation's. Same products, same sums, same split
// points and fixup order as ggml's: ggml's bits (`legion q8-mmq-check` on the V100).
//
// Layout: a warp has 16 rows of the tile; lane l takes row l % 16 and half l / 16 of the J
// columns, all 8 K slots of every block (8 dp4a per output and block: C whole in one lane, no
// exchange between lanes). The weights are staged in shared memory as in the sm_80 kernel
// (16-byte loads, here through registers: no cp.async on sm_70), one K stage of 8 blocks ahead;
// the two halves of a warp read the same row words (a broadcast).

template <int J, int NW>
__device__ __forceinline__ void fast70(const legion_q8_fast & p) {
    constexpr int JH      = J / 2;  // columns of a half warp
    constexpr int RB      = NW * 16;
    constexpr int S       = 128 / RB;
    constexpr int ROW     = FAST_SB * 17 / 2; // words of a row's stage (FAST_SB blocks)
    constexpr int STAGE   = RB * ROW;         // words of a stage
    constexpr int CHUNKS  = ROW / 4;          // 16-byte loads of a row's stage
    constexpr int THREADS = NW * 32;
    constexpr int PER     = (RB * CHUNKS + THREADS - 1) / THREADS;  // loads per thread a stage
    static_assert(ROW % 4 == 0 && ROW % 32 == 4, "16-byte loads; rows 4 banks apart");
    static_assert(J % 8 == 0 && 128 % RB == 0, "tile shape");

    extern __shared__ __align__(16) int fsm[];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, rl = lane % 16, h = lane / 16;
    const int b = blockIdx.x, sub = blockIdx.y;
    const int bpt = p.k / 32;
    const int64_t total = (int64_t) p.ntiles * bpt;
    const int kbc0 = kstart(b,     p.ctas, total, bpt, 8);
    const int kbc1 = kstart(b + 1, p.ctas, total, bpt, 8);

    for (int t = kbc0 / bpt; kbc0 < kbc1 && t * bpt < kbc1; t++) {
        const int t0 = t * bpt;
        const int s  = max(kbc0, t0) - t0;
        const int e  = min(kbc1, t0 + bpt) - t0;
        const int jt = t % p.ntx, it = t / p.ntx;
        const int col0  = jt * J;
        const int rbase = it * 128 + sub * RB + warp * 16;
        const int nst = (e - s) / FAST_SB;
        const int row0 = it * 128 + sub * RB;  // the CTA's first row

        // Stage st's weights (blocks s + FAST_SB st .. of the CTA's RB rows) into registers,
        // then into ring slot st % 2.
        uint4 pre[PER];
        auto load = [&](const int st) {
            const int kb0 = s + st * FAST_SB;
#pragma unroll
            for (int u = 0; u < PER; u++) {
                const int c = tid + u * THREADS;
                if (c < RB * CHUNKS) {
                    const int r = c / CHUNKS, ch = c % CHUNKS;
                    const int gr = min(row0 + r, p.rows - 1);
                    pre[u] = __ldg(reinterpret_cast<const uint4 *>(
                        p.w + ((int64_t) gr * p.w_ld + kb0) * 34 + ch * 16));
                }
            }
        };
        auto store = [&](const int st) {
            int * dw = fsm + (st % 2) * STAGE;
#pragma unroll
            for (int u = 0; u < PER; u++) {
                const int c = tid + u * THREADS;
                if (c < RB * CHUNKS) {
                    const int r = c / CHUNKS, ch = c % CHUNKS;
                    *reinterpret_cast<uint4 *>(dw + r * ROW + ch * 4) = pre[u];
                }
            }
        };

        float acc[JH];
#pragma unroll
        for (int c = 0; c < JH; c++) {
            acc[c] = 0.0f;
        }

        if (nst > 0) {
            load(0);
            store(0);
        }
        __syncthreads();
        for (int st = 0; st < nst; st++) {
            if (st + 1 < nst) {
                load(st + 1);
            }
            const uint32_t * sw = (const uint32_t *) (fsm + (st % 2) * STAGE + (warp * 16 + rl) * ROW);
            const int kb0 = s + st * FAST_SB;
#pragma unroll
            for (int bl = 0; bl < FAST_SB; bl++) {
                // The row's 8 K slots of block kb0 + bl, in fquant's word order (slots 0, 4, 1,
                // 5, 2, 6, 3, 7), and its scale.
                const uint32_t * pw = sw + (bl / 2) * 17;
                int a[8];
                float da;
                if (bl % 2 == 0) {
                    a[0] = pw[1]; a[1] = pw[5]; a[2] = pw[2]; a[3] = pw[6];
                    a[4] = pw[3]; a[5] = pw[7]; a[6] = pw[4];
                    const uint32_t w0 = pw[0], w8 = pw[8];
                    a[7] = __byte_perm(w0, w8, 0x5432);
                    da = __half2float(__ushort_as_half((unsigned short) (w0 & 0xFFFF)));
                } else {
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        a[2 * u]     = pw[9 + u];
                        a[2 * u + 1] = pw[13 + u];
                    }
                    da = __half2float(__ushort_as_half((unsigned short) (pw[8] >> 16)));
                }
                const int64_t at = (int64_t) (kb0 + bl) * p.n_pad + col0 + h * JH;
                const int4  * bq = reinterpret_cast<const int4 *>(p.yq + at * 8);
                const float * bd = p.yd + at;
#pragma unroll
                for (int c = 0; c < JH; c++) {
                    const int4 v0 = __ldg(bq + 2 * c), v1 = __ldg(bq + 2 * c + 1);
                    int C = __dp4a(a[0], v0.x, 0);
                    C = __dp4a(a[1], v0.y, C);
                    C = __dp4a(a[2], v0.z, C);
                    C = __dp4a(a[3], v0.w, C);
                    C = __dp4a(a[4], v1.x, C);
                    C = __dp4a(a[5], v1.y, C);
                    C = __dp4a(a[6], v1.z, C);
                    C = __dp4a(a[7], v1.w, C);
                    // ggml's `sum += d8_0*d8_1 * ((float) sumi)`.
                    acc[c] += da * __ldg(bd + c) * ((float) C);
                }
            }
            if (st + 1 < nst) {
                store(st + 1);  // slot (st + 1) % 2 was last read in stage st - 1
            }
            __syncthreads();
        }

        // The piece: the tile's end in dst (as ggml's non-fixup write back), else this CTA's
        // partial sum in part[b] (ggml's tmp_fixup), [J][128].
        const bool last = e == bpt;
        float * pb = p.part + (int64_t) b * (J * 128);
        const int i = rbase + rl;
#pragma unroll
        for (int c = 0; c < JH; c++) {
            const int j = col0 + h * JH + c;
            if (last) {
                if (i < p.rows && j < p.n) {
                    p.dst[(int64_t) j * p.rows + i] = acc[c];
                }
            } else {
                pb[(j - col0) * 128 + (i - it * 128)] = acc[c];
            }
        }
        if ((s == 0 && last) || p.sep) {
            continue;  // a whole tile, or the pieces are left for `split_fixup`
        }

        // A split tile: count this piece (per row slice); the CTA that counts last adds the
        // pieces up in ggml's fixup order (as the sm_80 kernel).
        int * list = fsm;
        __threadfence();
        if (tid == 0) {
            list[1] = 0;
            list[2] = p.ctas;
            list[3] = -1;
        }
        __syncthreads();
        int held = 0;  // bit r: CTA tid + r THREADS holds a piece
        for (int r = 0; r * THREADS < p.ctas; r++) {
            const int bb = tid + r * THREADS;
            if (bb < p.ctas) {
                const int ks = kstart(bb,     p.ctas, total, bpt, 8);
                const int ke = kstart(bb + 1, p.ctas, total, bpt, 8);
                if (ks < ke && ke > t0 && ks < t0 + bpt) {
                    held |= 1 << r;
                    atomicAdd(&list[1], 1);
                    atomicMin(&list[2], bb);
                    atomicMax(&list[3], bb);
                }
            }
        }
        __syncthreads();
        const int bf = list[2], be = list[3], m = list[1] - 1;
        for (int r = 0; r * THREADS < p.ctas; r++) {
            const int bb = tid + r * THREADS;
            if (bb >= bf && bb < be) {
                list[4 + (be - 1 - bb)] = (held >> r) & 1 ? bb : -1;
            }
        }
        if (tid == 0) {
            list[0] = atomicAdd(&p.cnt[t * S + sub], 1) == m ? 1 : 0;
        }
        __syncthreads();
        if (list[0]) {
            __threadfence();
            fixup_add<J, RB, THREADS>(p.part, list + 4, be - bf, p.dst, p.rows, p.n, it, jt, sub * RB);
        }
        __syncthreads();  // the list read before the next tile's stages overwrite it
    }
}
