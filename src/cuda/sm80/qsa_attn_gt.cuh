// qsa_attn.cu, the GB10 prompt kernel with the query heads as the MMA's N (attn_gt_kernel,
// #1392): attn_gw_kernel's values, bit for bit, from half its tensor-core work at up to 8 query
// heads per kv head (Qwen4-35B-A3B: 16 heads over 2 kv heads).
//
// Not a standalone header: qsa_attn.cu includes it inside its anonymous namespace, after
// sm80/qsa_attn_gb10.cuh (ld_issue, ldmatrix_x4, cp_async16_l1, the QN helpers).
//
// attn_mma_kernel's layout puts a kv head's G query heads in the m16n8k16 MMA's 16 rows (M), so
// at G = 8 half of every q.k and p.v product is padding. This kernel puts them in its 8 columns
// (N) instead, the layout of Basalt's union_attn_kernel (jesdga95/basalt,
// src/models/qwen4exp/kernels/qsa_prompt_union_tile.cuh, MIT, Copyright (c) 2026 Jesús Gulfo;
// itself adapted from NInfer, Apache-2.0): q.k as K (16 cells) x q (8 heads), p.v as V^T
// (16 dims) x p (8 heads). Each output value is the same dot product over the same 16 values
// (products are exact in F32), chained the same way (a score's 16-dim step: hi then lo from a
// zero fragment, added to the F32 total; a chunk's p.v: 2 key steps, hi then lo each, from a
// zero fragment), and the online softmax is attn_gw_kernel's code over the same 32-cell
// chunks, so the output bits are attn_mma_kernel's. Basalt's tiles of 8 queries walking the
// union of their selections are not taken: a token's chunks are 32 of its own keys, and the
// softmax rescales at their boundaries, so another walk would move the bits.
//
// With M = 16 cells (or dims) the CTA's 4 warps split by role, as a producer and a consumer:
// - warps 0, 1 (scores): K rows 16w..16w+15 of a chunk over every dim (each warp copies its own
//   rows, the next chunk's right after its products), the softmax (threads 0-63, row = head,
//   attn_gw_kernel's code), p's hi and lo halves and alpha into one of two buffers;
// - warps 2, 3 (p.v): V dims [128 (w - 2), 128 (w - 1)) of every row (their own copies), the
//   chunk's p.v from a buffer, the running output in registers.
// The score warps run up to one chunk ahead (named barriers: FULL when a buffer is written,
// EMPTY when it is read), so one chunk's q.k overlaps the previous chunk's p.v.

constexpr int GT_H = 8;          // query heads per kv head: the MMA's N
constexpr int GT_BAR_S = 1;      // the score warps' barrier (64 threads)
constexpr int GT_BAR_FULL = 2;   // + buffer: p, alpha written (score warps arrive)
constexpr int GT_BAR_EMPTY = 4;  // + buffer: p, alpha read (p.v warps arrive)

// ST: K and V buffers (stages) per warp. 1: ~39 KB at HD 256, two CTAs per SM, each warp's next
// copy issued right after its products of the last; 2: ~73 KB, one CTA per SM, the copies two
// chunks ahead.
template <int HD, int ST>
struct GtSmem {
    static constexpr int R = HD + 8;    // halves per K / V row (conflict-free ldmatrix rows)
    static constexpr int PR = MCH + 8;  // halves per p row
    __half k[ST][MCH][R];
    __half v[ST][MCH][R];
    __half ph[2][GT_H][PR];
    __half pl[2][GT_H][PR];
    float s[ROWS][MCH + 4];  // two buffers of GT_H score rows (QN: its tables first)
    float qmax[THREADS / 32];
    float alpha[2][GT_H];
    float lsum[GT_H];
    float mrow[GT_H];
};

constexpr int GT_U = 4;  // score K steps whose MMAs are issued together

// mma16816 as an ordinary (non-volatile) asm: the compiler may schedule it among the others.
// Each call's result is the same MMA's; the order of the calls that feed one fragment is the
// program's (each reads the fragment the one before wrote).
__device__ __forceinline__ void gt_mma(float * c, const uint32_t * a, const uint32_t * b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    __trap();
#endif
}

__device__ __forceinline__ void gt_bar_sync(int id, int n) {
    asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

__device__ __forceinline__ void gt_bar_arrive(int id, int n) {
    asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory");
}

// QN and PASS: as attn_gw_kernel (its comments above): q's head norm and RoPE made here, each
// value as ggml-cuda makes it; one position pass of the selection, the running max, sum and
// unscaled output carried between passes exactly (pass_ml's rows 0-7, the output rows).
template <int HD, int ST, bool QN, bool PASS = false>
__global__ void __launch_bounds__(THREADS, ST == 1 ? 2 : 1) attn_gt_kernel(legion_qsa_attn p) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    GtSmem<HD, ST> & S = *reinterpret_cast<GtSmem<HD, ST> *>(smem_raw);
    static_assert(ST == 1 || ST == 2, "one or two stages");
    constexpr int NW = THREADS / 32;       // warps
    constexpr int PIECES = HD * 2 / 16;    // 16-byte pieces per K or V row
    constexpr int KR = MCH / 2;            // K rows (score cells) per score warp
    constexpr int DW = HD / 2;             // p.v dims per p.v warp
    constexpr int VP = DW * 2 / 16;        // 16-byte pieces of a V row per p.v warp
    constexpr int KPL = KR * PIECES / 32;  // K pieces per lane
    constexpr int VPL = MCH * VP / 32;     // V pieces per lane
    constexpr int MT = DW / 16;            // p.v m-tiles per p.v warp
    constexpr int KS = HD / 16;            // score K steps
    static_assert(NW == 4 && MCH == 32 && KR == 16, "2 score warps of 16 cells, 2 p.v warps");
    static_assert(KR * PIECES % 32 == 0 && MCH * VP % 32 == 0, "copy layout");
    static_assert(2 * GT_H <= ROWS, "two score buffers in S.s");
    const int tok = blockIdx.x, kvh = blockIdx.y;
    const int G = p.n_head / p.n_head_kv;  // at most GT_H (the launcher's check)
    const int s = tok / p.n_tok, ti = tok % p.n_tok;
    const char * qb = (const char *) p.q + (size_t) s * p.q_nb3 + (size_t) ti * p.q_nb2 +
                      (size_t) kvh * G * p.q_nb1;
    float * out = p.dst + ((size_t) tok * p.n_head + (size_t) kvh * G) * HD;
    const int32_t * sel = p.sel + (size_t) tok * p.sel_row;
    const int n = sel[0];
    const int32_t * ids = sel + 1;
    const int32_t * table = p.table + (size_t) s * p.table_width;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const bool scorer = warp < 2;
    const int sw = warp & 1;  // K rows [KR sw, KR (sw + 1)) or V dims [DW sw, DW (sw + 1))

    // The selection's entries this launch runs: [c_begin, c_end), whole chunks of one pass
    // (attn_gw_kernel's rule).
    int c_begin = 0, c_end = n;
    [[maybe_unused]] bool resume = false, finish = true;
    [[maybe_unused]] const size_t item = (size_t) kvh * gridDim.x + tok;
    if constexpr (PASS) {
        const int nch = (n + MCH - 1) / MCH;
        auto first_at = [&](long long lo) {
            for (int c = 0; c < nch; c += 32) {
                const bool at = c + lane < nch && __ldg(ids + (size_t) (c + lane) * MCH) >= lo;
                const unsigned b = __ballot_sync(0xffffffffu, at);
                if (b != 0) {
                    return c + __ffs(b) - 1;
                }
            }
            return nch;
        };
        const long long lo = (long long) p.pass_k * p.pass_r;
        const int cb = p.pass_k == 0 ? 0 : first_at(lo);
        const int ce = first_at(lo + p.pass_r);
        if (cb == ce && !(n == 0 && p.pass_k == 0)) {
            return;
        }
        c_begin = cb * MCH;
        c_end = min(n, ce * MCH);
        resume = cb > 0;
        finish = ce == nch;
    }

    // Lane l: the position of row l of the chunk at c0 (-1 past the selection), its cell.
    auto pos_at = [&](int c0) { return c0 + lane < n ? ld_issue(ids + c0 + lane) : -1; };
    auto cell_of = [&](int pos) {
        return pos < 0 ? -1 : ld_issue(table + pos / BLK) * BLK + pos % BLK;
    };
    // A score warp's K rows / a p.v warp's V dims of the chunk whose cells `cell` holds (lane =
    // row) into stage `st`; cells past the selection are zeros. Through L1, as attn_gw_kernel's
    // GW_CA. One commit group per call (empty unless `live`), so a warp's chunk j is always its
    // group j.
    auto issue_k = [&](int cell, int st, bool live) {
        __syncwarp();
        if (live) {
#pragma unroll
            for (int i = 0; i < KPL; ++i) {
                const int q = lane + 32 * i, c = sw * KR + q / PIECES, pc = q % PIECES;
                const int cl = __shfl_sync(0xffffffffu, cell, c);
                const bool valid = cl >= 0;
                const long long r = valid ? (long long) cl * p.kv_row + (long long) kvh * HD : 0;
                cp_async16_l1(&S.k[st][c][pc * 8], reinterpret_cast<const uint4 *>(p.k + r) + pc,
                              valid);
            }
        }
        cp_async_commit();
    };
    auto issue_v = [&](int cell, int st, bool live) {
        __syncwarp();
        if (live) {
#pragma unroll
            for (int i = 0; i < VPL; ++i) {
                const int q = lane + 32 * i, c = q / VP, pc = sw * VP + q % VP;
                const int cl = __shfl_sync(0xffffffffu, cell, c);
                const bool valid = cl >= 0;
                const long long r = valid ? (long long) cl * p.kv_row + (long long) kvh * HD : 0;
                cp_async16_l1(&S.v[st][c][pc * 8], reinterpret_cast<const uint4 *>(p.v + r) + pc,
                              valid);
            }
        }
        cp_async_commit();
    };
    // The first ST chunks' cells (QN: V comes after the q tile), and the positions of chunk ST.
    int cell_0[ST];
#pragma unroll
    for (int j = 0; j < ST; ++j) {
        cell_0[j] = c_begin + j * MCH < c_end ? cell_of(pos_at(c_begin + j * MCH)) : -1;
    }
    auto issue_first = [&]() {
#pragma unroll
        for (int j = 0; j < ST; ++j) {
            const bool live = c_begin + j * MCH < c_end;
            if (scorer) {
                issue_k(cell_0[j], j, live);
            } else {
                issue_v(cell_0[j], j, live);
            }
        }
    };
    if (scorer || !QN) {
        issue_first();
    }
    int pos_n = pos_at(c_begin + ST * MCH);

    // q's largest |value| (and QN: the values themselves, into the tile in S.v), as
    // attn_gw_kernel.
    constexpr int QSEG = HD / 32;
    constexpr int QT = GtSmem<HD, ST>::R;
    [[maybe_unused]] float * const qn_seg = &S.s[0][0];
    [[maybe_unused]] float * const qn_scale = qn_seg + ROWS * QSEG;
    [[maybe_unused]] float * const qn_cs = qn_scale + ROWS;
    [[maybe_unused]] float * const qn_t = reinterpret_cast<float *>(&S.v[0][0][0]);
    float qm = 0.0f;
    if constexpr (QN) {
        static_assert(HD == 256, "ggml's rms_norm block of 256 threads: one column each");
        static_assert(ROWS * QSEG + ROWS + HD <= ROWS * (MCH + 4), "the tables fit in S.s");
        static_assert(ROWS == 4 * NW && QSEG == 2 * NW, "4 heads of 8 lanes per warp, 2 segments");
        static_assert(2 * THREADS == HD, "two columns per thread");
        static_assert(ROWS * QT * sizeof(float) <= sizeof(S.v[0]), "the q tile fits in V stage 0");
        if (t < p.qn_rot / 2) {
            float c, sn;
            qn_rope_cs(p, tok, t, c, sn);
            qn_cs[t] = c;
            qn_cs[HD / 2 + t] = sn;
        }
        float xa[ROWS], xb[ROWS];  // columns t and t + HD / 2
#pragma unroll
        for (int h = 0; h < ROWS; ++h) {
            const float * xr = (const float *) (qb + (size_t) h * p.q_nb1);
            xa[h] = h < G ? xr[t] : 0.0f;
            xb[h] = h < G ? xr[t + HD / 2] : 0.0f;
        }
#pragma unroll
        for (int h = 0; h < ROWS; ++h) {
            if (h < G) {
                qn_t[h * QT + t] = xa[h];
                qn_t[h * QT + t + HD / 2] = xb[h];
                float ta = 0.0f, tb = 0.0f;
                ta += xa[h] * xa[h];
                tb += xb[h] * xb[h];
                ta = qn_butterfly<32>(ta);
                tb = qn_butterfly<32>(tb);
                if (lane == 0) {
                    qn_seg[h * QSEG + warp] = ta;
                    qn_seg[h * QSEG + warp + NW] = tb;
                }
            }
        }
        __syncthreads();
        {
            const int h = warp * 4 + lane / 8;
            float v = h < G ? qn_seg[h * QSEG + lane % 8] : 0.0f;
            v = qn_butterfly<8>(v);
            if (lane % 8 == 0 && h < G) {
                const float mean = v / p.head_dim;
                qn_scale[h] = rsqrtf(mean + p.qn_eps);
            }
        }
        __syncthreads();
        qn_column<HD, ROWS, QT>(xa, G, p.qn_w, qn_scale, qn_cs, qn_t, p.qn_rot, t, qm);
        qn_column<HD, ROWS, QT>(xb, G, p.qn_w, qn_scale, qn_cs, qn_t, p.qn_rot, t + HD / 2, qm);
        __syncthreads();  // every raw value read: the tile takes the final ones
#pragma unroll
        for (int h = 0; h < ROWS; ++h) {
            if (h < G) {
                qn_t[h * QT + t] = xa[h];
                qn_t[h * QT + t + HD / 2] = xb[h];
            }
        }
    } else {
        for (int i = t; i < G * HD; i += THREADS) {
            qm = fmaxf(qm,
                       fabsf(*(const float *) (qb + (size_t) (i / HD) * p.q_nb1 + (i % HD) * 4)));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    }
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    if (t < GT_H) {
        if (PASS && resume) {
            S.mrow[t] = p.pass_ml[item * 2 * ROWS + t];
            S.lsum[t] = p.pass_ml[item * 2 * ROWS + ROWS + t];
        } else {
            S.mrow[t] = -INFINITY;
            S.lsum[t] = 0.0f;
        }
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);  // qm < 2^qe
    }
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(p.scale_log2, qe - 14);
    // The score warps' B fragments: head gid, dims 16 ks + 2 tig (+1) and + 8 (+9), each value
    // split as attn_gw_kernel splits it (hi = F16 of q times qup, lo = F16 of the rest).
    uint32_t qh[KS][2], ql[KS][2];
    if (scorer) {
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int h = gid, d = ks * 16 + 2 * tig + 8 * i;
                float x0, x1;
                if constexpr (QN) {
                    const float2 q2 = h < G ? *reinterpret_cast<const float2 *>(&qn_t[h * QT + d])
                                            : make_float2(0.0f, 0.0f);
                    x0 = h < G ? q2.x * qup : 0.0f;
                    x1 = h < G ? q2.y * qup : 0.0f;
                } else {
                    const float * qr = (const float *) (qb + (size_t) h * p.q_nb1) + d;
                    x0 = h < G ? qr[0] * qup : 0.0f;
                    x1 = h < G ? qr[1] * qup : 0.0f;
                }
                const __half h0 = __float2half_rn(x0), h1 = __float2half_rn(x1);
                const __half2 hi = __halves2half2(h0, h1);
                const __half2 lo = __halves2half2(__float2half_rn(x0 - __half2float(h0)),
                                                  __float2half_rn(x1 - __half2float(h1)));
                qh[ks][i] = *reinterpret_cast<const uint32_t *>(&hi);
                ql[ks][i] = *reinterpret_cast<const uint32_t *>(&lo);
            }
        }
    }
    if constexpr (QN) {
        __syncthreads();  // every fragment built: the scores may write S.s, V S.v
        if (!scorer) {
            issue_first();
        }
    }

    if (scorer) {
        int i = 0;
        for (int c0 = c_begin; c0 < c_end; c0 += MCH, ++i) {
            const int nh = min(MCH, n - c0);
            const int b = i & 1, st = ST == 1 ? 0 : b;
            // Chunk i + ST's cells (their loads land during the scores), and the positions of
            // the one after.
            const int cell_n = cell_of(pos_n);
            pos_n = pos_at(c0 + (ST + 1) * MCH);
            // This warp's K rows (group i; the next ST - 1 chunks' may be in flight).
            cp_async_wait<ST - 1>();
            __syncwarp();
            // scores: warp sw = cells KR sw .. KR sw + 15 (rows) x the 8 heads (columns)
            float(*sb)[MCH + 4] = &S.s[b * GT_H];
            {
                const int cb = sw * KR;
                float sc[4] = {0.f, 0.f, 0.f, 0.f};
                if (cb < nh) {
#pragma unroll
                    for (int ks = 0; ks < KS; ks += GT_U) {
                        // GT_U steps at a time: their hi products, then their lo ones (each
                        // step's chain stays hi then lo), then the adds in step order.
                        uint32_t a[GT_U][4];
                        float tg[GT_U][4];
#pragma unroll
                        for (int u = 0; u < GT_U; ++u) {
                            const int d = (ks + u) * 16 + 8 * (lane >> 4);
                            ldmatrix_x4(a[u], &S.k[st][cb + (lane & 15)][d]);
                            tg[u][0] = tg[u][1] = tg[u][2] = tg[u][3] = 0.0f;
                        }
#pragma unroll
                        for (int u = 0; u < GT_U; ++u) {
                            gt_mma(tg[u], a[u], qh[ks + u]);
                        }
#pragma unroll
                        for (int u = 0; u < GT_U; ++u) {
                            gt_mma(tg[u], a[u], ql[ks + u]);
                        }
#pragma unroll
                        for (int u = 0; u < GT_U; ++u) {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                sc[j] += tg[u][j];
                            }
                        }
                    }
                }
                const int c = cb + gid, h = 2 * tig;
                sb[h][c] = c < nh ? sc[0] * qdown : -INFINITY;
                sb[h + 1][c] = c < nh ? sc[1] * qdown : -INFINITY;
                sb[h][c + 8] = c + 8 < nh ? sc[2] * qdown : -INFINITY;
                sb[h + 1][c + 8] = c + 8 < nh ? sc[3] * qdown : -INFINITY;
            }
            // This warp's K rows of the stage are free: chunk i + ST's come in.
            issue_k(cell_n, st, c0 + ST * MCH < c_end);
            gt_bar_sync(GT_BAR_S, 64);
            // p buffer b read by the p.v warps (two chunks ago)
            gt_bar_sync(GT_BAR_EMPTY + b, THREADS);
            // online softmax: attn_gw_kernel's, rows 0-7 (threads 0-63)
            {
                constexpr int PER = MCH / 8;
                constexpr float VUP = 16384.0f;
                const int r = t >> 3, sub = t & 7;
                float x[PER], mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < PER; ++j) {
                    x[j] = sb[r][sub * PER + j];
                    mx = fmaxf(mx, x[j]);
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                }
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < PER; ++j) {
                    const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                    sum += e;
                    const float pu = e * VUP;
                    const __half hi = __float2half_rn(pu);
                    S.ph[b][r][sub * PER + j] = hi;
                    S.pl[b][r][sub * PER + j] = __float2half_rn(pu - __half2float(hi));
                }
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) {
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                __syncwarp();
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[b][r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            gt_bar_arrive(GT_BAR_FULL + b, THREADS);
        }
        // The p.v warps' last reads of both buffers (each EMPTY barrier as often as they
        // arrive at it).
        gt_bar_sync(GT_BAR_EMPTY + 0, THREADS);
        gt_bar_sync(GT_BAR_EMPTY + 1, THREADS);
        return;
    }

    // p.v warps: both buffers start free.
    gt_bar_arrive(GT_BAR_EMPTY + 0, THREADS);
    gt_bar_arrive(GT_BAR_EMPTY + 1, THREADS);
    constexpr float VDOWN = 1.0f / 16384.0f;
    float acc[MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.0f;
    }
    // acc[m][j]: dim DW sw + 16 m + gid + 8 (j / 2), head 2 tig + j % 2.
    auto acc_dim = [&](int m, int j) { return sw * DW + m * 16 + gid + 8 * (j / 2); };
    if constexpr (PASS) {
        // The earlier passes' unscaled output (the real heads).
        if (resume) {
#pragma unroll
            for (int m = 0; m < MT; ++m) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int h = 2 * tig + j % 2;
                    if (h < G) {
                        acc[m][j] = out[(size_t) h * HD + acc_dim(m, j)];
                    }
                }
            }
        }
    }
    {
        int i = 0;
        for (int c0 = c_begin; c0 < c_end; c0 += MCH, ++i) {
            const int b = i & 1, st = ST == 1 ? 0 : b;
            const int cell_n = cell_of(pos_n);
            pos_n = pos_at(c0 + (ST + 1) * MCH);
            // This warp's V dims of the chunk (group i), then its p and alpha.
            cp_async_wait<ST - 1>();
            __syncwarp();
            gt_bar_sync(GT_BAR_FULL + b, THREADS);
            // B fragments of p (keys x heads): x4 = keys 0-7, 8-15, 16-23, 24-31 of heads 0-7
            uint32_t pfh[4], pfl[4];
            ldmatrix_x4(pfh, &S.ph[b][lane & 7][8 * (lane >> 3)]);
            ldmatrix_x4(pfl, &S.pl[b][lane & 7][8 * (lane >> 3)]);
            const float a0 = S.alpha[b][2 * tig], a1 = S.alpha[b][2 * tig + 1];
            gt_bar_arrive(GT_BAR_EMPTY + b, THREADS);
            // p.v: each m-tile (16 dims x 8 heads) the chunk's two key steps, hi then lo, from a
            // zero fragment, as attn_gw_kernel's n-tiles; issued a step's hi products of every
            // m-tile, then their lo ones, so no MMA waits on the one before it
            const int vr = (lane & 7) + 8 * (lane >> 4), vc = 8 * ((lane >> 3) & 1);
            float tmp[MT][4];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                tmp[m][0] = tmp[m][1] = tmp[m][2] = tmp[m][3] = 0.0f;
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t a[MT][4];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    ldmatrix_x4_trans(a[m], &S.v[st][k * 16 + vr][sw * DW + m * 16 + vc]);
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    gt_mma(tmp[m], a[m], pfh + 2 * k);
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    gt_mma(tmp[m], a[m], pfl + 2 * k);
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m][0] = fmaf(acc[m][0], a0, tmp[m][0] * VDOWN);
                acc[m][1] = fmaf(acc[m][1], a1, tmp[m][1] * VDOWN);
                acc[m][2] = fmaf(acc[m][2], a0, tmp[m][2] * VDOWN);
                acc[m][3] = fmaf(acc[m][3], a1, tmp[m][3] * VDOWN);
            }
            // This warp's V dims of the stage are free: chunk i + ST's come in.
            issue_v(cell_n, st, c0 + ST * MCH < c_end);
        }
    }
    if constexpr (PASS) {
        if (!finish) {
            // The next pass's state: the max and sum after the last chunk's softmax (written
            // before its FULL arrive), the unscaled output.
            if (t - 64 < GT_H) {
                p.pass_ml[item * 2 * ROWS + (t - 64)] = S.mrow[t - 64];
                p.pass_ml[item * 2 * ROWS + ROWS + (t - 64)] = S.lsum[t - 64];
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int h = 2 * tig + j % 2;
                    if (h < G) {
                        out[(size_t) h * HD + acc_dim(m, j)] = acc[m][j];
                    }
                }
            }
            return;
        }
    }
    // The sums after the last chunk's softmax (written before its FULL arrive; with no chunk,
    // the setup's).
    const float l0 = S.lsum[2 * tig], l1 = S.lsum[2 * tig + 1];
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f, i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
    // Lanes of even gid write the pair (dim, dim + 1).
#pragma unroll
    for (int m = 0; m < MT; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[m][j] * (j % 2 ? i1 : i0);
            const float y = __shfl_xor_sync(0xffffffffu, x, 4);
            const int h = 2 * tig + j % 2, d = acc_dim(m, j);
            if (!(gid & 1) && h < G) {
                *reinterpret_cast<float2 *>(out + (size_t) h * HD + d) = make_float2(x, y);
            }
        }
    }
}
