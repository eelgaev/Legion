// qsa_attn.cu, `--qsa-attn-half union` (#1375, opt-in): the GB10 prompt kernel that walks the
// union of 8 neighbouring tokens' selections. Ported from the idea of Basalt's union_attn
// (jesdga95/basalt, MIT, Copyright (c) Jesus Gulfo): neighbouring tokens pick mostly the same
// pools, so a CTA of 8 tokens (one kv head) reads each K / V row of their union once and runs
// it through 64 query rows (8 tokens x 8 heads, four full m16 tiles), where attn_gw_kernel reads
// every token's rows itself for 16 rows of which G (8 on Qwen4-35B-A3B) are real. A token's
// rows see -inf for the union's keys it did not select, so its softmax is over its own
// selection, in the union's chunks of 32 (other chunk boundaries than the exact kernel's: the
// output moves at rounding level). q and p are one F16 value each (as --qsa-attn-half qp), the
// accumulators F32.
//
// Not a standalone header: qsa_attn.cu includes it inside its anonymous namespace after
// sm80/qsa_attn_gb10.cuh (ldmatrix wrappers, cp_async16_l1, ld_issue, qn_rope_cs).
//
// The union is merged in the kernel, a chunk at a time, two chunks ahead of the attention:
// warp w keeps a cursor into token w's selection (ascending positions) and its next 32 entries
// (a window). The next 32 positions of the union all lie in the windows (a value among them has
// fewer than 32 smaller ones in every list), so each window entry's rank among the windows'
// distinct values (binary searches in the 8 windows, and the first list holding a value counts
// it) says whether it is one of them and where; the owner writes the position's cell and the
// tokens holding it (a bit mask), and each cursor moves past the entries ranked below 32.
//
// Per chunk (three CTA barriers): its K and V were copied during the chunk before (two buffers
// each); the scores (warp w: m16 tile w / 2, keys 16 (w % 2) ..; with 4 tokens tile w / 4, keys
// 8 (w % 4) ..), the online softmax (4 threads a row, 8 with 4 tokens), then p.v (dims 128
// (w % 2) .., or 64 (w % 4) ..) into F32 accumulators rescaled first, as FlashAttention-2 does.
//
// PASS (#1375, after attn_gw_kernel's position passes, #1237): one pass of legion_qsa_attn's
// pass_r / pass_k. Each token's list is cut to its entries in [pass_k pass_r, (pass_k + 1)
// pass_r), so the CTA walks the union of the 8 tokens' picks in that range only and the pass's
// K / V reads stay in L2. A token whose list had entries before the pass takes its rows' running
// max and sum from pass_ml ([kv head * tokens + token][32]: max of head h at h, sum at 16 + h)
// and its unscaled accumulators from its rows of dst; a token with entries after the pass stores
// them back there instead of its output. Tokens with no entries in the pass leave their rows
// alone; a CTA with none ends at once. The union's chunks end at the pass boundaries (other
// chunk cuts than one pass: rounding level, as the union's chunks already are).

// UT: tokens per CTA (8, or 4 where neighbours share less: 32 query rows, half the MMAs of a
// key the group did not all pick), a warp each in the union walk.
constexpr int UNW = 8;                // warps
constexpr int UTHREADS = UNW * 32;    // 256
constexpr int URING = 3;              // union chunks in flight (attention c, copies c + 1, merge c + 2)

template <int HD, int UT>
struct UnionSmem {
    static constexpr int UROWS = UT * 8;  // query rows: token tt's head h is row 8 tt + h (G <= 8)
    static constexpr int R = HD + 8;    // halves per K / V / q row (conflict-free ldmatrix rows)
    static constexpr int PR = MCH + 8;  // halves per p row
    __half kv[2][2][MCH][R];            // [buffer][K, V][row][dim]
    __half p[UROWS][PR];
    float s[UROWS][MCH + 4];
    float alpha[UROWS];
    float lsum[UROWS];
    float mrow[UROWS];
    int win[UNW][MCH];     // token tt's next selection entries (INT_MAX past its count)
    unsigned owned[UNW];   // bit l: window entry l is the first list's copy of its value
    int cell[URING][MCH];  // a union chunk's cells (-1 past its count)
    int mask[URING][MCH];  // bit tt: token tt selected the position
    int count[URING];      // the chunk's positions (0: the union is done)
    float qmax[UNW];
    int state[UNW];        // PASS: bit 0 the token runs in this pass, 1 resumes, 2 finishes
};

template <int HD, bool QN, bool PASS = false, int UT = 8>
__global__ void __launch_bounds__(UTHREADS, 1) attn_union_kernel(legion_qsa_attn p) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    using Smem = UnionSmem<HD, UT>;
    constexpr int UROWS = Smem::UROWS;
    constexpr int WPT = UNW / (UROWS / 16);            // warps per m16 tile (2, or 4 at UT 4)
    constexpr int KPW = MCH / WPT;                     // a warp's score keys of a chunk
    constexpr int DPW = HD / WPT;                      // a warp's p.v dims
    constexpr int TPR = UTHREADS / UROWS;              // softmax threads a row (4 or 8)
    constexpr int CPR = MCH / TPR;                     // softmax cells a thread
    static_assert(UT == 8 || UT == 4, "8 or 4 tokens a CTA");
    Smem & S = *reinterpret_cast<Smem *>(smem_raw);
    constexpr int R = Smem::R;
    constexpr int PIECES = HD * 2 / 16;                // 16-byte pieces per K or V row
    constexpr int CPT = MCH * PIECES / UTHREADS;       // pieces of K (and of V) per thread
    constexpr int KS = HD / 16;                        // score K steps
    constexpr int NTV = DPW / 8;                       // p.v n-tiles per warp
    constexpr int QPL = HD / 32;                       // q values per lane of a row
    static_assert(HD == 256 && MCH == 32, "the union kernel's layout: head size 256");
    static_assert(MCH * PIECES % UTHREADS == 0 && KS % 2 == 0 && NTV % 2 == 0, "layout");
    static_assert(sizeof(__half) * UNW * 8 * R <= sizeof(S.kv[1]), "the q tile is one buffer");
    static_assert(sizeof(float) * UT * HD <= sizeof(S.s), "QN's cos / sin tables fit in S.s");
    static_assert(sizeof(float) * UNW * HD <= sizeof(S.kv[0]), "QN's rows fit in a buffer");
    const int G = p.n_head / p.n_head_kv;
    const int tiles = (p.n_tok + UT - 1) / UT;
    const int s = blockIdx.x / tiles, ti0 = (blockIdx.x % tiles) * UT;
    const int kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int mt = warp / WPT, part = warp % WPT;  // the warp's m16 tile, and its keys / dims part
    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lc = 8 * (lane >> 4);
    const int32_t * table = p.table + (size_t) s * p.table_width;

    // ---- The union walk: warp w is token ti0 + w's list.
    const bool live = warp < UT && ti0 + warp < p.n_tok;
    const int my_tok = s * p.n_tok + ti0 + warp;
    const int32_t * my_sel = p.sel + (size_t) (live ? my_tok : 0) * p.sel_row;
    const int my_n = live ? my_sel[0] : 0;
    const int32_t * my_ids = my_sel + 1;
    int cur = 0;         // the window's first entry
    int my_end = my_n;   // past the last entry the walk takes
    if constexpr (PASS) {
        // The first entry at or above v (the list ascends): a 32-way search, the answer in
        // [a, b] and b == my_n or ids[b] >= v throughout.
        auto first_at = [&](long long v) {
            int a = 0, b = my_n;
            while (a < b) {
                const int step = (b - a + 31) / 32, idx = a + (lane + 1) * step - 1;
                const bool ge = idx >= b || __ldg(my_ids + idx) >= v;
                const unsigned m = __ballot_sync(0xffffffffu, ge);
                if (m == 0) {
                    a = b;
                } else {
                    const int f = __ffs(m) - 1;
                    b = min(b, a + (f + 1) * step - 1);
                    a += f * step;
                }
            }
            return a;
        };
        const long long lo = (long long) p.pass_k * p.pass_r;
        cur = p.pass_k == 0 ? 0 : first_at(lo);
        my_end = first_at(lo + p.pass_r);
        // An empty selection ends (zeros) in pass 0.
        const bool run = live && (cur < my_end || (my_n == 0 && p.pass_k == 0));
        if (lane == 0) {
            S.state[warp] = (run ? 1 : 0) | (cur > 0 ? 2 : 0) | (my_end == my_n ? 4 : 0);
        }
        if (!__syncthreads_or(run)) {
            return;
        }
    }
    auto win_load = [&]() {
        return cur + lane < my_end ? ld_issue(my_ids + cur + lane) : INT_MAX;
    };
    int x = win_load();  // this lane's entry of the next window (stored by u_flush)
    unsigned pres = 0;   // the lists whose windows hold x
    int lb[UT];          // per list: its window's entries below x
    bool own = false;
    int pend_r = -1, pend_blk = 0, pend_off = 0;  // the cell u_flush writes
    // The windows are in S.win: find x in each.
    auto u_search = [&]() {
        pres = 0;
#pragma unroll
        for (int j = 0; j < UT; ++j) {
            int lo = 0;
#pragma unroll
            for (int st = 32; st > 0; st >>= 1) {
                if (lo + st <= MCH && S.win[j][lo + st - 1] < x) {
                    lo += st;
                }
            }
            lb[j] = lo;
            if (lo < MCH && S.win[j][lo] == x) {
                pres |= 1u << j;
            }
        }
        const int prev = __shfl_up_sync(0xffffffffu, x, 1);
        own = x != INT_MAX && (pres & ((1u << warp) - 1)) == 0 && (lane == 0 || prev != x);
        const unsigned b = __ballot_sync(0xffffffffu, own);
        if (lane == 0) {
            S.owned[warp] = b;
        }
    };
    // Every warp's S.owned: x's rank among the windows' values; the owners of the first 32 take
    // their slots, the cursors move past them and the next windows' loads are issued.
    auto u_rank = [&](int slot) {
        int r = 0, total = 0;
#pragma unroll
        for (int j = 0; j < UT; ++j) {
            const unsigned ob = S.owned[j];
            r += __popc(lb[j] >= 32 ? ob : ob & ((1u << lb[j]) - 1));
            total += __popc(ob);
        }
        const int cnt = min(total, MCH);
        const unsigned took = __ballot_sync(0xffffffffu, x != INT_MAX && r < MCH);
        pend_r = -1;
        if (own && r < MCH) {
            S.mask[slot][r] = (int) pres;
            pend_r = r;
            pend_blk = ld_issue(table + x / BLK);
            pend_off = x % BLK;
        }
        if (t < MCH && t >= cnt) {
            S.cell[slot][t] = -1;
            S.mask[slot][t] = 0;
        }
        if (t == 0) {
            S.count[slot] = cnt;
        }
        cur += __popc(took);
        x = win_load();
    };
    // The cells and the next windows, once their loads are in (nothing reads them before the
    // next barrier).
    auto u_flush = [&](int slot) {
        if (pend_r >= 0) {
            S.cell[slot][pend_r] = pend_blk * BLK + pend_off;
        }
        S.win[warp][lane] = x;
    };

    // Chunks 0 and 1 of the union.
    S.win[warp][lane] = x;
    __syncthreads();
#pragma unroll 1
    for (int c = 0; c < 2; ++c) {
        u_search();
        __syncthreads();
        u_rank(c);
        u_flush(c);
        __syncthreads();
    }

    // ---- q: warp w makes token ti0 + w's rows (G heads; with QN, as attn_gw_kernel's norm and
    // RoPE), the CTA scales them by one power of two (their largest value near 2^14) into an F16
    // tile in buffer 1, and each warp takes its m16 tile's A fragments from it.
    float qv[8][QPL];
    float qm = 0.0f;
    {
        const char * qb = (const char *) p.q + (size_t) s * p.q_nb3 +
                          (size_t) (ti0 + warp) * p.q_nb2 + (size_t) kvh * G * p.q_nb1;
        [[maybe_unused]] float * cs = &S.s[0][0] + warp * HD;  // pair i: cos at i, sin at HD/2+i
        [[maybe_unused]] float * row = reinterpret_cast<float *>(&S.kv[0][0][0][0]) + warp * HD;
        if constexpr (QN) {
            if (live) {
                for (int i = lane; i < p.qn_rot / 2; i += 32) {
                    float c, sn;
                    qn_rope_cs(p, my_tok, i, c, sn);
                    cs[i] = c;
                    cs[HD / 2 + i] = sn;
                }
            }
            __syncwarp();
        }
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            const bool real = live && h < G;
            const float * xr = (const float *) (qb + (size_t) h * p.q_nb1);
#pragma unroll
            for (int j = 0; j < QPL; ++j) {
                qv[h][j] = real ? xr[lane + 32 * j] : 0.0f;
            }
            if constexpr (QN) {
                if (real) {
                    float ss = 0.0f;
#pragma unroll
                    for (int j = 0; j < QPL; ++j) {
                        ss += qv[h][j] * qv[h][j];
                    }
                    ss = qn_butterfly<32>(ss);
                    const float sc = rsqrtf(ss / p.head_dim + p.qn_eps);
#pragma unroll
                    for (int j = 0; j < QPL; ++j) {
                        qv[h][j] = sc * qv[h][j] * p.qn_w[lane + 32 * j];
                        row[lane + 32 * j] = qv[h][j];
                    }
                    __syncwarp();
                    const int hr = p.qn_rot / 2;
#pragma unroll
                    for (int j = 0; j < QPL; ++j) {
                        const int d = lane + 32 * j;
                        if (d < p.qn_rot) {
                            const bool lo = d < hr;
                            const int dp = lo ? d + hr : d - hr;
                            const int i = lo ? d : dp;
                            const float c = cs[i], sn = cs[HD / 2 + i], y = qv[h][j], yp = row[dp];
                            qv[h][j] = lo ? y * c - yp * sn : yp * sn + y * c;
                        }
                    }
                    __syncwarp();
                }
            }
#pragma unroll
            for (int j = 0; j < QPL; ++j) {
                qm = fmaxf(qm, fabsf(qv[h][j]));
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    }
    if (lane == 0) {
        S.qmax[warp] = qm;
    }
    // A pass's state: (kv head, token)'s 32 floats in pass_ml.
    [[maybe_unused]] auto item = [&](int tt) {
        return ((size_t) kvh * p.grid[0] + (size_t) s * p.n_tok + ti0 + tt) * 32;
    };
    if (t < UROWS) {
        if (PASS && (S.state[t >> 3] & 3) == 3 && (t & 7) < G) {
            S.mrow[t] = p.pass_ml[item(t >> 3) + (t & 7)];
            S.lsum[t] = p.pass_ml[item(t >> 3) + 16 + (t & 7)];
        } else {
            S.mrow[t] = -INFINITY;
            S.lsum[t] = 0.0f;
        }
    }
    __syncthreads();
    qm = S.qmax[0];
#pragma unroll
    for (int w = 1; w < UNW; ++w) {
        qm = fmaxf(qm, S.qmax[w]);
    }
    int qe = 0;
    if (qm > 0.0f) {
        frexpf(qm, &qe);  // qm < 2^qe
    }
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(p.scale_log2, qe - 14);
    __half (*qt)[R] = reinterpret_cast<__half (*)[R]>(&S.kv[1][0][0][0]);
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
        for (int j = 0; j < QPL; ++j) {
            qt[warp * 8 + h][lane + 32 * j] = __float2half_rn(qv[h][j] * qup);
        }
    }
    __syncthreads();
    uint32_t qa[KS][4];
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        ldmatrix_x4(qa[ks], &qt[16 * mt + lr][ks * 16 + lc]);
    }
    __syncthreads();  // buffer 0 (QN's rows) and 1 (the q tile) are free

    // The K and V rows of union chunk `slot` into buffer b.
    auto issue = [&](int slot, int b) {
#pragma unroll
        for (int i = 0; i < CPT; ++i) {
            const int q = t + UTHREADS * i, c = q / PIECES, pc = q % PIECES;
            const int cl = S.cell[slot][c];
            const bool valid = cl >= 0;
            const long long r = valid ? (long long) cl * p.kv_row + (long long) kvh * HD : 0;
            cp_async16_l1(&S.kv[b][0][c][pc * 8], reinterpret_cast<const uint4 *>(p.k + r) + pc,
                          valid);
            cp_async16_l1(&S.kv[b][1][c][pc * 8], reinterpret_cast<const uint4 *>(p.v + r) + pc,
                          valid);
        }
        cp_async_commit();
    };
    issue(0, 0);

    float acc[NTV][4];
#pragma unroll
    for (int j = 0; j < NTV; ++j) {
        acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    }
    // The output: rows gid (token 2 mt) and gid + 8 (token 2 mt + 1), head gid.
    const int tka = ti0 + 2 * mt, tkb = tka + 1;
    float * oa = p.dst + ((size_t) (s * p.n_tok + tka) * p.n_head + (size_t) kvh * G + gid) * HD;
    float * ob = oa + (size_t) p.n_head * HD;
    const bool wa = gid < G && tka < p.n_tok, wb = gid < G && tkb < p.n_tok;
    [[maybe_unused]] const int sa = PASS && wa ? S.state[2 * mt] : 5;
    [[maybe_unused]] const int sb = PASS && wb ? S.state[2 * mt + 1] : 5;
    if constexpr (PASS) {
        // Resumed tokens: the accumulators of the passes before (stored exactly).
#pragma unroll
        for (int j = 0; j < NTV; ++j) {
            const int d = part * DPW + j * 8 + 2 * tig;
            if ((sa & 3) == 3) {
                const float2 v = *reinterpret_cast<const float2 *>(oa + d);
                acc[j][0] = v.x;
                acc[j][1] = v.y;
            }
            if ((sb & 3) == 3) {
                const float2 v = *reinterpret_cast<const float2 *>(ob + d);
                acc[j][2] = v.x;
                acc[j][3] = v.y;
            }
        }
    }
    constexpr float VUP = 16384.0f;
#pragma unroll 1
    for (int c = 0;; ++c) {
        const int slot = c % URING;
        const int nh = S.count[slot];
        if (nh == 0) {
            break;
        }
        const bool more = S.count[(c + 1) % URING] > 0;
        const int b = c & 1;
        cp_async_wait<0>();
        __syncthreads();  // chunk c's K and V; buffer b ^ 1 free (chunk c - 1's p.v done)
        if (more) {
            issue((c + 1) % URING, b ^ 1);
        }
        u_search();  // union chunk c + 2
        // scores: rows 16 mt .. 16 mt + 15 (tokens 2 mt and 2 mt + 1), keys KPW part ..
        {
            float sc[KPW / 8][4] = {};
            const int kb = KPW * part;
            if (kb < nh) {
#pragma unroll
                for (int ks = 0; ks < KS; ks += 2) {
#pragma unroll
                    for (int nt = 0; nt < KPW / 8; ++nt) {
                        uint32_t kf[4];
                        ldmatrix_x4(kf, &S.kv[b][0][kb + nt * 8 + (lane & 7)][ks * 16 + 8 * (lane >> 3)]);
                        mma16816(sc[nt], qa[ks], kf);
                        mma16816(sc[nt], qa[ks + 1], kf + 2);
                    }
                }
            }
            const int ta = 2 * mt, tb = 2 * mt + 1;
#pragma unroll
            for (int nt = 0; nt < KPW / 8; ++nt) {
                const int col = kb + nt * 8 + 2 * tig;
                const int m0 = S.mask[slot][col], m1 = S.mask[slot][col + 1];
                S.s[16 * mt + gid][col] = (m0 >> ta) & 1 ? sc[nt][0] * qdown : -INFINITY;
                S.s[16 * mt + gid][col + 1] = (m1 >> ta) & 1 ? sc[nt][1] * qdown : -INFINITY;
                S.s[16 * mt + gid + 8][col] = (m0 >> tb) & 1 ? sc[nt][2] * qdown : -INFINITY;
                S.s[16 * mt + gid + 8][col + 1] = (m1 >> tb) & 1 ? sc[nt][3] * qdown : -INFINITY;
            }
        }
        __syncthreads();  // the scores; every window searched
        u_rank((c + 2) % URING);
        // online softmax (base 2): row t / TPR, CPR cells per thread; p (at most 1) times 2^14
        // as one F16 value
        {
            const int r = t / TPR, sub = t % TPR;
            float xs[CPR], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < CPR; ++j) {
                xs[j] = S.s[r][sub * CPR + j];
                mx = fmaxf(mx, xs[j]);
            }
#pragma unroll
            for (int o = 1; o < TPR; o <<= 1) {
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            }
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
            uint32_t ph[CPR / 2];
#pragma unroll
            for (int j = 0; j < CPR; j += 2) {
                const float e0 = xs[j] == -INFINITY ? 0.0f : exp2f(xs[j] - m_new);
                const float e1 = xs[j + 1] == -INFINITY ? 0.0f : exp2f(xs[j + 1] - m_new);
                sum += e0 + e1;
                const __half2 h2 = __floats2half2_rn(e0 * VUP, e1 * VUP);
                ph[j / 2] = *reinterpret_cast<const uint32_t *>(&h2);
            }
            if constexpr (CPR == 8) {
                *reinterpret_cast<uint4 *>(&S.p[r][sub * 8]) = make_uint4(ph[0], ph[1], ph[2], ph[3]);
            } else {
                *reinterpret_cast<uint2 *>(&S.p[r][sub * 4]) = make_uint2(ph[0], ph[1]);
            }
#pragma unroll
            for (int o = 1; o < TPR; o <<= 1) {
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();  // p and alpha
        // p.v: rows 16 mt .., dims DPW part .., the accumulators rescaled first
        {
            const float a0 = S.alpha[16 * mt + gid], a1 = S.alpha[16 * mt + gid + 8];
#pragma unroll
            for (int j = 0; j < NTV; ++j) {
                acc[j][0] *= a0;
                acc[j][1] *= a0;
                acc[j][2] *= a1;
                acc[j][3] *= a1;
            }
#pragma unroll
            for (int k0 = 0; k0 < MCH; k0 += 16) {
                if (k0 < nh) {
                    uint32_t a[4];
                    ldmatrix_x4(a, &S.p[16 * mt + lr][k0 + lc]);
#pragma unroll
                    for (int j = 0; j < NTV; j += 2) {
                        uint32_t vf[4];
                        ldmatrix_x4_trans(vf, &S.kv[b][1][k0 + lr][part * DPW + j * 8 + lc]);
                        mma16816(acc[j], a, vf);
                        mma16816(acc[j + 1], a, vf + 2);
                    }
                }
            }
        }
        u_flush((c + 2) % URING);
    }
    if constexpr (PASS) {
        // Tokens with entries after this pass: their running max and sum and the unscaled
        // accumulators for the next one (the last softmax wrote S before the barrier ahead of
        // the last p.v).
        if (t < UROWS && (S.state[t >> 3] & 5) == 1 && (t & 7) < G &&
            ti0 + (t >> 3) < p.n_tok) {
            p.pass_ml[item(t >> 3) + (t & 7)] = S.mrow[t];
            p.pass_ml[item(t >> 3) + 16 + (t & 7)] = S.lsum[t];
        }
#pragma unroll
        for (int j = 0; j < NTV; ++j) {
            const int d = part * DPW + j * 8 + 2 * tig;
            if ((sa & 5) == 1) {
                *reinterpret_cast<float2 *>(oa + d) = make_float2(acc[j][0], acc[j][1]);
            }
            if ((sb & 5) == 1) {
                *reinterpret_cast<float2 *>(ob + d) = make_float2(acc[j][2], acc[j][3]);
            }
        }
    }
    // The output of the tokens whose selection ends here.
    constexpr float VDOWN = 1.0f / 16384.0f;
    const float l0 = S.lsum[16 * mt + gid], l1 = S.lsum[16 * mt + gid + 8];
    const float i0 = l0 > 0.0f ? VDOWN / l0 : 0.0f, i1 = l1 > 0.0f ? VDOWN / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < NTV; ++j) {
        const int d = part * DPW + j * 8 + 2 * tig;
        if (wa && (sa & 5) == 5) {
            *reinterpret_cast<float2 *>(oa + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        }
        if (wb && (sb & 5) == 5) {
            *reinterpret_cast<float2 *>(ob + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
        }
    }
}
