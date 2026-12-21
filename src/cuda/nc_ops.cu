// NemoChonk's small elementwise chains as one launch each, for decode-sized steps (decode, MTP
// verify and draft passes). The Rust side (src/model/nemochonk/ops.rs) launches the kernels
// itself; each one computes what the ggml nodes it replaces compute, with ggml-cuda's
// expressions (unary.cu, binbcast.cu, scale.cu, clamp.cu, sumrows.cu; MIT) and the same flags
// (--use_fast_math), so the same bits:
//
//   router: probs = 1 / (1 + expf(-logit)) (op_sigmoid), sel = probs + bias (op_add), the k
//           best sel per token in descending order (argsort_top_k; ties to the lower id), their
//           probs (get_rows), optionally w / clamp(sum(w)) with sum_rows's warp sum of the k
//           values in rank order (lanes 0 .. k-1, the others 0) and op_clamp / op_div, then
//           optionally scale * w + 0 (ggml_scale).
//   act:    relu(c * tanh(x * (1 / c) + 0) + 0)² (ggml_scale, op_tanh, ggml_scale, op_relu,
//           op_sqr: llama.cpp's relu_clamp then sqr), or relu(x)² without the clamp.
//   decay:  softplus(alpha + dt_bias) * a (op_add, op_softplus, op_mul), per head.
//   prep:   the DeltaProduct's delta-rule inputs from the conv output: the query and the rank
//           keys of every head l2-normed as rms_norm (norm.cu: 256 threads a row for rows under
//           1024, block_reduce; mean = sum / d, rsqrtf(mean + eps), scale * x) then
//           ggml_scale (s * y + 0), the query on each token's last step and zeros before it
//           (pad_ext), the values padded with zeros to d (pad), the decay on each token's first
//           step and zeros after it (pad).
//   out:    the DeltaProduct's output gate and norm: rms_norm(o · silu(gate)) · w per head
//           (cont, op_silu x / (1 + expf(-x)) times o, rms_norm as above, op_mul).

#include "ggml-cuda/common.cuh"

#include <cstdint>

extern "C" {

// Must match src/model/nemochonk/ops.rs (`Router`).
struct legion_nc_router {
    const float * logits;  // token t's row at logits + t * ld
    const float * bias;    // [n_expert]
    int32_t *     ids;     // [k, n], token t at ids + t * k
    float *       w;       // [k, n], token t at w + t * k
    long long     ld;
    int           n_expert, k, n, norm, scaled;
    float         clamp_min, scale;
};

// Must match src/model/nemochonk/ops.rs (`Act`).
struct legion_nc_act {
    const float * x;
    float *       y;
    long long     len;
    int           clamped;
    float         inv_c, c;
};

// Must match src/model/nemochonk/ops.rs (`Decay`).
struct legion_nc_decay {
    const float * alpha;  // token t's row at alpha + t * ld
    const float * dt;     // [heads]
    const float * a;      // [heads]
    float *       dst;    // [heads, n] contiguous
    long long     ld;
    int           heads, n;
};

// Must match src/model/nemochonk/ops.rs (`Prep`).
struct legion_nc_prep {
    const float * x;      // token t's conv output at x + t * x_ld: q [d, heads], k [d, heads, r], v [dv, heads, r]
    const float * decay;  // token t's [heads] at decay + t * decay_ld
    float *       q;      // [d, heads, r, n], then k, v (same shape) and g [heads, r, n] contiguous after it
    long long     x_ld, decay_ld;
    int           heads, d, dv, r, n;
    float         eps, scale;
};

// Must match src/model/nemochonk/ops.rs (`Out`).
struct legion_nc_out {
    const float * o;     // token t, head h at o + t * o_t + h * o_h ([dv] contiguous)
    const float * gate;  // token t's [dv, heads] at gate + t * gate_ld
    const float * w;     // [w_len], dim i of a head row at w[(h * dv + i) % w_len]
    float *       dst;   // [dv, heads, n] contiguous
    long long     o_t, o_h, gate_ld;
    int           heads, dv, n, w_len;
    float         eps;
};
}

namespace {

constexpr int NC_ROUTER_MAX_PER_LANE = 32;  // up to 1024 experts

__device__ __forceinline__ float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// A selection score and expert id as one key whose unsigned order is the selection order: the
// larger score first, then the lower id (what the argsort the router replaces gives).
__device__ __forceinline__ unsigned long long nc_router_key(float sel, int e) {
    unsigned int u = __float_as_uint(sel);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long) u << 32) | (unsigned int) (0x7fffffff - e);
}

// One warp per token. Each lane keeps the best of its own experts; a round takes the warp's
// best key, and only the lane that owned it looks for its next best.
__global__ void __launch_bounds__(WARP_SIZE) nc_router_kernel(const legion_nc_router p) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float * l = p.logits + p.ld * t;
    const int per_lane = p.n_expert / WARP_SIZE;
    float prob[NC_ROUTER_MAX_PER_LANE], sel[NC_ROUTER_MAX_PER_LANE];
#pragma unroll
    for (int i = 0; i < NC_ROUTER_MAX_PER_LANE; ++i) {
        if (i < per_lane) {
            const int e = lane + i * WARP_SIZE;
            prob[i] = nc_sigmoid(l[e]);
            sel[i] = prob[i] + p.bias[e];
        }
    }
    // The lane's best key and its expert's prob.
    unsigned long long key = 0;
    float kp = 0.0f;
    auto local = [&]() {
        key = 0;
#pragma unroll
        for (int i = 0; i < NC_ROUTER_MAX_PER_LANE; ++i) {
            if (i < per_lane) {
                const unsigned long long c = sel[i] == -INFINITY ? 0 : nc_router_key(sel[i], lane + i * WARP_SIZE);
                if (c > key) {
                    key = c;
                    kp = prob[i];
                }
            }
        }
    };
    local();
    float mine = 0.0f;  // lane r: the weight of rank r
    for (int r = 0; r < p.k; ++r) {
        unsigned long long best = key;
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffff, best, mask);
            best = o > best ? o : best;
        }
        const int be = 0x7fffffff - (int) (unsigned int) (best & 0xffffffffu);
        const int owner = be & (WARP_SIZE - 1);
        const float bp = __shfl_sync(0xffffffff, kp, owner);
        if (lane == owner) {
#pragma unroll
            for (int i = 0; i < NC_ROUTER_MAX_PER_LANE; ++i) {
                if (i == be / WARP_SIZE) {
                    sel[i] = -INFINITY;
                }
            }
            local();
        }
        if (lane == r) {
            mine = bp;
            p.ids[(long long) t * p.k + r] = be;
        }
    }
    float wv = lane < p.k ? mine : 0.0f;
    if (p.norm) {
        float sum = warp_reduce_sum(wv);
        sum = fminf(fmaxf(sum, p.clamp_min), INFINITY);
        wv = wv / sum;
    }
    if (p.scaled) {
        const float zero = 0.0f;
        wv = p.scale * wv + zero;
    }
    if (lane < p.k) {
        p.w[(long long) t * p.k + lane] = wv;
    }
}

__global__ void nc_act_kernel(const legion_nc_act p) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.len) {
        return;
    }
    float x = p.x[i];
    if (p.clamped) {
        const float zero = 0.0f;
        x = p.inv_c * x + zero;
        x = tanhf(x);
        x = p.c * x + zero;
    }
    x = fmaxf(x, 0);
    p.y[i] = x * x;
}

__global__ void nc_decay_kernel(const legion_nc_decay p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.heads * p.n) {
        return;
    }
    const int h = i % p.heads, t = i / p.heads;
    const float x = p.alpha[p.ld * t + h] + p.dt[h];
    const float sp = (x > 20.0f) ? x : logf(1.0f + expf(x));
    p.dst[i] = sp * p.a[h];
}

constexpr int NC_PREP_THREADS = 256;  // rms_norm_f32's block for rows under 1024

// Block (j, t): j < heads the query of head j, then heads * r keys (step s, head h at
// heads + s * heads + h), then heads * r values; the value blocks also write the decay.
__global__ void __launch_bounds__(NC_PREP_THREADS) nc_prep_kernel(const legion_nc_prep p) {
    __shared__ float s_sum[32];
    const int j = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const long long d = p.d, H = p.heads, r = p.r;
    const long long hd = H * d;
    const float * x = p.x + p.x_ld * t;
    float * q = p.q;
    float * k = q + hd * r * p.n;
    float * v = k + hd * r * p.n;
    float * g = v + hd * r * p.n;
    if (j < H + H * r) {
        // A query or a key row: rms_norm then ggml_scale.
        const bool is_q = j < H;
        const long long sh = is_q ? 0 : j - H;  // step * heads + head of a key
        const float * row = is_q ? x + j * d : x + hd + sh * d;
        float tmp = 0.0f;
        const float xi = tid < d ? row[tid] : 0.0f;
        if (tid < d) {
            tmp += xi * xi;
        }
        tmp = block_reduce<block_reduce_method::SUM, NC_PREP_THREADS>(tmp, s_sum);
        const float mean = tmp / p.d;
        const float sc = rsqrtf(mean + p.eps);
        if (tid < d) {
            const float zero = 0.0f;
            const float y = p.scale * (sc * xi) + zero;
            if (is_q) {
                for (int s = 0; s < r; ++s) {
                    q[((t * r + s) * H + j) * d + tid] = s == r - 1 ? y : 0.0f;
                }
            } else {
                k[(t * r * H + sh) * d + tid] = y;
            }
        }
        return;
    }
    const long long sh = j - H - H * r;  // step * heads + head
    if (tid < d) {
        v[(t * r * H + sh) * d + tid] = tid < p.dv ? x[hd + hd * r + sh * p.dv + tid] : 0.0f;
    }
    if (tid == 0) {
        const long long s = sh / H, h = sh % H;
        g[(t * r + s) * H + h] = s == 0 ? p.decay[p.decay_ld * t + h] : 0.0f;
    }
}

// Block (h, t): head h of token t, rms_norm_f32's 256 threads.
__global__ void __launch_bounds__(NC_PREP_THREADS) nc_out_kernel(const legion_nc_out p) {
    __shared__ float s_sum[32];
    const int h = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    float y = 0.0f, tmp = 0.0f;
    if (tid < p.dv) {
        const float g = p.gate[p.gate_ld * t + (long long) h * p.dv + tid];
        y = p.o[p.o_t * t + p.o_h * h + tid] * (g / (1.0f + expf(-g)));
        tmp += y * y;
    }
    tmp = block_reduce<block_reduce_method::SUM, NC_PREP_THREADS>(tmp, s_sum);
    const float mean = tmp / p.dv;
    const float sc = rsqrtf(mean + p.eps);
    if (tid < p.dv) {
        const long long i = (long long) h * p.dv + tid;
        p.dst[((long long) t * p.heads) * p.dv + i] = sc * y * p.w[i % p.w_len];
    }
}

}  // namespace

extern "C" int legion_nc_out_launch(const legion_nc_out * p, cudaStream_t stream) {
    if (p->dv > NC_PREP_THREADS || p->n > 65535) {
        return -1;
    }
    nc_out_kernel<<<dim3((unsigned) p->heads, (unsigned) p->n), NC_PREP_THREADS, 0, stream>>>(*p);
    return (int) cudaGetLastError();
}

extern "C" int legion_nc_prep_launch(const legion_nc_prep * p, cudaStream_t stream) {
    if (p->d > NC_PREP_THREADS || p->dv > p->d || p->n > 65535) {
        return -1;
    }
    const dim3 grid((unsigned) (p->heads * (1 + 2 * p->r)), (unsigned) p->n);
    nc_prep_kernel<<<grid, NC_PREP_THREADS, 0, stream>>>(*p);
    return (int) cudaGetLastError();
}

extern "C" int legion_nc_router_launch(const legion_nc_router * p, cudaStream_t stream) {
    if (p->n_expert % WARP_SIZE != 0 || p->n_expert > WARP_SIZE * NC_ROUTER_MAX_PER_LANE || p->k > WARP_SIZE ||
        p->k > p->n_expert) {
        return -1;
    }
    nc_router_kernel<<<p->n, WARP_SIZE, 0, stream>>>(*p);
    return (int) cudaGetLastError();
}

extern "C" int legion_nc_act_launch(const legion_nc_act * p, cudaStream_t stream) {
    const int threads = 256;
    const long long blocks = (p->len + threads - 1) / threads;
    nc_act_kernel<<<(unsigned) blocks, threads, 0, stream>>>(*p);
    return (int) cudaGetLastError();
}

extern "C" int legion_nc_decay_launch(const legion_nc_decay * p, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (p->heads * p->n + threads - 1) / threads;
    nc_decay_kernel<<<blocks, threads, 0, stream>>>(*p);
    return (int) cudaGetLastError();
}
