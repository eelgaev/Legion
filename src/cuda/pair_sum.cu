// The all-reduce of tensor parallelism over the two GPUs of an NVLink pair (#691, #1439): one
// kernel per message and GPU. The Rust side (src/model/core/pair/sum.rs) launches it and owns the
// memory; the protocol is documented there.
//
// Every block writes its share of this GPU's part into the other GPU's inbox over NVLink; the
// last one raises the other's flag. Then every block waits for this GPU's flag and adds the other
// part to its own (or only copies it: an all-gather; the blocks of one also keep what they send).
// A message's number comes from a counter in this GPU's memory, so a captured
// launch replays right: nothing in the arguments changes from step to step.
//
// The grid is at most 80 blocks of 256 threads (pair/sum.rs), an eighth of what a V100 holds at
// once: every block is resident while others wait, so no block still has to send for the wait to
// end.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

extern "C" {

// Must match src/model/core/pair/sum.rs (`Kernel`).
struct legion_pair_sum {
    const float * send;  // what the other GPU gets
    float * keep;        // where that goes on this GPU too, or null
    int64_t n_send;      // values, 0 where the other's share is the longer one
    const float * own;   // this GPU's part of the sum, or null: the other's values are copied
    float * dst;         // the sum (may be own where own is send)
    int64_t n_recv;      // values
    char * peer_slots;  // the other GPU's two slots, slot_bytes each
    const char * slots;  // this GPU's
    int64_t slot_bytes;
    char * peer_flags;  // the other GPU's two flags, flag_stride apart
    char * flags;       // this GPU's
    int64_t flag_stride;
    uint64_t * count;   // messages this GPU has finished (its own memory)
    uint32_t * sent;    // blocks that have sent (0 between launches)
    uint32_t * done;    // blocks that have added (0 between launches)
    uint32_t * err;     // host memory both GPUs reach: set when a wait timed out
    int64_t timeout_ns;
    int64_t half;  // host inboxes: the values cross as BF16
};
}

namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ uint64_t now_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Whether this is the last block of the grid to pass `counter` (thread 0 of each calls it once),
// which it then sets back to 0.
__device__ __forceinline__ bool last_block(uint32_t * counter) {
    if (atomicAdd(counter, 1u) != gridDim.x - 1) {
        return false;
    }
    *(volatile uint32_t *) counter = 0;
    return true;
}

// Once one wait timed out (the error word), the rest give up at once: the step fails anyway.
// Whether the flag came.
__device__ bool await_flag(const legion_pair_sum & p, volatile uint64_t * flag, uint64_t v) {
    const uint64_t t0       = now_ns();
    volatile uint32_t * err = (volatile uint32_t *) p.err;
    int polls               = 0;
    while (*flag != v) {
        // The error word is host memory: read now and then only.
        if ((++polls & 255) == 0 && (*err != 0 || (int64_t) (now_ns() - t0) > p.timeout_ns)) {
            *err = 1;
            return false;
        }
    }
    // Another GPU wrote the flag and the slot: a release and an acquire only pair up if the scope
    // of each holds both threads (PTX ISA, 8.7 and 8.9.4).
    __threadfence_system();
    return true;
}

// T: float4 where the addresses and the length allow, else float. In an all-reduce a thread sends
// and adds the same values, so dst may be own.
template <typename T>
__device__ void send_part(const legion_pair_sum & p, char * to) {
    const int64_t n = p.n_send * sizeof(float) / sizeof(T);
    const T * x     = (const T *) p.send;
    T * d           = (T *) to;
    T * k           = (T *) p.keep;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const T v = x[i];
        d[i]      = v;
        if (k) {
            k[i] = v;
        }
    }
}

__device__ __forceinline__ float plus(float a, float b) {
    return a + b;
}

__device__ __forceinline__ float4 plus(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <typename T>
__device__ void add_part(const legion_pair_sum & p, const char * from) {
    const int64_t n = p.n_recv * sizeof(float) / sizeof(T);
    const T * x     = (const T *) p.own;
    const T * y     = (const T *) from;
    T * d           = (T *) p.dst;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x) {
        const T v = __ldcv(y + i);
        d[i]      = x ? plus(x[i], v) : v;
    }
}

__device__ __forceinline__ bool by_16(const void * a, const void * b, const void * c, int64_t n) {
    return (((uintptr_t) a | (uintptr_t) b | (uintptr_t) c | (uintptr_t) (n * 4)) % 16) == 0;
}

__global__ void __launch_bounds__(THREADS) pair_sum_kernel(const legion_pair_sum p) {
    const uint64_t v = *(volatile uint64_t *) p.count + 1;
    const int slot   = (int) (v & 1);
    char * to         = p.peer_slots + slot * p.slot_bytes;
    const char * from = p.slots + slot * p.slot_bytes;
    // Where dst is own (an all-reduce in place) both loops take the same values the same way.
    if (by_16(p.send, p.keep, to, p.n_send)) {
        send_part<float4>(p, to);
    } else {
        send_part<float>(p, to);
    }
    // Every thread's writes reach the other GPU before its block counts itself done; the last
    // block raises the flag once all of them have. One fence a block is enough: the barrier
    // synchronizes the other threads' writes with thread 0, and a release covers what comes
    // before its fence in causality order, which is transitive (PTX ISA, 8.8, 8.9.4 and 8.9.5).
    __syncthreads();
    bool ready = true;
    if (threadIdx.x == 0) {
        __threadfence_system();
        if (last_block(p.sent)) {
            __threadfence_system();
            *(volatile uint64_t *) (p.peer_flags + slot * p.flag_stride) = v;
        }
        ready = await_flag(p, (volatile uint64_t *) (p.flags + slot * p.flag_stride), v);
    }
    if (!__syncthreads_and(ready)) {
        // Never sent, or still being written: not added (the step fails).
        for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < p.n_recv;
             i += (int64_t) gridDim.x * blockDim.x) {
            p.dst[i] = 0.0f;
        }
    } else if (by_16(p.own, p.dst, from, p.n_recv)) {
        add_part<float4>(p, from);
    } else {
        add_part<float>(p, from);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && last_block(p.done)) {
        *(volatile uint64_t *) p.count = v;
    }
}

// The same exchange through pinned host memory, for GPUs that cannot reach each other (#1467). Sums
// only: send is own, n_send is n_recv, nothing is kept (pair/sum.rs refuses the rest).
// Chunk c of a message has a flag of its own, flag_stride apart, and one block does all of it:
// write, raise the flag, wait for the other GPU's chunk c, add. Its own values stay in registers.
constexpr int64_t HOST_CHUNK = 16384;  // must match pair/sum.rs

// What of a value crosses the link: all of it, or (HALF) its BF16 rounding, half the bytes. A GPU
// then adds its own values rounded the same way, so both still hold the same sum.
template <typename T, bool HALF> struct Wire {
    using type = T;
    static __device__ __forceinline__ T pack(T v) { return v; }
    static __device__ __forceinline__ T unpack(T v) { return v; }
};

template <> struct Wire<float, true> {
    using type = __nv_bfloat16;
    static __device__ __forceinline__ type pack(float v) { return __float2bfloat16_rn(v); }
    static __device__ __forceinline__ float unpack(type v) { return __bfloat162float(v); }
};

template <> struct Wire<float4, true> {
    using type = uint2;
    static __device__ __forceinline__ uint32_t two(float a, float b) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        return reinterpret_cast<const uint32_t &>(h);
    }
    static __device__ __forceinline__ float2 floats(uint32_t v) {
        return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 &>(v));
    }
    static __device__ __forceinline__ type pack(float4 v) { return make_uint2(two(v.x, v.y), two(v.z, v.w)); }
    static __device__ __forceinline__ float4 unpack(type v) {
        const float2 a = floats(v.x), b = floats(v.y);
        return make_float4(a.x, a.y, b.x, b.y);
    }
};

// A value the other GPU wrote, never from a cache.
template <typename U> __device__ __forceinline__ U wire_load(const U * p) {
    return __ldcv(p);
}

__device__ __forceinline__ __nv_bfloat16 wire_load(const __nv_bfloat16 * p) {
    const unsigned short v = __ldcv((const unsigned short *) p);
    return reinterpret_cast<const __nv_bfloat16 &>(v);
}

template <typename T, bool HALF>
__device__ bool host_chunk(const legion_pair_sum & p, uint64_t v, int64_t c, char * to, const char * from,
                           char * raise, const char * wait) {
    constexpr int PER = HOST_CHUNK / (sizeof(T) * THREADS);
    const int64_t n   = p.n_send * sizeof(float) / sizeof(T);
    const int64_t at  = c * (HOST_CHUNK / (int64_t) sizeof(T)) + threadIdx.x;
    const T * x       = (const T *) p.send;
    T * d             = (T *) p.dst;
    using W           = Wire<T, HALF>;
    typename W::type own[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int64_t i = at + (int64_t) k * THREADS;
        if (i < n) {
            own[k] = W::pack(x[i]);
        }
    }
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int64_t i = at + (int64_t) k * THREADS;
        if (i < n) {
            ((typename W::type *) to)[i] = own[k];
        }
    }
    // As in pair_sum_kernel: every thread's writes, then thread 0's fence, then the flag.
    __threadfence_system();
    __syncthreads();
    bool ready = true;
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint64_t *) (raise + c * p.flag_stride) = v;
        ready = await_flag(p, (volatile uint64_t *) (wait + c * p.flag_stride), v);
    }
    if (!__syncthreads_and(ready)) {
        // The sender may still be writing the slot.
#pragma unroll
        for (int k = 0; k < PER; k++) {
            const int64_t i = at + (int64_t) k * THREADS;
            if (i < n) {
                d[i] = T{};
            }
        }
        return false;
    }
    typename W::type part[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int64_t i = at + (int64_t) k * THREADS;
        if (i < n) {
            part[k] = wire_load((const typename W::type *) from + i);
        }
    }
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int64_t i = at + (int64_t) k * THREADS;
        if (i < n) {
            d[i] = plus(W::unpack(own[k]), W::unpack(part[k]));
        }
    }
    return true;
}

// Moves chunk c of T: this GPU's values to `to` (SEND), or the sum of them and `from` to dst,
// zeros where the other's never came.
template <typename T, bool HALF, bool SEND>
__device__ void host_move(const legion_pair_sum & p, int64_t c, char * to, const char * from, bool ready) {
    constexpr int PER = HOST_CHUNK / (sizeof(T) * THREADS);
    const int64_t n   = p.n_send * sizeof(float) / sizeof(T);
    const int64_t at  = c * (HOST_CHUNK / (int64_t) sizeof(T)) + threadIdx.x;
    const T * x       = (const T *) p.send;
    using W           = Wire<T, HALF>;
    typename W::type own[PER];
    typename W::type part[PER];
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int64_t i = at + (int64_t) k * THREADS;
        if (i < n) {
            own[k] = W::pack(x[i]);
            if (!SEND && ready) {
                part[k] = wire_load((const typename W::type *) from + i);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int64_t i = at + (int64_t) k * THREADS;
        if (i < n) {
            if (SEND) {
                ((typename W::type *) to)[i] = own[k];
            } else {
                ((T *) p.dst)[i] = ready ? plus(W::unpack(own[k]), W::unpack(part[k])) : T{};
            }
        }
    }
}

// A sum of more chunks than blocks. All blocks write at the same time and then all read, which
// leaves one direction of the link idle; so a block's next chunk goes out while it reads this one.
// The next chunk's flag follows once its writes have landed.
template <typename T, bool HALF>
__device__ void host_chunks(const legion_pair_sum & p, uint64_t v, int64_t chunks, char * to, const char * from,
                            char * raise, const char * wait) {
    const auto sent = [&](int64_t c) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            *(volatile uint64_t *) (raise + c * p.flag_stride) = v;
        }
    };
    int64_t c = blockIdx.x;
    host_move<T, HALF, true>(p, c, to, from, true);
    sent(c);
    for (; c < chunks; c += gridDim.x) {
        const int64_t next = c + gridDim.x;
        if (next < chunks) {
            host_move<T, HALF, true>(p, next, to, from, true);
        }
        const bool ready =
            threadIdx.x != 0 || await_flag(p, (volatile uint64_t *) (wait + c * p.flag_stride), v);
        host_move<T, HALF, false>(p, c, to, from, __syncthreads_and(ready));
        if (next < chunks) {
            sent(next);
        }
    }
}

// This block's chunks. After a timeout the error word is set, so the chunks left give up at their
// next look.
template <typename T>
__device__ void host_sum(const legion_pair_sum & p, uint64_t v, int64_t chunks, char * to, const char * from,
                         char * raise, const char * wait) {
    if (chunks > gridDim.x) {
        if (p.half) {
            host_chunks<T, true>(p, v, chunks, to, from, raise, wait);
        } else {
            host_chunks<T, false>(p, v, chunks, to, from, raise, wait);
        }
    } else if (p.half) {
        host_chunk<T, true>(p, v, blockIdx.x, to, from, raise, wait);
    } else {
        host_chunk<T, false>(p, v, blockIdx.x, to, from, raise, wait);
    }
}

__global__ void __launch_bounds__(THREADS) pair_sum_host_kernel(const legion_pair_sum p) {
    const uint64_t v     = *(volatile uint64_t *) p.count + 1;
    const int slot       = (int) (v & 1);
    char * to            = p.peer_slots + slot * p.slot_bytes;
    const char * from    = p.slots + slot * p.slot_bytes;
    const int64_t flags  = slot * ((p.slot_bytes + HOST_CHUNK - 1) / HOST_CHUNK) * p.flag_stride;
    const int64_t chunks = (p.n_send * (int64_t) sizeof(float) + HOST_CHUNK - 1) / HOST_CHUNK;
    const bool wide =
        (((uintptr_t) p.send | (uintptr_t) p.dst | (uintptr_t) to | (uintptr_t) from | (uintptr_t) (p.n_send * 4)) % 16) == 0;
    char * raise         = p.peer_flags + flags;
    const char * wait    = p.flags + flags;
    if (wide) {
        host_sum<float4>(p, v, chunks, to, from, raise, wait);
    } else {
        host_sum<float>(p, v, chunks, to, from, raise, wait);
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0 && last_block(p.done)) {
        *(volatile uint64_t *) p.count = v;
    }
}

}  // namespace

// The kernel as the CUDA runtime knows it, for Rust's cudaLaunchKernel (see gate_q8.cu).
extern "C" const void * const legion_pair_sum_kernel = reinterpret_cast<const void *>(&pair_sum_kernel);
extern "C" const void * const legion_pair_sum_host_kernel = reinterpret_cast<const void *>(&pair_sum_host_kernel);
