// A decode step's weight read-ahead into L2 (#1427; src/model/core/read_ahead.rs builds the nodes
// and launches the kernel from `legion_read_ahead_kernels` with cudaLaunchKernelExC). Kernels only.
//
// Ported from NInfer-all (Apache-2.0, github.com/iamwavecut/ninfer-all at 655036002,
// src/ops/moe_experts/moe_expert_prefetch.cu `read_ahead_kernel`, docs/qwen4-execution.md
// "Weight read-ahead"): at a layer's start a small grid on a lane beside the compute stream reads
// the weights the layer's next kernels and the next layer's first ones come to, so each matvec
// finds them in L2, read while the small kernels before it left DRAM's bandwidth unused. The reads
// are discarded: nothing is written but the turn word (and a sink no run ever writes), so no
// output changes.
//
// The launches alternate between two lanes and take turns: each one writes its id into `turn` as
// it starts and stops reading once a later launch's id shows up there, so one that runs late does
// not compete with the next layer's reads.

#include <cstdint>

namespace {

// Most spans one launch reads (read_ahead.rs MAX_SPANS).
constexpr int MAX_SPANS = 16;

struct Spans {
    const unsigned char * data[MAX_SPANS];
    int64_t               lines[MAX_SPANS];  // 128-byte lines
};

// A word of each of a line's four 32-byte sectors through L2 only: before sm_90 a plain read
// brings only its sector into L2 (NInfer's measurement), so the four together bring the line.
__device__ __forceinline__ unsigned read_line(const unsigned char * line) {
    unsigned acc = 0;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        acc ^= __ldcg(reinterpret_cast<const unsigned *>(line + 32 * s));
    }
    return acc;
}

// The grid reads every span's lines in order, one line a thread at a time (one line in flight
// leaves DRAM's request queue to the kernels beside it). Every fourth line a thread looks at the
// turn word and stops once a later launch of the chain started (ids 1..31 ahead modulo 64).
__global__ void __launch_bounds__(128) read_ahead(const Spans s, int32_t count, unsigned * turn, uint32_t id,
                                                  unsigned * sink) {
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    const int64_t self = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (self == 0) {
        *(volatile unsigned *) turn = id;
    }
    unsigned acc  = 0;
    unsigned poll = 0;
    bool     stop = false;
    for (int i = 0; i < count && !stop; ++i) {
        const int64_t lines = s.lines[i];
        for (int64_t w = self; w < lines; w += step) {
            if ((poll++ & 3u) == 0u) {
                unsigned seen;
                asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(seen) : "l"(turn));
                if (((seen - id) & 63u) - 1u < 31u) {
                    stop = true;
                    break;
                }
            }
            acc ^= read_line(s.data[i] + w * 128);
        }
    }
    // A data-dependent store the compiler cannot prove dead keeps the loads.
    if (acc == 0x9E3779B9u) {
        *sink = acc;
    }
}

}  // namespace

extern "C" const void * const legion_read_ahead_kernels[1] = {
    reinterpret_cast<const void *>(&read_ahead),
};
