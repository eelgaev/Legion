// Programmatic dependent launch on compute capability 12.x (GB10, RTX 50), shared by
// qwen4_hc.cu and glm5next.cu (#594; moved from qwen4_hc.cu; the whole 12.x family since #1200),
// and since #1375 by the small Legion kernels of the decode chain (pdl_enter below).
// A kernel launched through launch_pdl must wait for the kernel ahead of it
// (griddepcontrol.wait) before it reads that kernel's output.

#pragma once

#include "device_cache.cuh"

namespace {

// Launches `kernel` on `s` with programmatic stream serialization: it may start before the
// kernel ahead of it on the stream ends, and waits for it in griddepcontrol.wait. Devices other
// than compute capability 12.x running the kernel's sm_90+ code (legion_device::sm12x_device and
// sm90_code: sm_80 code has no wait) get a plain launch, and so does Hopper (9.0) unless
// --hopper-pdl turns it on there (legion_device::pdl_device; untested on hardware, #1215).
template <typename... KArgs, typename... Args>
void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, int smem, cudaStream_t s, Args... args) {
    cudaLaunchAttribute attr{};
    attr.id                                         = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim          = grid;
    cfg.blockDim         = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream           = s;
    cfg.attrs            = &attr;
    cfg.numAttrs         = legion_device::pdl_device(kernel) ? 1 : 0;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

// The device side of launch_pdl for kernels that read the kernel ahead's output from their first
// load (#1375: the decode chain's small Legion kernels, hc_chain.cu, hc_mix16.cu, gdn.cu,
// fused.cu, qsa_attn.cu): every thread waits for the kernel ahead to complete and its writes to be
// visible, as a plain launch does, and only then lets the next kernel launch (its own wait holds
// it until this one completes). So nothing reads or writes in a different order: the same bits.
// The first statement of such a kernel, before any early return. Below sm_90 it is nothing.
__device__ __forceinline__ void pdl_enter() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

// Bytes of one thread's bulk L2 prefetch in pdl_enter_pf.
constexpr int64_t PDL_PF_CHUNK = 4096;

// pdl_enter that first asks the first `bytes` of `pf` into L2 (#1375): the weights of the ggml
// matvec the graph runs next (src/model/core/decode_prefetch.rs picks them; null: none). Issued
// before the wait, so while the kernel ahead ends and this one runs, DRAM already streams the
// rows the matvec reads first. `cp.async.bulk.prefetch.L2` is a hint: it reads nothing back and
// writes nothing, so every value keeps its bits. 4 KiB a thread over the whole grid (`pf`
// 16-byte aligned, `bytes` a multiple of 16: the host rounds it down).
// How pdl_enter_pf issues its prefetch, in bits 60-61 of `bytes` (an A/B probe of the host side,
// LEGION_DEBUG_DECODE_PF_MODE): 0 bulk prefetches before the wait, 1 one 128-byte
// prefetch.global.L2 line at a time before the wait, 2 bulk prefetches after the wait.
__device__ __forceinline__ void pdl_prefetch_issue(const void * pf, int64_t bytes, int mode) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int64_t block = (int64_t) blockDim.x * blockDim.y * blockDim.z;
    const int64_t cta   = blockIdx.x + (int64_t) gridDim.x * (blockIdx.y + (int64_t) gridDim.y * blockIdx.z);
    const int64_t t     = cta * block + threadIdx.x + (int64_t) blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
    const int64_t all   = block * gridDim.x * gridDim.y * gridDim.z;
    if (mode == 1) {
        for (int64_t off = t * 128; off < bytes; off += all * 128) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"((const char *) pf + off));
        }
        return;
    }
    for (int64_t off = t * PDL_PF_CHUNK; off < bytes; off += all * PDL_PF_CHUNK) {
        const int64_t  left = bytes - off;
        const uint32_t n    = (uint32_t) (left < PDL_PF_CHUNK ? left : PDL_PF_CHUNK);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"((const char *) pf + off), "r"(n) : "memory");
    }
#else
    (void) pf;
    (void) bytes;
    (void) mode;
#endif
}

__device__ __forceinline__ void pdl_enter_pf(const void * pf, int64_t bytes) {
    const int     mode = (int) ((bytes >> 60) & 3);
    const int64_t n    = bytes & ((int64_t(1) << 60) - 1);
    if (pf != nullptr && mode != 2) {
        pdl_prefetch_issue(pf, n, mode);
    }
    pdl_enter();
    if (pf != nullptr && mode == 2) {
        pdl_prefetch_issue(pf, n, mode);
    }
}

}  // namespace
