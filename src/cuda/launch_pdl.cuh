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

}  // namespace
