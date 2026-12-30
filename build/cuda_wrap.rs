//! CUDA symbols Legion replaces without modifying the pinned ggml submodule.

/// C++ ABI symbols of ggml's contiguous CUDA conversion dispatchers.
///
/// The functions are declared in `ggml-cuda/convert.cuh`; GNU ld's `--wrap` sends every
/// reference from ggml-cuda through the implementations in `src/cuda/dequant.cu`.
pub const DEQUANT_SYMBOLS: [&str; 3] = [
    "_Z21ggml_get_to_fp16_cuda9ggml_type",
    "_Z21ggml_get_to_bf16_cuda9ggml_type",
    "_Z21ggml_get_to_fp32_cuda9ggml_type",
];

/// The CUDA runtime's graph calls ggml-cuda makes: `--wrap` sends them through
/// `src/ggml/graph_oom/cuda.rs`, where a graph that cannot be instantiated for lack of VRAM
/// runs without a CUDA graph rather than aborting.
pub const GRAPH_SYMBOLS: [&str; 4] = [
    "cudaGraphInstantiate",
    "cudaGraphLaunch",
    "cudaGraphExecUpdate",
    "cudaGraphExecDestroy",
];

/// The driver call ggml-cuda's memory pool grows with (#1523): on a full GPU
/// `src/ggml/gpu_full/cuda.rs` gives it host memory, where ggml aborts.
pub const POOL_SYMBOLS: [&str; 1] = ["cuMemCreate"];

/// ggml's buffer allocations (#1523), on Linux with or without CUDA: through
/// `src/ggml/gpu_full/buffers.rs` a meta device's buffer fails as any other does, where ggml
/// aborts.
pub const BUFFER_SYMBOLS: [&str; 2] = [
    "ggml_backend_buft_alloc_buffer",
    "ggml_backend_alloc_ctx_tensors_from_buft",
];

/// The registration of every kernel with the CUDA runtime, before `main` (#1523):
/// `src/ggml/gpu_full/kernels.rs` keeps the list, to load the ones a model needs with it.
pub const KERNEL_SYMBOLS: [&str; 1] = ["__cudaRegisterFunction"];

pub fn buffer_link_args() -> impl Iterator<Item = String> {
    BUFFER_SYMBOLS
        .into_iter()
        .map(|symbol| format!("-Wl,--wrap={symbol}"))
}

pub fn link_args() -> impl Iterator<Item = String> {
    DEQUANT_SYMBOLS
        .into_iter()
        .chain(GRAPH_SYMBOLS)
        .chain(POOL_SYMBOLS)
        .chain(KERNEL_SYMBOLS)
        .map(|symbol| format!("-Wl,--wrap={symbol}"))
}
