//! The build-time symbol interposition that installs Legion's dequantizers and its CUDA graph
//! calls' and allocations' out-of-memory fallbacks.

#[path = "../build/cuda_wrap.rs"]
mod cuda_wrap;

#[test]
fn wraps_the_dequant_dispatchers_the_graph_calls_and_the_allocations() {
    assert_eq!(
        cuda_wrap::link_args().collect::<Vec<_>>(),
        [
            "-Wl,--wrap=_Z21ggml_get_to_fp16_cuda9ggml_type",
            "-Wl,--wrap=_Z21ggml_get_to_bf16_cuda9ggml_type",
            "-Wl,--wrap=_Z21ggml_get_to_fp32_cuda9ggml_type",
            "-Wl,--wrap=cudaGraphInstantiate",
            "-Wl,--wrap=cudaGraphLaunch",
            "-Wl,--wrap=cudaGraphExecUpdate",
            "-Wl,--wrap=cudaGraphExecDestroy",
            "-Wl,--wrap=cuMemCreate",
            "-Wl,--wrap=__cudaRegisterFunction",
        ]
    );
    // With or without CUDA (#1523).
    assert_eq!(
        cuda_wrap::buffer_link_args().collect::<Vec<_>>(),
        [
            "-Wl,--wrap=ggml_backend_buft_alloc_buffer",
            "-Wl,--wrap=ggml_backend_alloc_ctx_tensors_from_buft",
        ]
    );
}
