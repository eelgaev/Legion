use super::*;
use crate::ggml::{ComputeAllocator, Context, gpu_device, types};
use std::cell::Cell;

thread_local! {
    /// This thread's instantiations find no memory ([`instantiate`]).
    pub(super) static NO_MEMORY: Cell<bool> = const { Cell::new(false) };
}

unsafe extern "C" {
    fn cudaMalloc(p: *mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(p: *mut c_void) -> c_int;
    fn cudaMemsetAsync(p: *mut c_void, value: c_int, bytes: usize, stream: Stream) -> c_int;
    fn cudaMemcpy(to: *mut c_void, from: *const c_void, bytes: usize, kind: c_int) -> c_int;
    fn cudaStreamCreate(stream: *mut Stream) -> c_int;
    fn cudaStreamDestroy(stream: Stream) -> c_int;
    fn cudaStreamSynchronize(stream: Stream) -> c_int;
    fn cudaStreamBeginCapture(stream: Stream, mode: c_int) -> c_int;
    fn cudaStreamEndCapture(stream: Stream, graph: *mut Graph) -> c_int;
    fn cudaGraphDestroy(graph: Graph) -> c_int;
}

/// Graphs of no node, one node (no edges: the driver refuses to list none) and three run by
/// replay as launching them would.
#[test]
#[ignore = "needs a GPU"]
fn replays_graphs_with_and_without_edges() {
    const N: usize = 64;
    let d = driver().expect("the driver's calls");
    for fills in 0..=3usize {
        // SAFETY: a stream, a buffer and a captured graph of this test's, freed at its end.
        let got = unsafe {
            let mut stream: Stream = std::ptr::null_mut();
            let mut p: *mut c_void = std::ptr::null_mut();
            let mut graph: Graph = std::ptr::null_mut();
            assert_eq!(cudaStreamCreate(&mut stream), 0);
            assert_eq!(cudaMalloc(&mut p, N), 0);
            assert_eq!(cudaMemsetAsync(p, 0, N, stream), 0);
            assert_eq!(cudaStreamBeginCapture(stream, 0), 0);
            for i in 1..=fills {
                assert_eq!(cudaMemsetAsync(p, i as c_int, N, stream), 0);
            }
            assert_eq!(cudaStreamEndCapture(stream, &mut graph), 0);
            assert_eq!(ordered(d, graph).map(|o| o.len()).ok(), Some(fills));
            let no_kernel = Kernels {
                nodes: fills,
                ..Default::default()
            };
            assert_eq!(replayable(d, graph), Ok(no_kernel));
            assert!(replay(d, graph, stream).is_ok());
            assert_eq!(cudaStreamSynchronize(stream), 0);
            let mut out = [0xffu8; N];
            assert_eq!(cudaMemcpy(out.as_mut_ptr().cast(), p, N, 2), 0);
            cudaGraphDestroy(graph);
            cudaFree(p);
            cudaStreamDestroy(stream);
            out
        };
        assert_eq!(got, [fills as u8; N], "{fills} nodes");
    }
}

/// A captured graph without a node (ggml makes them of a step's parts that compute nothing) stands
/// in for itself when no memory is found: its launches do nothing, and an update to a graph with
/// nodes has ggml instantiate that one.
#[test]
#[ignore = "needs a GPU"]
fn an_empty_graph_needs_no_memory() {
    // SAFETY: a stream, a buffer and captured graphs of this test's, freed at its end.
    unsafe {
        let mut stream: Stream = std::ptr::null_mut();
        let mut p: *mut c_void = std::ptr::null_mut();
        assert_eq!(cudaStreamCreate(&mut stream), 0);
        assert_eq!(cudaMalloc(&mut p, 4), 0);
        let capture = |fills: usize| {
            let mut graph: Graph = std::ptr::null_mut();
            assert_eq!(cudaStreamBeginCapture(stream, 0), 0);
            for _ in 0..fills {
                assert_eq!(cudaMemsetAsync(p, 1, 4, stream), 0);
            }
            assert_eq!(cudaStreamEndCapture(stream, &mut graph), 0);
            graph
        };
        let (empty, also, fill) = (capture(0), capture(0), capture(2));
        let mut exec: Exec = std::ptr::null_mut();
        NO_MEMORY.with(|n| n.set(true));
        assert_eq!(__wrap_cudaGraphInstantiate(&mut exec, empty, 0), SUCCESS);
        NO_MEMORY.with(|n| n.set(false));
        let s = standin(exec).expect("a stand-in handle");
        // Never tried again, however often it is launched.
        for _ in 0..super::super::RETRY_EVERY {
            assert_eq!(__wrap_cudaGraphLaunch(exec, stream), SUCCESS);
        }
        assert_eq!(lock(&s).exec, 0);
        let mut info = [0 as c_int; 8];
        let update = |graph, info: &mut [c_int; 8]| {
            __wrap_cudaGraphExecUpdate(exec, graph, info.as_mut_ptr())
        };
        assert_eq!(update(also, &mut info), SUCCESS);
        assert_eq!(update(fill, &mut info), UPDATE_FAILURE);
        assert_eq!(__wrap_cudaGraphExecDestroy(exec), SUCCESS);
        assert!(standin(exec).is_none());
        for graph in [empty, also, fill] {
            cudaGraphDestroy(graph);
        }
        cudaFree(p);
        cudaStreamDestroy(stream);
    }
}

/// ggml's soft_max over one row of 262,144 columns (Gemma's vocabulary) is a cooperative kernel
/// that syncs across its grid: without a CUDA graph its launches give the bits of the CUDA
/// graph's and of a plain launch, and so does the graph once an instantiation works again.
#[test]
#[ignore = "needs a GPU (compute capability 7.0+)"]
fn replays_a_cooperative_kernel_bit_for_bit() {
    const N: usize = 262_144;
    let x: Vec<f32> = (0..N)
        .map(|i| ((i * 7919) % 10_007) as f32 * 0.002 - 10.0)
        .collect();
    // What each of `launches` computes of the same graph gave: ggml launches the kernel itself
    // at first, then through the CUDA graph.
    let run = |no_memory: bool, launches: usize| -> Vec<Vec<u32>> {
        let ctx = Context::new(8, 8);
        // An output too, or ggml writes the probabilities over it and the next compute reads those.
        let xt = ctx
            .new_tensor(types::F32, &[N as i64, 1])
            .as_input()
            .as_output();
        let y = ctx.soft_max(xt).as_output();
        let mut graph = ctx.new_graph(8);
        graph.expand(y);
        let mut backend = gpu_device().expect("a GPU").init().unwrap();
        ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
            .unwrap();
        xt.set_f32(&x);
        NO_MEMORY.with(|n| n.set(no_memory));
        let mut out = Vec::new();
        for i in 0..launches {
            // The last retry finds memory.
            if i + 8 == launches {
                NO_MEMORY.with(|n| n.set(false));
            }
            backend.compute(&graph).unwrap();
            if no_memory && i == 4 {
                let list = lock(&STANDINS);
                assert_eq!(list.len(), 1, "the graph has a stand-in handle");
                let s = lock(&list[0].1);
                // SAFETY: the graph ggml holds; its one kernel.
                let k = unsafe { replayable(driver().unwrap(), s.graph as Graph) };
                let one = Kernels {
                    nodes: 1,
                    all: 1,
                    cooperative: 1,
                };
                assert_eq!((k, s.exec), (Ok(one), 0));
            }
            out.push(y.to_f32().iter().map(|v| v.to_bits()).collect());
        }
        if no_memory {
            let list = lock(&STANDINS);
            assert_ne!(lock(&list[0].1).exec, 0, "instantiated again");
        }
        out
    };
    let graph = run(false, 12);
    let sum: f32 = graph[0].iter().map(|&b| f32::from_bits(b)).sum();
    assert!((sum - 1.0).abs() < 1e-2, "{sum}");
    assert!(graph.iter().all(|g| *g == graph[0]));
    let launches = super::super::RETRY_EVERY as usize + 8;
    for (i, got) in run(true, launches).into_iter().enumerate() {
        assert!(got == graph[0], "compute {i}");
    }
    assert_eq!(LIVE.load(Ordering::Relaxed), 0, "the handle is destroyed");
}

/// A programmatic dependent launch leaves data on the edge ahead of it, which the driver only
/// lists into room for it.
#[test]
#[ignore = "needs a GPU (compute capability 7.0+)"]
fn lists_edges_that_carry_data() {
    let d = driver().expect("the driver's calls");
    let Some(launch_ex) = d.launch_ex else {
        return;
    };
    unsafe extern "C" {
        fn cuModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> c_int;
        fn cuModuleGetFunction(f: *mut *mut c_void, m: *mut c_void, name: *const i8) -> c_int;
        fn cuModuleUnload(module: *mut c_void) -> c_int;
    }
    // *p = *p * 3 + 1
    let ptx = c".version 6.3\n.target sm_70\n.address_size 64\n.visible .entry k(.param .u64 a) {\n.reg .u64 %r<2>;\n.reg .u32 %x<2>;\nld.param.u64 %r0, [a];\ncvta.to.global.u64 %r1, %r0;\nld.global.u32 %x0, [%r1];\nmad.lo.u32 %x1, %x0, 3, 1;\nst.global.u32 [%r1], %x1;\nret;\n}\n";
    // SAFETY: a stream, a buffer, a module and a captured graph of this test's, freed at its end.
    unsafe {
        let (mut stream, mut p, mut graph) = (
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(cudaStreamCreate(&mut stream), 0);
        assert_eq!(cudaMalloc(&mut p, 4), 0);
        assert_eq!(cudaMemsetAsync(p, 0, 4, stream), 0);
        let (mut module, mut f) = (std::ptr::null_mut(), std::ptr::null_mut());
        assert_eq!(cuModuleLoadData(&mut module, ptx.as_ptr().cast()), 0);
        assert_eq!(cuModuleGetFunction(&mut f, module, c"k".as_ptr().cast()), 0);
        let mut argv = [(&mut p as *mut *mut c_void).cast::<c_void>()];
        // CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION.
        let mut value = AttrValue([0; 16]);
        value.0[0] = 1;
        let mut attr = LaunchAttr { id: 6, value };
        let config = LaunchConfig {
            grid: [1; 3],
            block: [1; 3],
            shared: 0,
            stream,
            attrs: &mut attr,
            count: 1,
        };
        assert_eq!(cudaStreamBeginCapture(stream, 0), 0);
        for _ in 0..4 {
            let r = launch_ex(&config, f, argv.as_mut_ptr(), std::ptr::null_mut());
            assert_eq!(r, 0);
        }
        assert_eq!(cudaStreamEndCapture(stream, &mut graph), 0);
        assert_eq!(d.edges.list(graph).ok().map(|e| e.len()), Some(3));
        let four = Kernels {
            nodes: 4,
            all: 4,
            cooperative: 0,
        };
        assert_eq!(replayable(d, graph), Ok(four));
        assert!(replay(d, graph, stream).is_ok());
        assert_eq!(cudaStreamSynchronize(stream), 0);
        let mut got = 0u32;
        assert_eq!(cudaMemcpy((&mut got as *mut u32).cast(), p, 4, 2), 0);
        assert_eq!(got, 40, "0, 1, 4, 13, 40");
        cudaGraphDestroy(graph);
        cuModuleUnload(module);
        cudaFree(p);
        cudaStreamDestroy(stream);
    }
}
