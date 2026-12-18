//! The wrappers of ggml-cuda's CUDA graph calls (see the parent module); GNU ld `--wrap` sends
//! every reference to `cudaGraphInstantiate`, `cudaGraphLaunch`, `cudaGraphExecUpdate` and
//! `cudaGraphExecDestroy` here and `__real_*` to the CUDA runtime's.

use std::ffi::{CStr, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{retry_now, topo_order};

type Graph = *mut c_void;
type Exec = *mut c_void;
type Stream = *mut c_void;
type Node = *mut c_void;

/// `cudaSuccess`.
const SUCCESS: c_int = 0;
/// `cudaErrorMemoryAllocation` (`CUDA_ERROR_OUT_OF_MEMORY` has the same value).
const OUT_OF_MEMORY: c_int = 2;
/// `cudaErrorGraphExecUpdateFailure`: ggml-cuda then instantiates the graph anew.
const UPDATE_FAILURE: c_int = 910;

unsafe extern "C" {
    fn __real_cudaGraphInstantiate(exec: *mut Exec, graph: Graph, flags: u64) -> c_int;
    fn __real_cudaGraphLaunch(exec: Exec, stream: Stream) -> c_int;
    fn __real_cudaGraphExecUpdate(exec: Exec, graph: Graph, info: *mut c_int) -> c_int;
    fn __real_cudaGraphExecDestroy(exec: Exec) -> c_int;
    fn cudaGetLastError() -> c_int;
    fn cudaGetDevice(device: *mut c_int) -> c_int;
}

/// A graph ggml holds a stand-in handle for: the captured graph its launches replay, the real
/// executable graph once an instantiation worked again (0 until then), and the launches.
struct Standin {
    handle: usize,
    graph: usize,
    exec: usize,
    launches: u64,
}

/// The stand-in handles ggml holds; [`STANDINS`]' length, read without the lock.
static STANDINS: Mutex<Vec<Standin>> = Mutex::new(Vec::new());
static LIVE: AtomicUsize = AtomicUsize::new(0);

fn standins() -> std::sync::MutexGuard<'static, Vec<Standin>> {
    STANDINS.lock().unwrap_or_else(|e| e.into_inner())
}

/// ggml-cuda's `cudaGraphInstantiate` (#1401): out of memory, the slots' shared VRAM on the
/// current GPU is given back and the instantiation tried once more; out of memory again, the
/// graph gets a stand-in handle whose launches replay its nodes ([`replay`]).
///
/// # Safety
///
/// As `cudaGraphInstantiate`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __wrap_cudaGraphInstantiate(
    exec: *mut Exec,
    graph: Graph,
    flags: u64,
) -> c_int {
    // SAFETY: the caller's arguments, passed on.
    let r = unsafe { __real_cudaGraphInstantiate(exec, graph, flags) };
    if r != OUT_OF_MEMORY {
        return r;
    }
    // SAFETY: clears the error just returned, so no later check of the last error sees it.
    unsafe { cudaGetLastError() };
    let mut device: c_int = -1;
    // SAFETY: a plain query.
    unsafe { cudaGetDevice(&mut device) };
    let freed = give_back(device);
    // A give-back's move that lost a slot's KV mapping (freed or not): no retry or stand-in
    // may run a graph that reads the rows (#1401).
    if let Some(e) = crate::residency::cuda::tp_tier_lost() {
        tracing::error!(device, error = %e, "CUDA graph instantiation: KV cache rows lost their mapping, the graph does not run");
        return OUT_OF_MEMORY;
    }
    if freed {
        // SAFETY: as above.
        let r = unsafe { __real_cudaGraphInstantiate(exec, graph, flags) };
        if r != OUT_OF_MEMORY {
            return r;
        }
        // SAFETY: as above.
        unsafe { cudaGetLastError() };
    }
    let Some(d) = driver() else {
        tracing::error!(
            device,
            "CUDA graph instantiation out of memory, no driver calls to run it without"
        );
        return OUT_OF_MEMORY;
    };
    // SAFETY: a captured graph ggml holds.
    if let Err(e) = unsafe { replayable(d, graph) } {
        tracing::error!(device, error = %e, "CUDA graph instantiation out of memory, the graph cannot run without it");
        return OUT_OF_MEMORY;
    }
    // A live allocation's address: no real handle (another live allocation) can have it.
    let handle = Box::into_raw(Box::new(0u8)) as usize;
    standins().push(Standin {
        handle,
        graph: graph as usize,
        exec: 0,
        launches: 0,
    });
    LIVE.fetch_add(1, Ordering::Relaxed);
    tracing::warn!(
        device,
        "CUDA graph instantiation out of memory: this step shape runs without a CUDA graph \
         (slower) until an instantiation works"
    );
    // SAFETY: the caller's out pointer.
    unsafe { *exec = handle as Exec };
    SUCCESS
}

/// ggml-cuda's `cudaGraphLaunch`: a stand-in handle's graph replays its nodes on `stream`
/// (every [`super::RETRY_EVERY`] launches it tries the instantiation again).
///
/// # Safety
///
/// As `cudaGraphLaunch`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __wrap_cudaGraphLaunch(exec: Exec, stream: Stream) -> c_int {
    if LIVE.load(Ordering::Relaxed) == 0 {
        // SAFETY: the caller's arguments, passed on.
        return unsafe { __real_cudaGraphLaunch(exec, stream) };
    }
    let (graph, real) = {
        let mut list = standins();
        let found = list.iter().position(|s| s.handle == exec as usize);
        let Some(i) = found else {
            drop(list);
            // SAFETY: as above.
            return unsafe { __real_cudaGraphLaunch(exec, stream) };
        };
        let s = &mut list[i];
        s.launches += 1;
        if s.exec == 0 && retry_now(s.launches) {
            let mut e: Exec = std::ptr::null_mut();
            // SAFETY: the graph ggml holds; a new executable graph of it, ours.
            if unsafe { __real_cudaGraphInstantiate(&mut e, s.graph as Graph, 0) } == SUCCESS {
                s.exec = e as usize;
                tracing::info!("CUDA graph instantiated again: the step shape runs as a graph");
            } else {
                // SAFETY: clears the error just returned.
                unsafe { cudaGetLastError() };
            }
        }
        (s.graph as Graph, s.exec as Exec)
    };
    if !real.is_null() {
        // SAFETY: our executable graph of the graph ggml holds.
        return unsafe { __real_cudaGraphLaunch(real, stream) };
    }
    let Some(d) = driver() else {
        return OUT_OF_MEMORY;
    };
    // SAFETY: the graph ggml holds and its stream.
    match unsafe { replay(d, graph, stream) } {
        Ok(()) => SUCCESS,
        Err(e) => {
            tracing::error!(error = %e, "a step without its CUDA graph failed");
            e.code
        }
    }
}

/// ggml-cuda's `cudaGraphExecUpdate`: a stand-in handle takes the new graph (its executable
/// graph, if any, updated as the call asks).
///
/// # Safety
///
/// As `cudaGraphExecUpdate`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __wrap_cudaGraphExecUpdate(
    exec: Exec,
    graph: Graph,
    info: *mut c_int,
) -> c_int {
    if LIVE.load(Ordering::Relaxed) > 0 {
        let mut list = standins();
        if let Some(s) = list.iter_mut().find(|s| s.handle == exec as usize) {
            if s.exec == 0 {
                // A graph its launches replay: only one they can (as checked at the
                // instantiation). Else the update fails, and ggml instantiates it anew.
                // SAFETY: a captured graph ggml holds.
                let ok = driver().is_some_and(|d| unsafe { replayable(d, graph) }.is_ok());
                if !ok {
                    tracing::warn!(
                        "a step without its CUDA graph took a graph it cannot replay: \
                         instantiated anew"
                    );
                    if !info.is_null() {
                        // SAFETY: as below: `cudaGraphExecUpdateError`.
                        unsafe { *info = 1 };
                    }
                    return UPDATE_FAILURE;
                }
            }
            s.graph = graph as usize;
            if s.exec != 0 {
                // SAFETY: our executable graph, updated to the graph ggml holds.
                return unsafe { __real_cudaGraphExecUpdate(s.exec as Exec, graph, info) };
            }
            if !info.is_null() {
                // SAFETY: the caller's `cudaGraphExecUpdateResultInfo`, its first field the
                // result: `cudaGraphExecUpdateSuccess`.
                unsafe { *info = 0 };
            }
            return SUCCESS;
        }
    }
    // SAFETY: the caller's arguments, passed on.
    unsafe { __real_cudaGraphExecUpdate(exec, graph, info) }
}

/// ggml-cuda's `cudaGraphExecDestroy`: a stand-in handle is dropped (with its executable
/// graph, if any).
///
/// # Safety
///
/// As `cudaGraphExecDestroy`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __wrap_cudaGraphExecDestroy(exec: Exec) -> c_int {
    if LIVE.load(Ordering::Relaxed) > 0 {
        let mut list = standins();
        if let Some(i) = list.iter().position(|s| s.handle == exec as usize) {
            let s = list.swap_remove(i);
            LIVE.fetch_sub(1, Ordering::Relaxed);
            drop(list);
            // SAFETY: the allocation the handle was made from, freed once.
            drop(unsafe { Box::from_raw(s.handle as *mut u8) });
            if s.exec != 0 {
                // SAFETY: our executable graph.
                return unsafe { __real_cudaGraphExecDestroy(s.exec as Exec) };
            }
            return SUCCESS;
        }
    }
    // SAFETY: the caller's handle, passed on.
    unsafe { __real_cudaGraphExecDestroy(exec) }
}

/// Gives the slots' shared VRAM back on GPU `device` (#1401) where they hold some: whether any
/// was.
fn give_back(device: c_int) -> bool {
    use crate::residency::cuda::{tp_tier_lending, tp_tier_reclaim};
    let Ok(device) = usize::try_from(device) else {
        return false;
    };
    if !tp_tier_lending() {
        return false;
    }
    match tp_tier_reclaim(Some(std::slice::from_ref(&device)), 0) {
        Ok(freed) => freed > 0,
        Err(e) => {
            tracing::warn!(device, error = %e, "KV slots: could not give shared VRAM back for a CUDA graph");
            false
        }
    }
}

/// A failed driver call of a replay.
struct Failed {
    code: c_int,
    what: &'static str,
}

impl std::fmt::Display for Failed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: CUDA error {}", self.what, self.code)
    }
}

fn ok(code: c_int, what: &'static str) -> Result<(), Failed> {
    if code == 0 {
        Ok(())
    } else {
        Err(Failed { code, what })
    }
}

/// `CUgraphNodeType`s a replay runs.
const KERNEL: c_uint = 0;
const MEMCPY: c_uint = 1;
const MEMSET: c_uint = 2;
const HOST: c_uint = 3;
const CHILD: c_uint = 4;
const EMPTY: c_uint = 5;
const WAIT_EVENT: c_uint = 6;
const EVENT_RECORD: c_uint = 7;
const BATCH_MEM_OP: c_uint = 12;

/// `CUDA_KERNEL_NODE_PARAMS_v2`.
#[repr(C)]
struct KernelParams {
    func: *mut c_void,
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared: c_uint,
    params: *mut *mut c_void,
    extra: *mut *mut c_void,
    kern: *mut c_void,
    #[allow(dead_code)]
    ctx: *mut c_void,
}

/// `CUDA_MEMSET_NODE_PARAMS`.
#[repr(C)]
struct MemsetParams {
    dst: u64,
    pitch: usize,
    value: c_uint,
    element: c_uint,
    width: usize,
    height: usize,
}

/// `CUDA_HOST_NODE_PARAMS`.
#[repr(C)]
struct HostParams {
    func: *mut c_void,
    data: *mut c_void,
}

/// `CUDA_BATCH_MEM_OP_NODE_PARAMS`.
#[repr(C)]
struct BatchParams {
    #[allow(dead_code)]
    ctx: *mut c_void,
    count: c_uint,
    ops: *mut c_void,
    flags: c_uint,
}

/// `CUDA_MEMCPY3D` (200 bytes on 64-bit hosts), room to spare.
type Memcpy3d = [u64; 32];

type R = c_int;

/// The driver calls a replay makes, all or none.
#[allow(clippy::type_complexity)]
struct Driver {
    nodes: unsafe extern "C" fn(Graph, *mut Node, *mut usize) -> R,
    edges: Edges,
    node_type: unsafe extern "C" fn(Node, *mut c_uint) -> R,
    kernel: unsafe extern "C" fn(Node, *mut KernelParams) -> R,
    kernel_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> R,
    launch: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Stream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> R,
    memset: unsafe extern "C" fn(Node, *mut MemsetParams) -> R,
    memset8: unsafe extern "C" fn(u64, u8, usize, Stream) -> R,
    memset16: unsafe extern "C" fn(u64, u16, usize, Stream) -> R,
    memset32: unsafe extern "C" fn(u64, c_uint, usize, Stream) -> R,
    memset2d8: unsafe extern "C" fn(u64, usize, u8, usize, usize, Stream) -> R,
    memset2d16: unsafe extern "C" fn(u64, usize, u16, usize, usize, Stream) -> R,
    memset2d32: unsafe extern "C" fn(u64, usize, c_uint, usize, usize, Stream) -> R,
    memcpy: unsafe extern "C" fn(Node, *mut Memcpy3d) -> R,
    copy: unsafe extern "C" fn(*const Memcpy3d, Stream) -> R,
    host: unsafe extern "C" fn(Node, *mut HostParams) -> R,
    launch_host: unsafe extern "C" fn(Stream, *mut c_void, *mut c_void) -> R,
    child: unsafe extern "C" fn(Node, *mut Graph) -> R,
    recorded: unsafe extern "C" fn(Node, *mut *mut c_void) -> R,
    record: unsafe extern "C" fn(*mut c_void, Stream) -> R,
    awaited: unsafe extern "C" fn(Node, *mut *mut c_void) -> R,
    wait: unsafe extern "C" fn(Stream, *mut c_void, c_uint) -> R,
    batch: unsafe extern "C" fn(Node, *mut BatchParams) -> R,
    batch_run: unsafe extern "C" fn(Stream, c_uint, *mut c_void, c_uint) -> R,
}

/// `cuGraphGetEdges_v2` (CUDA 12.3 on, with edge data), else the first `cuGraphGetEdges`.
#[derive(Clone, Copy)]
#[allow(clippy::type_complexity)]
enum Edges {
    V2(unsafe extern "C" fn(Graph, *mut Node, *mut Node, *mut c_void, *mut usize) -> R),
    V1(unsafe extern "C" fn(Graph, *mut Node, *mut Node, *mut usize) -> R),
}

impl Edges {
    /// The call's edges (`from`, `to` null: their count into `n`).
    ///
    /// # Safety
    ///
    /// As the driver call's.
    unsafe fn get(self, graph: Graph, from: *mut Node, to: *mut Node, n: *mut usize) -> R {
        // SAFETY: the caller's arguments, no edge data asked.
        unsafe {
            match self {
                Edges::V2(f) => f(graph, from, to, std::ptr::null_mut(), n),
                Edges::V1(f) => f(graph, from, to, n),
            }
        }
    }
}

#[allow(clippy::missing_transmute_annotations)]
fn driver() -> Option<&'static Driver> {
    static D: OnceLock<Option<Driver>> = OnceLock::new();
    D.get_or_init(|| {
        let find = |name: &CStr| {
            // SAFETY: a lookup in the symbols loaded already (libcuda is linked).
            let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
            (!p.is_null()).then_some(p)
        };
        macro_rules! sym {
            ($name:literal) => {
                // SAFETY: the driver symbol of that name has the signature of the field it
                // fills (cuda.h).
                unsafe { std::mem::transmute::<*mut c_void, _>(find($name)?) }
            };
        }
        Some(Driver {
            nodes: sym!(c"cuGraphGetNodes"),
            edges: match find(c"cuGraphGetEdges_v2") {
                // SAFETY: as in `sym!`.
                Some(p) => Edges::V2(unsafe { std::mem::transmute::<*mut c_void, _>(p) }),
                None => Edges::V1(sym!(c"cuGraphGetEdges")),
            },
            node_type: sym!(c"cuGraphNodeGetType"),
            kernel: sym!(c"cuGraphKernelNodeGetParams_v2"),
            kernel_function: sym!(c"cuKernelGetFunction"),
            launch: sym!(c"cuLaunchKernel"),
            memset: sym!(c"cuGraphMemsetNodeGetParams"),
            memset8: sym!(c"cuMemsetD8Async"),
            memset16: sym!(c"cuMemsetD16Async"),
            memset32: sym!(c"cuMemsetD32Async"),
            memset2d8: sym!(c"cuMemsetD2D8Async"),
            memset2d16: sym!(c"cuMemsetD2D16Async"),
            memset2d32: sym!(c"cuMemsetD2D32Async"),
            memcpy: sym!(c"cuGraphMemcpyNodeGetParams"),
            copy: sym!(c"cuMemcpy3DAsync_v2"),
            host: sym!(c"cuGraphHostNodeGetParams"),
            launch_host: sym!(c"cuLaunchHostFunc"),
            child: sym!(c"cuGraphChildGraphNodeGetGraph"),
            recorded: sym!(c"cuGraphEventRecordNodeGetEvent"),
            record: sym!(c"cuEventRecord"),
            awaited: sym!(c"cuGraphEventWaitNodeGetEvent"),
            wait: sym!(c"cuStreamWaitEvent"),
            batch: sym!(c"cuGraphBatchMemOpNodeGetParams"),
            batch_run: sym!(c"cuStreamBatchMemOp_v2"),
        })
    })
    .as_ref()
}

/// `graph`'s nodes in an order that keeps every dependency ([`topo_order`]).
///
/// # Safety
///
/// `graph` is a live CUDA graph.
unsafe fn ordered(d: &Driver, graph: Graph) -> Result<Vec<Node>, Failed> {
    let mut n = 0usize;
    // SAFETY: a count query, then the nodes into room for them.
    unsafe {
        ok(
            (d.nodes)(graph, std::ptr::null_mut(), &mut n),
            "cuGraphGetNodes",
        )?;
    }
    let mut nodes = vec![std::ptr::null_mut(); n];
    // SAFETY: as above.
    unsafe {
        ok(
            (d.nodes)(graph, nodes.as_mut_ptr(), &mut n),
            "cuGraphGetNodes",
        )?
    };
    nodes.truncate(n);
    let mut m = 0usize;
    let null: Node = std::ptr::null_mut();
    // SAFETY: as above, the edges.
    unsafe {
        ok(
            d.edges.get(graph, null.cast(), null.cast(), &mut m),
            "cuGraphGetEdges",
        )?
    };
    let (mut from, mut to) = (vec![null; m], vec![null; m]);
    // SAFETY: as above.
    unsafe {
        ok(
            d.edges
                .get(graph, from.as_mut_ptr(), to.as_mut_ptr(), &mut m),
            "cuGraphGetEdges",
        )?;
    }
    let index: std::collections::HashMap<usize, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, &p)| (p as usize, i))
        .collect();
    let at = |p: Node| index.get(&(p as usize)).copied().unwrap_or(usize::MAX);
    let edges: Vec<(usize, usize)> = (from.iter().zip(&to))
        .take(m)
        .map(|(&a, &b)| (at(a), at(b)))
        .collect();
    let order = topo_order(nodes.len(), &edges).ok_or(Failed {
        code: OUT_OF_MEMORY,
        what: "a CUDA graph's dependencies",
    })?;
    Ok(order.into_iter().map(|i| nodes[i]).collect())
}

/// Whether every node of `graph` (and of its child graphs) is of a kind [`replay`] runs.
///
/// # Safety
///
/// As [`ordered`].
unsafe fn replayable(d: &Driver, graph: Graph) -> Result<(), String> {
    // SAFETY: the caller's graph.
    for node in unsafe { ordered(d, graph) }.map_err(|e| e.to_string())? {
        let mut t: c_uint = 0;
        // SAFETY: a node of the graph.
        unsafe { ok((d.node_type)(node, &mut t), "cuGraphNodeGetType") }
            .map_err(|e| e.to_string())?;
        match t {
            CHILD => {
                let mut g: Graph = std::ptr::null_mut();
                // SAFETY: a child graph node; its graph, owned by the node.
                unsafe { ok((d.child)(node, &mut g), "cuGraphChildGraphNodeGetGraph") }
                    .map_err(|e| e.to_string())?;
                // SAFETY: as above.
                unsafe { replayable(d, g) }?;
            }
            KERNEL | MEMCPY | MEMSET | HOST | EMPTY | WAIT_EVENT | EVENT_RECORD | BATCH_MEM_OP => {}
            _ => return Err(format!("a node of kind {t}")),
        }
    }
    Ok(())
}

/// Runs `graph`'s nodes on `stream`, one after another in an order that keeps every
/// dependency: what launching an executable graph of it would run, each node its own launch.
///
/// # Safety
///
/// `graph` is a live CUDA graph of the current device's work, `stream` a stream of it.
unsafe fn replay(d: &Driver, graph: Graph, stream: Stream) -> Result<(), Failed> {
    // SAFETY: the caller's graph.
    for node in unsafe { ordered(d, graph) }? {
        let mut t: c_uint = 0;
        // SAFETY: each call reads a node of the graph of its kind and runs what it holds on
        // the caller's stream; the parameters stay the graph's (it outlives the launches).
        unsafe {
            ok((d.node_type)(node, &mut t), "cuGraphNodeGetType")?;
            match t {
                KERNEL => {
                    let mut p: KernelParams = std::mem::zeroed();
                    ok((d.kernel)(node, &mut p), "cuGraphKernelNodeGetParams")?;
                    if p.func.is_null() {
                        ok(
                            (d.kernel_function)(&mut p.func, p.kern),
                            "cuKernelGetFunction",
                        )?;
                    }
                    let [gx, gy, gz] = p.grid;
                    let [bx, by, bz] = p.block;
                    let r = (d.launch)(
                        p.func, gx, gy, gz, bx, by, bz, p.shared, stream, p.params, p.extra,
                    );
                    ok(r, "cuLaunchKernel")?;
                }
                MEMCPY => {
                    let mut p: Memcpy3d = [0; 32];
                    ok((d.memcpy)(node, &mut p), "cuGraphMemcpyNodeGetParams")?;
                    ok((d.copy)(&p, stream), "cuMemcpy3DAsync")?;
                }
                MEMSET => {
                    let mut p: MemsetParams = std::mem::zeroed();
                    ok((d.memset)(node, &mut p), "cuGraphMemsetNodeGetParams")?;
                    let (v, w, h) = (p.value, p.width, p.height);
                    let r = match (p.element, h <= 1) {
                        (1, true) => (d.memset8)(p.dst, v as u8, w, stream),
                        (2, true) => (d.memset16)(p.dst, v as u16, w, stream),
                        (4, true) => (d.memset32)(p.dst, v, w, stream),
                        (1, false) => (d.memset2d8)(p.dst, p.pitch, v as u8, w, h, stream),
                        (2, false) => (d.memset2d16)(p.dst, p.pitch, v as u16, w, h, stream),
                        (4, false) => (d.memset2d32)(p.dst, p.pitch, v, w, h, stream),
                        _ => OUT_OF_MEMORY,
                    };
                    ok(r, "cuMemsetAsync")?;
                }
                HOST => {
                    let mut p: HostParams = std::mem::zeroed();
                    ok((d.host)(node, &mut p), "cuGraphHostNodeGetParams")?;
                    ok((d.launch_host)(stream, p.func, p.data), "cuLaunchHostFunc")?;
                }
                CHILD => {
                    let mut g: Graph = std::ptr::null_mut();
                    ok((d.child)(node, &mut g), "cuGraphChildGraphNodeGetGraph")?;
                    replay(d, g, stream)?;
                }
                EVENT_RECORD => {
                    let mut e: *mut c_void = std::ptr::null_mut();
                    ok((d.recorded)(node, &mut e), "cuGraphEventRecordNodeGetEvent")?;
                    ok((d.record)(e, stream), "cuEventRecord")?;
                }
                WAIT_EVENT => {
                    let mut e: *mut c_void = std::ptr::null_mut();
                    ok((d.awaited)(node, &mut e), "cuGraphEventWaitNodeGetEvent")?;
                    ok((d.wait)(stream, e, 0), "cuStreamWaitEvent")?;
                }
                BATCH_MEM_OP => {
                    let mut p: BatchParams = std::mem::zeroed();
                    ok((d.batch)(node, &mut p), "cuGraphBatchMemOpNodeGetParams")?;
                    ok(
                        (d.batch_run)(stream, p.count, p.ops, p.flags),
                        "cuStreamBatchMemOp",
                    )?;
                }
                EMPTY => {}
                _ => {
                    return Err(Failed {
                        code: OUT_OF_MEMORY,
                        what: "a CUDA graph node of a kind a replay does not run",
                    });
                }
            }
        }
    }
    Ok(())
}
