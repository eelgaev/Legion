//! The wrappers of ggml-cuda's CUDA graph calls (see the parent module); GNU ld `--wrap` sends
//! every reference to `cudaGraphInstantiate`, `cudaGraphLaunch`, `cudaGraphExecUpdate` and
//! `cudaGraphExecDestroy` here and `__real_*` to the CUDA runtime's.

use std::ffi::{CStr, c_int, c_uint, c_void};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::{retry_now, topo_order};

#[cfg(test)]
mod tests;

type Graph = *mut c_void;
type Exec = *mut c_void;
type Stream = *mut c_void;
type Node = *mut c_void;

/// `cudaSuccess`.
const SUCCESS: c_int = 0;
/// `cudaErrorMemoryAllocation` (`CUDA_ERROR_OUT_OF_MEMORY` has the same value).
const OUT_OF_MEMORY: c_int = 2;
/// `cudaErrorInvalidResourceHandle`.
const INVALID_HANDLE: c_int = 400;
/// `cudaErrorGraphExecUpdateFailure`: ggml-cuda then instantiates the graph anew.
const UPDATE_FAILURE: c_int = 910;

unsafe extern "C" {
    fn __real_cudaGraphInstantiate(exec: *mut Exec, graph: Graph, flags: u64) -> c_int;
    fn __real_cudaGraphLaunch(exec: Exec, stream: Stream) -> c_int;
    fn __real_cudaGraphExecUpdate(exec: Exec, graph: Graph, info: *mut c_int) -> c_int;
    fn __real_cudaGraphExecDestroy(exec: Exec) -> c_int;
    fn cudaGetLastError() -> c_int;
    fn cudaGetDevice(device: *mut c_int) -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
}

/// A graph ggml holds a stand-in handle for: the captured graph its launches replay (0 once the
/// handle is destroyed), the real executable graph once an instantiation worked again (0 until
/// then), the launches, and whether the graph has no node: its launches do nothing then.
struct Standin {
    graph: usize,
    exec: usize,
    launches: u64,
    empty: bool,
}

/// The stand-in handles ggml holds, and their count, read without the lock. The list's lock is
/// held for a lookup only. What a call does with a handle (an instantiation takes milliseconds)
/// it does under that handle's own lock: launches, updates and the destruction of one handle
/// follow each other, and another GPU's handles never wait for them.
static STANDINS: Mutex<Vec<(usize, Arc<Mutex<Standin>>)>> = Mutex::new(Vec::new());
static LIVE: AtomicUsize = AtomicUsize::new(0);

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// The stand-in `exec` is the handle of, if it is one.
fn standin(exec: Exec) -> Option<Arc<Mutex<Standin>>> {
    if LIVE.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let list = lock(&STANDINS);
    let found = list.iter().find(|(h, _)| *h == exec as usize);
    found.map(|(_, s)| s.clone())
}

/// Whether the current device has room for a graph ([`super::has_room`]); true if it cannot tell.
fn has_room() -> bool {
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: a plain query.
    let known = unsafe { cudaMemGetInfo(&mut free, &mut total) } == SUCCESS;
    !known || super::has_room(free)
}

/// `cudaGraphInstantiate`; the tests can have it find no memory.
///
/// # Safety
///
/// As `cudaGraphInstantiate`.
unsafe fn instantiate(exec: *mut Exec, graph: Graph, flags: u64) -> c_int {
    #[cfg(test)]
    if tests::NO_MEMORY.with(|n| n.get()) {
        return OUT_OF_MEMORY;
    }
    // SAFETY: the caller's arguments, passed on.
    unsafe { __real_cudaGraphInstantiate(exec, graph, flags) }
}

/// ggml-cuda's `cudaGraphInstantiate` (#1401): out of memory, the graph gets a stand-in handle
/// whose launches replay its nodes ([`replay`]).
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
    // On a nearly full GPU the driver is asked only for a graph no launch can replay.
    // SAFETY: a captured graph ggml holds.
    let replays = || driver().is_some_and(|d| unsafe { replayable(d, graph) }.is_ok());
    if has_room() || !replays() {
        // SAFETY: the caller's arguments, passed on.
        let r = unsafe { instantiate(exec, graph, flags) };
        if r != OUT_OF_MEMORY {
            return r;
        }
        // SAFETY: clears the error just returned, so no later check of the last error sees it.
        unsafe { cudaGetLastError() };
    }
    let mut device: c_int = -1;
    // SAFETY: a plain query.
    unsafe { cudaGetDevice(&mut device) };
    let Some(d) = driver() else {
        tracing::error!(
            device,
            "CUDA graph instantiation out of memory, no driver calls to run it without"
        );
        return OUT_OF_MEMORY;
    };
    // SAFETY: a captured graph ggml holds.
    let kernels = match unsafe { replayable(d, graph) } {
        Ok(k) => k,
        Err(e) => {
            tracing::error!(device, error = %e, "CUDA graph instantiation out of memory, the graph cannot run without it");
            return OUT_OF_MEMORY;
        }
    };
    // A live allocation's address: no real handle (another live allocation) can have it.
    let handle = Box::into_raw(Box::new(0u8)) as usize;
    let new = Standin {
        graph: graph as usize,
        exec: 0,
        launches: 0,
        empty: kernels.nodes == 0,
    };
    lock(&STANDINS).push((handle, Arc::new(Mutex::new(new))));
    LIVE.fetch_add(1, Ordering::Relaxed);
    // Every shape of every step while the GPU stays full (thousands of lines, #1523). A graph of
    // no node or one runs no slower by itself: not said, and the next one that does is.
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let said = kernels.nodes > 1 && crate::ggml::gpu_full::due(&mut lock(&LAST));
    if said {
        tracing::warn!(
            device,
            nodes = kernels.nodes,
            kernels = kernels.all,
            cooperative = kernels.cooperative,
            "CUDA graph instantiation out of memory: this step shape runs without a CUDA graph \
         (slower) until an instantiation works (said at most every 10 s)"
        );
    }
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
    let Some(s) = standin(exec) else {
        // SAFETY: the caller's arguments, passed on.
        return unsafe { __real_cudaGraphLaunch(exec, stream) };
    };
    // Held to the end: no update or destruction of this handle in between.
    let mut s = lock(&s);
    if s.graph == 0 {
        return INVALID_HANDLE;
    }
    if s.empty {
        return SUCCESS;
    }
    s.launches += 1;
    if s.exec == 0 && retry_now(s.launches) && has_room() {
        let mut e: Exec = std::ptr::null_mut();
        // SAFETY: the graph ggml holds; a new executable graph of it, ours.
        if unsafe { instantiate(&mut e, s.graph as Graph, 0) } == SUCCESS {
            s.exec = e as usize;
            tracing::info!("CUDA graph instantiated again: the step shape runs as a graph");
        } else {
            // SAFETY: clears the error just returned.
            unsafe { cudaGetLastError() };
        }
    }
    if s.exec != 0 {
        // SAFETY: our executable graph of the graph ggml holds.
        return unsafe { __real_cudaGraphLaunch(s.exec as Exec, stream) };
    }
    let Some(d) = driver() else {
        return OUT_OF_MEMORY;
    };
    // SAFETY: the graph ggml holds and its stream.
    match unsafe { replay(d, s.graph as Graph, stream) } {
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
    if let Some(s) = standin(exec) {
        let mut s = lock(&s);
        if s.graph == 0 {
            return INVALID_HANDLE;
        }
        if s.exec == 0 {
            // A graph its launches replay: only one they can (as checked at the
            // instantiation). Else the update fails, and ggml instantiates it anew. So it does
            // where a graph without a node gets some: the GPU may have room for them.
            // SAFETY: a captured graph ggml holds.
            let new = driver().and_then(|d| unsafe { replayable(d, graph) }.ok());
            if new.is_none_or(|k| s.empty && k.nodes > 0) {
                if new.is_none() {
                    tracing::warn!(
                        "a step without its CUDA graph took a graph it cannot replay: \
                         instantiated anew"
                    );
                }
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
    if let Some(s) = standin(exec) {
        // Waits for a launch still working on it; one that comes later finds no graph.
        let mut s = lock(&s);
        let mut list = lock(&STANDINS);
        let Some(i) = list.iter().position(|(h, _)| *h == exec as usize) else {
            return INVALID_HANDLE;
        };
        list.swap_remove(i);
        LIVE.fetch_sub(1, Ordering::Relaxed);
        drop(list);
        // SAFETY: the allocation the handle was made from, freed once (the list held it).
        drop(unsafe { Box::from_raw(exec.cast::<u8>()) });
        s.graph = 0;
        if s.exec != 0 {
            // SAFETY: our executable graph, not used again.
            return unsafe { __real_cudaGraphExecDestroy(s.exec as Exec) };
        }
        return SUCCESS;
    }
    // SAFETY: the caller's handle, passed on.
    unsafe { __real_cudaGraphExecDestroy(exec) }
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

/// `CUlaunchAttributeID`s of a kernel node a replay looks at ([`KernelLaunch::read`]).
const COOPERATIVE: c_uint = 2;
const CLUSTER_DIMENSION: c_uint = 4;
const DEVICE_UPDATABLE: c_uint = 13;

/// `CUlaunchAttributeValue`: a 64-byte union; `cooperative` and `deviceUpdatable` are its first
/// int, `clusterDim` its first three unsigned ints.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
struct AttrValue([c_uint; 16]);

/// `CUlaunchAttribute`.
#[repr(C)]
struct LaunchAttr {
    id: c_uint,
    value: AttrValue,
}

/// `CUlaunchConfig`.
#[repr(C)]
struct LaunchConfig {
    grid: [c_uint; 3],
    block: [c_uint; 3],
    shared: c_uint,
    stream: Stream,
    attrs: *mut LaunchAttr,
    count: c_uint,
}

// cuda.h's layouts (CUDA 11.8 on).
const _: () = assert!(std::mem::size_of::<LaunchAttr>() == 72);
const _: () = assert!(std::mem::size_of::<LaunchConfig>() == 56);

/// `CUgraphEdgeData`: `from_port`, `to_port`, `type`, five reserved bytes.
type EdgeData = [u8; 8];
const _: () = assert!(std::mem::size_of::<EdgeData>() == 8);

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
    attribute: unsafe extern "C" fn(Node, c_uint, *mut AttrValue) -> R,
    launch_cooperative: unsafe extern "C" fn(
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
    ) -> R,
    /// CUDA 11.8 on; a driver without it launches no clusters.
    launch_ex: Option<
        unsafe extern "C" fn(
            *const LaunchConfig,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> R,
    >,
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
    V2(unsafe extern "C" fn(Graph, *mut Node, *mut Node, *mut EdgeData, *mut usize) -> R),
    V1(unsafe extern "C" fn(Graph, *mut Node, *mut Node, *mut usize) -> R),
}

impl Edges {
    /// `graph`'s edges, `(from, to)`.
    ///
    /// An edge's data (its ports and type) is read and dropped. It only loosens the dependency:
    /// after a programmatic dependent launch the later kernel may start before the earlier one
    /// ends. A replay runs each node after the whole one ahead of it, the default edge (zeroed
    /// data: full completion, memory visible), which is stronger than every other kind. The
    /// later kernel's own wait (`cudaGridDependencySynchronize`) then finds nothing to wait for.
    /// The data is asked for all the same: without room for it the driver refuses a graph that
    /// has any (`CUDA_ERROR_LOSSY_QUERY`).
    ///
    /// # Safety
    ///
    /// `graph` is a live CUDA graph.
    unsafe fn list(self, graph: Graph) -> Result<Vec<(Node, Node)>, Failed> {
        let mut n = 0usize;
        // SAFETY: a count query.
        let r = unsafe {
            match self {
                Edges::V2(f) => f(graph, null_mut(), null_mut(), null_mut(), &mut n),
                Edges::V1(f) => f(graph, null_mut(), null_mut(), &mut n),
            }
        };
        ok(r, "cuGraphGetEdges")?;
        // The driver refuses a list call that asks for none (CUDA error 1).
        if n == 0 {
            return Ok(Vec::new());
        }
        let (mut from, mut to) = (vec![null_mut(); n], vec![null_mut(); n]);
        let mut data: Vec<EdgeData> = vec![[0; 8]; n];
        // SAFETY: room for `n` edges in each list.
        let r = unsafe {
            match self {
                Edges::V2(f) => f(
                    graph,
                    from.as_mut_ptr(),
                    to.as_mut_ptr(),
                    data.as_mut_ptr(),
                    &mut n,
                ),
                Edges::V1(f) => f(graph, from.as_mut_ptr(), to.as_mut_ptr(), &mut n),
            }
        };
        ok(r, "cuGraphGetEdges")?;
        Ok(from.into_iter().zip(to).take(n).collect())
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
            attribute: sym!(c"cuGraphKernelNodeGetAttribute"),
            launch_cooperative: sym!(c"cuLaunchCooperativeKernel"),
            // SAFETY: as in `sym!`.
            launch_ex: find(c"cuLaunchKernelEx")
                .map(|p| unsafe { std::mem::transmute::<*mut c_void, _>(p) }),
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
    // The driver refuses a list call that asks for none (CUDA error 1).
    if n == 0 {
        return Ok(Vec::new());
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
    let index: std::collections::HashMap<usize, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, &p)| (p as usize, i))
        .collect();
    let at = |p: Node| index.get(&(p as usize)).copied().unwrap_or(usize::MAX);
    // SAFETY: the caller's graph.
    let edges = unsafe { d.edges.list(graph) }?;
    let edges: Vec<(usize, usize)> = edges.into_iter().map(|(a, b)| (at(a), at(b))).collect();
    let order = topo_order(nodes.len(), &edges).ok_or(Failed {
        code: OUT_OF_MEMORY,
        what: "a CUDA graph's dependencies",
    })?;
    Ok(order.into_iter().map(|i| nodes[i]).collect())
}

/// A kernel node as a replay launches it.
struct KernelLaunch {
    params: KernelParams,
    cooperative: bool,
    /// Blocks per cluster in each dimension; `None`: no clusters.
    cluster: Option<[c_uint; 3]>,
}

impl KernelLaunch {
    /// Kernel node `node`, with the launch attributes that change what the kernel computes:
    ///
    /// - cooperative: the whole grid is on the GPU at once and may sync across its blocks
    ///   (ggml's softmax over wide rows, gdn_mma's pipe kernel). Not readable: an error.
    /// - cluster dimension: which blocks share memory (`cluster_select`). Only a driver with
    ///   `cuLaunchKernelEx` can have launched one; not readable there: an error.
    /// - device updatable: another kernel rewrites the parameters in the executable graph, which
    ///   the captured graph does not see: an error. A driver that does not know the attribute
    ///   has no such node.
    ///
    /// The others a node can have may be dropped:
    ///
    /// - hints of where or when it runs: access policy window (what the L2 keeps), cluster
    ///   scheduling policy, preferred cluster dimension, NVLink-centric scheduling, priority;
    /// - memory sync domain and its map: which other kernels' writes a fence waits for. In one
    ///   common domain, the default, it waits for all of them;
    /// - shared memory mode, portable cluster size mode: which sizes a launch accepts. Without
    ///   them a launch is refused (an error), never run differently.
    ///
    /// Stream serialization, programmatic and completion events and the shared memory carveout
    /// belong to a launch, not to a node: a capture leaves at most an edge's data ([`Edges`]).
    ///
    /// # Safety
    ///
    /// `node` is a kernel node of a live graph.
    unsafe fn read(d: &Driver, node: Node) -> Result<Self, Failed> {
        let attribute = |id: c_uint, what: &'static str| {
            let mut v = AttrValue([0; 16]);
            // SAFETY: a kernel node; the driver writes the 64-byte union.
            ok(unsafe { (d.attribute)(node, id, &mut v) }, what).map(|()| v.0)
        };
        let cooperative = attribute(COOPERATIVE, "a kernel node's cooperative attribute")?[0] != 0;
        let mut cluster = None;
        if d.launch_ex.is_some() {
            let v = attribute(CLUSTER_DIMENSION, "a kernel node's cluster dimension")?;
            let dim = [v[0].max(1), v[1].max(1), v[2].max(1)];
            cluster = (dim != [1; 3]).then_some(dim);
        }
        if attribute(DEVICE_UPDATABLE, "").is_ok_and(|v| v[0] != 0) {
            return Err(Failed {
                code: OUT_OF_MEMORY,
                what: "a kernel node other kernels update",
            });
        }
        // SAFETY: plain data; then the node's parameters.
        let mut params: KernelParams = unsafe { std::mem::zeroed() };
        ok(
            unsafe { (d.kernel)(node, &mut params) },
            "cuGraphKernelNodeGetParams",
        )?;
        // `cuLaunchCooperativeKernel` takes its parameters as `kernelParams` only.
        if cooperative && !params.extra.is_null() {
            return Err(Failed {
                code: OUT_OF_MEMORY,
                what: "a cooperative kernel node with its parameters in `extra`",
            });
        }
        if params.func.is_null() {
            ok(
                // SAFETY: the node's kernel, for the current context.
                unsafe { (d.kernel_function)(&mut params.func, params.kern) },
                "cuKernelGetFunction",
            )?;
        }
        Ok(KernelLaunch {
            params,
            cooperative,
            cluster,
        })
    }

    /// Launches it on `stream`.
    ///
    /// # Safety
    ///
    /// The node [`KernelLaunch::read`] read is alive, `stream` a stream of its device.
    unsafe fn run(&self, d: &Driver, stream: Stream) -> Result<(), Failed> {
        let p = &self.params;
        let ([gx, gy, gz], [bx, by, bz]) = (p.grid, p.block);
        // SAFETY: the node's kernel, grid and parameters, which the graph owns.
        unsafe {
            match (self.cluster, d.launch_ex) {
                (Some([x, y, z]), Some(launch_ex)) => {
                    let mut dim = AttrValue([0; 16]);
                    dim.0[..3].copy_from_slice(&[x, y, z]);
                    let mut coop = AttrValue([0; 16]);
                    coop.0[0] = 1;
                    let mut attrs = [
                        LaunchAttr {
                            id: CLUSTER_DIMENSION,
                            value: dim,
                        },
                        LaunchAttr {
                            id: COOPERATIVE,
                            value: coop,
                        },
                    ];
                    let config = LaunchConfig {
                        grid: p.grid,
                        block: p.block,
                        shared: p.shared,
                        stream,
                        attrs: attrs.as_mut_ptr(),
                        count: if self.cooperative { 2 } else { 1 },
                    };
                    ok(
                        launch_ex(&config, p.func, p.params, p.extra),
                        "cuLaunchKernelEx",
                    )
                }
                (Some(_), None) => Err(Failed {
                    code: OUT_OF_MEMORY,
                    what: "a kernel on clusters without cuLaunchKernelEx",
                }),
                (None, _) if self.cooperative => ok(
                    (d.launch_cooperative)(
                        p.func, gx, gy, gz, bx, by, bz, p.shared, stream, p.params,
                    ),
                    "cuLaunchCooperativeKernel",
                ),
                (None, _) => ok(
                    (d.launch)(
                        p.func, gx, gy, gz, bx, by, bz, p.shared, stream, p.params, p.extra,
                    ),
                    "cuLaunchKernel",
                ),
            }
        }
    }
}

/// A graph's nodes, its kernel nodes, and the cooperative ones among them (child graphs' too).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Kernels {
    nodes: usize,
    all: usize,
    cooperative: usize,
}

/// The kernels of `graph` (and of its child graphs) if [`replay`] can run every node; else why not.
///
/// # Safety
///
/// As [`ordered`].
unsafe fn replayable(d: &Driver, graph: Graph) -> Result<Kernels, String> {
    let mut kernels = Kernels::default();
    // SAFETY: the caller's graph.
    for node in unsafe { ordered(d, graph) }.map_err(|e| e.to_string())? {
        let mut t: c_uint = 0;
        // SAFETY: a node of the graph.
        unsafe { ok((d.node_type)(node, &mut t), "cuGraphNodeGetType") }
            .map_err(|e| e.to_string())?;
        kernels.nodes += 1;
        match t {
            CHILD => {
                let mut g: Graph = std::ptr::null_mut();
                // SAFETY: a child graph node; its graph, owned by the node.
                unsafe { ok((d.child)(node, &mut g), "cuGraphChildGraphNodeGetGraph") }
                    .map_err(|e| e.to_string())?;
                // SAFETY: as above.
                let k = unsafe { replayable(d, g) }?;
                kernels.nodes += k.nodes;
                kernels.all += k.all;
                kernels.cooperative += k.cooperative;
            }
            KERNEL => {
                // SAFETY: a kernel node of the graph.
                let k = unsafe { KernelLaunch::read(d, node) }.map_err(|e| e.to_string())?;
                kernels.all += 1;
                kernels.cooperative += usize::from(k.cooperative);
            }
            MEMCPY | MEMSET | HOST | EMPTY | WAIT_EVENT | EVENT_RECORD | BATCH_MEM_OP => {}
            _ => return Err(format!("a node of kind {t}")),
        }
    }
    Ok(kernels)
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
                KERNEL => KernelLaunch::read(d, node)?.run(d, stream)?,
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
