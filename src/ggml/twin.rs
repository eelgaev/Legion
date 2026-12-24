//! A rewritten graph checked against the graph as built (#1446, `--graph-fuse-check`): for its
//! first runs both compute the same step from the same inputs and caches, and every bit of
//! their outputs and of the caches they write is compared.
//!
//! A rewrite ([`super::post_alloc::Relaid`]) registers the [`Twin`] of its graph once it is
//! planned. A run of that graph then goes: keep the inputs and the memory the graph may write;
//! run it as rewritten; put that memory back; give every tensor the metadata, order and place
//! it had as built, in a second compute buffer (the rewritten graph's may be too small); run
//! that; compare. Equal, the graph goes back to
//! its rewritten form, whose results are still in place, and the run counts as checked.
//! Different, it stays as built, with the results as built, and [`outcome`] says so.
//!
//! Each form of a checked step runs [`REPEATS`] times from the same start: directly, then as the
//! stage graphs record and replay it ([`super::stage_graph`]); every time must give the bits of
//! the first. And [`run_as_built`] turns the graphs that passed into their form as built, to
//! run on as any graph does, so that a long reply can be compared too.
//!
//! It copies the caches to the host and back several times a run: a tool to check a model
//! with, not a way to serve one.

use super::ffi;
use std::collections::HashSet;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

type T = *mut ffi::ggml_tensor;

/// Metadata of a tensor at one time.
type Meta = (T, ffi::ggml_tensor);

/// What it takes to run a rewritten graph as it was built.
pub(crate) struct Twin {
    graph: *mut ffi::ggml_cgraph,
    /// The nodes in their order, and the metadata of nodes and leafs, as built.
    order: Vec<T>,
    built: Vec<Meta>,
    /// Whether each of `built` lies in the compute buffer.
    moves: Vec<bool>,
    /// As rewritten: the node list when registered, the metadata at the first run.
    new_order: Vec<T>,
    now: Vec<Meta>,
    /// Where the compute buffer began when `built` was read.
    base: usize,
    what: String,
    left: usize,
    /// The buffer it runs in as built, while it does ([`run_as_built`]).
    second: Option<Scratch>,
}

/// Runs of each form of a checked step: directly, captured, replayed.
const REPEATS: usize = 3;

static AS_BUILT: AtomicBool = AtomicBool::new(false);

/// Runs the checked graphs as they were built from now on, or (`false`) as rewritten again.
pub fn run_as_built(on: bool) {
    AS_BUILT.store(on, Ordering::Relaxed);
}

// SAFETY: only pointers into a graph; whoever computes the graph uses them, one at a time.
unsafe impl Send for Twin {}

static TWINS: Mutex<Vec<Twin>> = Mutex::new(Vec::new());

/// Runs checked, runs that differed, runs that could not be checked, and what those said.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub checked: usize,
    /// Runs of checked graphs in their form as built ([`run_as_built`]).
    pub as_built: usize,
    /// Kinds of step checked.
    pub kinds: Vec<String>,
    pub different: Vec<String>,
    pub unchecked: Vec<String>,
}

static OUTCOME: Mutex<Outcome> = Mutex::new(Outcome {
    checked: 0,
    as_built: 0,
    kinds: Vec::new(),
    different: Vec::new(),
    unchecked: Vec::new(),
});

/// What the checks found so far.
pub fn outcome() -> Outcome {
    OUTCOME.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Counts a rewritten graph that cannot be checked.
pub(crate) fn cannot(why: &str) {
    note(|o| o.unchecked.push(why.to_string()));
}

fn note(f: impl FnOnce(&mut Outcome)) {
    f(&mut OUTCOME.lock().unwrap_or_else(|e| e.into_inner()));
}

/// Whether `t` lies in a compute buffer (its place belongs to a plan).
unsafe fn planned(t: T) -> bool {
    // SAFETY: the caller's: a live tensor.
    unsafe {
        let b = buffer(t);
        !b.is_null()
            && ffi::ggml_backend_buffer_get_usage(b)
                == ffi::ggml_backend_buffer_usage_GGML_BACKEND_BUFFER_USAGE_COMPUTE
    }
}

unsafe fn buffer(t: T) -> *mut ffi::ggml_backend_buffer {
    // SAFETY: the caller's: a live tensor.
    unsafe {
        match (*t).view_src.is_null() {
            true => (*t).buffer,
            false => (*(*t).view_src).buffer,
        }
    }
}

/// The one compute buffer the tensors of `all` lie in.
unsafe fn compute_buffer(all: &[T]) -> Result<*mut ffi::ggml_backend_buffer, String> {
    let mut found: *mut ffi::ggml_backend_buffer = std::ptr::null_mut();
    for &t in all {
        // SAFETY: the caller's: live tensors.
        unsafe {
            if planned(t) {
                let b = buffer(t);
                if !found.is_null() && b != found {
                    return Err("a compute buffer in parts".into());
                }
                found = b;
            }
        }
    }
    match found.is_null() {
        true => Err("no compute buffer".into()),
        false => Ok(found),
    }
}

impl Twin {
    /// The graph as built: call it before the rewrite, with the graph planned.
    ///
    /// # Safety
    /// A live, allocated graph.
    pub(crate) unsafe fn of(graph: *mut ffi::ggml_cgraph, runs: usize) -> Result<Self, String> {
        // SAFETY: the caller's.
        unsafe {
            let order = nodes(graph);
            let mut all = order.clone();
            all.extend(super::graph_uid::leafs(graph));
            let base = ffi::ggml_backend_buffer_get_base(compute_buffer(&all)?) as usize;
            Ok(Self {
                graph,
                order,
                built: all.iter().map(|&t| (t, std::ptr::read(t))).collect(),
                moves: all.iter().map(|&t| planned(t)).collect(),
                new_order: vec![],
                now: vec![],
                base,
                what: String::new(),
                left: runs,
                second: None,
            })
        }
    }

    /// Notes the graph as rewritten, before its first run: later passes over the allocated graph
    /// ([`super::post_alloc::run`]) are part of it.
    unsafe fn capture(&mut self) {
        // SAFETY: the caller's: a live graph.
        unsafe {
            self.new_order = nodes(self.graph);
            let mut all: Vec<T> = self.new_order.clone();
            all.extend(super::graph_uid::leafs(self.graph));
            let known: HashSet<T> = all.iter().copied().collect();
            all.extend(
                self.built
                    .iter()
                    .map(|m| m.0)
                    .filter(|t| !known.contains(t)),
            );
            self.now = all.iter().map(|&t| (t, std::ptr::read(t))).collect();
        }
    }

    /// A buffer for the graph as built.
    unsafe fn room(&self, backend: *mut ffi::ggml_backend) -> Option<Scratch> {
        let planned = self.built.iter().zip(&self.moves).filter(|(_, m)| **m);
        let end = planned.map(|((_, m), _)| m.data as usize - self.base + reach(m));
        let end = end.max().unwrap_or(0);
        // SAFETY: the caller's: a live backend.
        let room = unsafe { Scratch::new(ffi::ggml_backend_get_default_buffer_type(backend), end) };
        if room.is_none() {
            cannot(&format!(
                "{}: no memory for {} MiB more",
                self.what,
                end >> 20
            ));
        }
        room
    }

    /// The inputs that lie in the compute buffer, with their bytes now.
    unsafe fn inputs(&self) -> Vec<(T, Vec<u8>)> {
        // SAFETY: the caller's: a live, allocated graph.
        unsafe {
            super::graph_uid::leafs(self.graph)
                .iter()
                .copied()
                .filter(|&t| planned(t) && (*t).view_src.is_null())
                .map(|t| (t, bytes(t, ffi::ggml_nbytes(t))))
                .collect()
        }
    }

    /// Gives the graph its form as built, at the same offsets of `second`.
    unsafe fn as_built(&self, second: &Scratch) {
        // SAFETY: the caller's: a live graph nothing runs.
        unsafe {
            for ((t, m), moves) in self.built.iter().zip(&self.moves) {
                std::ptr::write(*t, std::ptr::read(m));
                if *moves {
                    (**t).data = (m.data as usize - self.base + second.base()) as *mut _;
                    if !m.buffer.is_null() {
                        (**t).buffer = second.0;
                    }
                }
            }
            refill(self.graph, &self.order);
        }
    }

    /// Gives the graph its rewritten form back.
    unsafe fn as_rewritten(&self) {
        // SAFETY: as above.
        unsafe {
            for (t, m) in &self.now {
                std::ptr::write(*t, std::ptr::read(m));
            }
            refill(self.graph, &self.new_order);
        }
    }

    /// Changes the form of a graph about to run, its inputs with it.
    unsafe fn turn(&mut self, backend: *mut ffi::ggml_backend, as_built: bool) {
        // SAFETY: the caller's: a live graph nothing runs.
        unsafe {
            let inputs = self.inputs();
            if as_built {
                let Some(second) = self.room(backend) else {
                    return;
                };
                self.as_built(&second);
                self.second = Some(second);
            } else {
                self.as_rewritten();
                self.second = None;
            }
            for (t, b) in &inputs {
                put(*t, b);
            }
        }
        // Recordings of the graph are compared with it in full again.
        super::stage_graph::kept_words::words_may_change();
    }

    /// Whether the graph is still the one it was at its first run.
    unsafe fn same(&self) -> bool {
        // SAFETY: the caller's: `self.graph` is live. Its nodes are compared as pointers first.
        unsafe {
            if self.second.is_some() {
                return nodes(self.graph) == self.order;
            }
            nodes(self.graph) == self.new_order
                && self
                    .now
                    .iter()
                    .all(|(t, m)| (**t).op == m.op && (**t).data == m.data && (**t).src == m.src)
        }
    }
}

unsafe fn nodes(g: *mut ffi::ggml_cgraph) -> Vec<T> {
    // SAFETY: the caller's.
    unsafe {
        (0..ffi::ggml_graph_n_nodes(g))
            .map(|i| ffi::ggml_graph_node(g, i))
            .collect()
    }
}

/// Puts `order` in `graph` in place of its nodes; its leafs stay in it, also those nobody
/// reads: an input a model does not use must have memory to be set.
///
/// # Safety
/// A live graph with room for them.
pub(crate) unsafe fn refill(graph: *mut ffi::ggml_cgraph, order: &[T]) {
    // SAFETY: the caller's.
    unsafe {
        let leafs = super::graph_uid::leafs(graph).to_vec();
        ffi::ggml_graph_clear(graph);
        for &t in order.iter().chain(&leafs) {
            ffi::ggml_build_forward_expand(graph, t);
        }
    }
}

/// Checks the graph's next runs against `twin`. The graph is rewritten and planned; `what`
/// names its kind of step.
///
/// # Safety
/// `twin` was made of this graph, which is live.
pub(crate) unsafe fn register(mut twin: Twin, what: &str) {
    // SAFETY: the caller's.
    twin.new_order = unsafe { nodes(twin.graph) };
    twin.what = what.to_string();
    let mut twins = TWINS.lock().unwrap_or_else(|e| e.into_inner());
    twins.retain(|t| t.graph != twin.graph);
    twins.push(twin);
}

/// The bytes of `t`'s values, row by row (what lies between the rows of a view is not its own).
unsafe fn values(t: T) -> Vec<u8> {
    // SAFETY: the caller's: a live tensor with memory; every row lies within it.
    unsafe {
        let m = &*t;
        let row = ffi::ggml_row_size(m.type_, m.ne[0]);
        if ffi::ggml_is_contiguous(t) {
            return bytes(t, ffi::ggml_nbytes(t));
        }
        let all = bytes(t, ffi::ggml_nbytes(t));
        let mut out = vec![];
        let size = ffi::ggml_type_size(m.type_);
        for k in 0..m.ne[3] as usize {
            for j in 0..m.ne[2] as usize {
                for i in 0..m.ne[1] as usize {
                    let at = i * m.nb[1] + j * m.nb[2] + k * m.nb[3];
                    if m.nb[0] == size {
                        out.extend(&all[at..at + row]);
                    } else {
                        for x in 0..m.ne[0] as usize {
                            out.extend(&all[at + x * m.nb[0]..][..size]);
                        }
                    }
                }
            }
        }
        out
    }
}

unsafe fn bytes(t: T, n: usize) -> Vec<u8> {
    let mut b = vec![0u8; n];
    // SAFETY: the caller's: `n` bytes of a live tensor with memory.
    unsafe { ffi::ggml_backend_tensor_get(t, b.as_mut_ptr().cast(), 0, n) };
    b
}

unsafe fn put(t: T, b: &[u8]) {
    // SAFETY: the caller's: `b` came from `t` or a tensor of its shape.
    unsafe { ffi::ggml_backend_tensor_set(t, b.as_ptr().cast(), 0, b.len()) };
}

/// Runs `g` with `compute`, checked if a [`Twin`] of it has runs left. `late`: an input is
/// still to be written while it runs, which cannot be repeated.
///
/// # Safety
/// As for computing `g`; nothing runs in its memory. `compute` waits for the end.
pub(crate) unsafe fn run<E: std::fmt::Display>(
    g: *mut ffi::ggml_cgraph,
    backend: *mut ffi::ggml_backend,
    late: bool,
    mut compute: impl FnMut() -> Result<(), E>,
) -> Option<Result<(), E>> {
    let mut twin = {
        let mut twins = TWINS.lock().unwrap_or_else(|e| e.into_inner());
        let i = twins.iter().position(|t| t.graph == g)?;
        twins.swap_remove(i)
    };
    // SAFETY: the caller's.
    unsafe {
        if twin.now.is_empty() {
            // One that was dropped without a run leaves its address to others, and its tensors
            // are gone: only the node list it was registered with is looked at.
            if nodes(g) != twin.new_order {
                return None;
            }
            twin.capture();
        } else if !twin.same() {
            // Another graph at the address of one that is gone.
            return None;
        }
        if twin.left == 0 {
            let to = AS_BUILT.load(Ordering::Relaxed);
            if to != twin.second.is_some() {
                ffi::ggml_backend_synchronize(backend);
                twin.turn(backend, to);
            }
            if twin.second.is_some() {
                note(|o| o.as_built += 1);
            }
            TWINS.lock().unwrap_or_else(|e| e.into_inner()).push(twin);
            return None;
        }
    }
    if late {
        note(|o| {
            o.unchecked
                .push(format!("{}: an input that comes late", twin.what))
        });
        return None;
    }
    // SAFETY: the caller's: the graph and all its tensors are live, and nothing else uses them.
    unsafe {
        let Some(second) = twin.room(backend) else {
            return None;
        };
        // An engine may only have queued the copies that fill the inputs.
        ffi::ggml_backend_synchronize(backend);
        let inputs = twin.inputs();
        // What a run may leave behind: static memory a node writes (a view of it, or its own
        // result placed there, as a recurrent state's), or that an op of Legion's reads and may
        // write. (Not the matmuls': those are weights.)
        let mut seen = HashSet::new();
        let mut kept: Vec<(T, Vec<u8>)> = vec![];
        for (t, m) in &twin.built {
            let views = [
                ffi::ggml_op_GGML_OP_NONE,
                ffi::ggml_op_GGML_OP_VIEW,
                ffi::ggml_op_GGML_OP_RESHAPE,
                ffi::ggml_op_GGML_OP_PERMUTE,
                ffi::ggml_op_GGML_OP_TRANSPOSE,
            ];
            let mut at = vec![];
            if !views.contains(&m.op) {
                at.push(if m.view_src.is_null() { *t } else { m.view_src });
            }
            if super::op_of(*t).is_some_and(|op| op.name != "fp8_mm") {
                at.extend(m.src.iter().filter(|s| !s.is_null()));
            }
            for mut root in at {
                while !(*root).view_src.is_null() {
                    root = (*root).view_src;
                }
                if !(*root).buffer.is_null() && !planned(root) && seen.insert(root) {
                    kept.push((root, bytes(root, ffi::ggml_nbytes(root))));
                }
            }
        }
        // Outputs: flagged, or read by no node.
        let read: HashSet<T> = twin.built.iter().flat_map(|(_, m)| m.src).collect();
        let outputs: Vec<T> = twin
            .built
            .iter()
            .take(twin.order.len())
            .filter(|(t, m)| {
                m.flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_OUTPUT as i32 != 0
                    || !read.contains(t)
            })
            .map(|m| m.0)
            .collect();
        // The same step again as recorded and replayed: from the same start, to the same bits.
        let unlike = std::cell::RefCell::new(vec![]);
        let again = |compute: &mut dyn FnMut() -> Result<(), E>,
                     form: &str,
                     first: &[Vec<u8>],
                     first_kept: &[Vec<u8>]|
         -> Result<(), E> {
            for run in 2..=REPEATS {
                for (t, b) in kept.iter().chain(&inputs) {
                    put(*t, b);
                }
                compute()?;
                let same = outputs.iter().zip(first).all(|(&t, f)| values(t) == *f)
                    && kept
                        .iter()
                        .zip(first_kept)
                        .all(|((t, b), f)| bytes(*t, b.len()) == *f);
                if !same {
                    unlike
                        .borrow_mut()
                        .push(format!("run {run} of the step {form}"));
                }
            }
            Ok(())
        };
        if let Err(e) = compute() {
            return Some(Err(e));
        }
        let ours: Vec<Vec<u8>> = outputs.iter().map(|&t| values(t)).collect();
        let ours_kept: Vec<Vec<u8>> = kept.iter().map(|(t, b)| bytes(*t, b.len())).collect();
        if let Err(e) = again(&mut compute, "fused", &ours, &ours_kept) {
            return Some(Err(e));
        }
        for (t, b) in &kept {
            put(*t, b);
        }
        twin.as_built(&second);
        for (t, b) in &inputs {
            put(*t, b);
        }
        if let Err(e) = compute() {
            return Some(Err(e));
        }
        let first: Vec<Vec<u8>> = outputs.iter().map(|&t| values(t)).collect();
        let first_kept: Vec<Vec<u8>> = kept.iter().map(|(t, b)| bytes(*t, b.len())).collect();
        if let Err(e) = again(&mut compute, "as built", &first, &first_kept) {
            return Some(Err(e));
        }
        let mut off = vec![];
        for (i, &t) in outputs.iter().enumerate() {
            let plain = &first[i];
            if *plain != ours[i] {
                let n = plain.iter().zip(&ours[i]).filter(|(a, b)| a != b).count();
                off.push(format!("output {} ({n} of {} bytes)", name(t), plain.len()));
            }
        }
        for (i, ((t, b), ours)) in kept.iter().zip(&ours_kept).enumerate() {
            let plain = &first_kept[i];
            if plain != ours {
                let n = plain.iter().zip(ours).filter(|(a, b)| a != b).count();
                off.push(format!("cache {} ({n} of {} bytes)", name(*t), b.len()));
            }
        }
        off.append(&mut unlike.borrow_mut());
        if !off.is_empty() {
            let more = off.len().saturating_sub(4);
            off.truncate(4);
            if more > 0 {
                off.push(format!("and {more} more"));
            }
            tracing::error!(
                "graph fuse check: BITS DIFFER from the plain graph's in {}: {}; it runs as built \
                 from here on",
                twin.what,
                off.join(", ")
            );
            // It stays as built, in the second buffer, for as long as the process.
            std::mem::forget(second);
            note(|o| {
                o.different
                    .push(format!("{}: {}", twin.what, off.join(", ")))
            });
            return Some(Ok(()));
        }
        twin.as_rewritten();
    }
    note(|o| {
        o.checked += 1;
        if !o.kinds.contains(&twin.what) {
            o.kinds.push(twin.what.clone());
        }
    });
    twin.left -= 1;
    if twin.left == 0 {
        tracing::info!("graph fuse check: {}: all bits equal", twin.what);
    }
    TWINS.lock().unwrap_or_else(|e| e.into_inner()).push(twin);
    Some(Ok(()))
}

/// Bytes of memory a tensor with this metadata takes.
fn reach(m: &ffi::ggml_tensor) -> usize {
    // SAFETY: only the metadata is read.
    unsafe { ffi::ggml_nbytes(m) }
}

/// A compute buffer of our own.
pub(crate) struct Scratch(*mut ffi::ggml_backend_buffer);

impl Scratch {
    unsafe fn new(buft: *mut ffi::ggml_backend_buffer_type, bytes: usize) -> Option<Self> {
        // SAFETY: the caller's: a live buffer type.
        unsafe {
            // (A little more: some kernels read whole blocks past a tensor's end.)
            let b = ffi::ggml_backend_buft_alloc_buffer(buft, bytes + 4096);
            if b.is_null() {
                return None;
            }
            ffi::ggml_backend_buffer_set_usage(
                b,
                ffi::ggml_backend_buffer_usage_GGML_BACKEND_BUFFER_USAGE_COMPUTE,
            );
            Some(Self(b))
        }
    }

    fn base(&self) -> usize {
        // SAFETY: a live buffer.
        unsafe { ffi::ggml_backend_buffer_get_base(self.0) as usize }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        // SAFETY: ours, freed once; nothing points into it any more.
        unsafe { ffi::ggml_backend_buffer_free(self.0) }
    }
}

unsafe fn name(t: T) -> String {
    // SAFETY: the caller's: a live tensor, its name a C string.
    unsafe { std::ffi::CStr::from_ptr((*t).name.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}
