//! The graph compiler (`legion serve --graph-fuse`, #1446; off by default): it looks at a decode
//! step's ggml graph, whatever model built it, and makes one kernel of ops ggml-cuda launches
//! one by one, written as PTX by Legion and compiled by the GPU's driver. The bits stay the
//! plain graph's.
//!
//! It runs as a relayout ([`crate::ggml::post_alloc::Relayout`]): the graph is planned as built,
//! the pass rewrites its nodes ([`find`]), and the graph is planned again. Where ggml-cuda would
//! then round an op left to it another way than before, the rewrite is undone and the graph runs
//! as built. A graph is left alone
//! when it is not a small step, when stage graphs are off (a kernel of ours between ggml's own
//! CUDA graphs would cut them), when it routes experts, or on a GPU nobody checked.
//!
//! Compute capability 7.5 (Turing) takes matvecs and small ops; 8.0 and later the small ops
//! alone, since ggml's matvec kernels differ there. 7.0 (V100) is refused until the tests have
//! passed on one ([`set_unchecked`]). Only a GTX 1660 Ti was measured.

use crate::ggml::post_alloc::{Relaid, Relayout};
use crate::ggml::{Context, ffi, twin};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

mod find;
mod float;
mod fp8;
mod launch;
mod matvec;
mod program;
mod ptx;
#[cfg(test)]
mod tests;

pub use launch::{checked, set_checks};

/// Most columns (tokens) of a step it takes.
const MAX_COLUMNS: i64 = 8;

static ON: AtomicBool = AtomicBool::new(false);

/// Turns the pass on or off for graphs allocated from now on.
pub fn set_enabled(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Whether to run on a GPU whose rounding nobody checked ([`set_unchecked`]).
static UNCHECKED: AtomicBool = AtomicBool::new(false);

/// Lets the pass run on compute capability 7.0 (V100). ggml's build leaves one rounding of its
/// Q4_K matvec to ptxas (`fd * d - fm * dmin`), and the kernels here round it as ptxas does for
/// 7.5; until the tests in `graph_fuse/tests.rs` pass on a V100, the bits there are a guess.
pub fn set_unchecked(on: bool) {
    UNCHECKED.store(on, Ordering::Relaxed);
}

/// Runs of every rewritten graph compared with the graph as built ([`set_check`]).
static CHECK: AtomicUsize = AtomicUsize::new(0);

/// Compares the first `runs` runs of every rewritten graph, bit for bit, with the graph as it
/// was built ([`crate::ggml::twin`], which counts the results).
pub fn set_check(runs: usize) {
    CHECK.store(runs, Ordering::Relaxed);
}

/// Groups left to ggml by name ([`set_skip`]).
static SKIP: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

/// Leaves the groups the log calls these names to ggml: to find one whose bits differ.
pub fn set_skip(names: Vec<String>) {
    *SKIP.lock().unwrap_or_else(|e| e.into_inner()) = names;
}

fn skipped(name: &str) -> bool {
    let names = SKIP.lock().unwrap_or_else(|e| e.into_inner());
    names.iter().any(|n| n == name)
}

/// The pass, and the relayout Legion's own graphs take ([`super::node_fuse::fold`]) where it
/// does not run.
pub(crate) const RELAYOUT: Relayout = Relayout { wants, rewrite };

use super::node_fuse::fold;

type T = *mut ffi::ggml_tensor;

/// # Safety
/// A live graph.
unsafe fn nodes(graph: *mut ffi::ggml_cgraph) -> Vec<T> {
    // SAFETY: the caller's.
    unsafe {
        let n = ffi::ggml_graph_n_nodes(graph) as usize;
        std::slice::from_raw_parts(ffi::ggml_graph_nodes(graph), n).to_vec()
    }
}

/// Why `graph` is left alone before looking closer, or `None`. Prompt steps say nothing.
///
/// # Safety
/// A live graph.
unsafe fn unfit(nodes: &[T]) -> Option<&'static str> {
    if !crate::ggml::stage_graph::enabled() {
        return Some("stage graphs are off");
    }
    if std::env::var_os("GGML_CUDA_DISABLE_FUSION").is_some() {
        return Some("ggml's fusions are off");
    }
    // SAFETY: the caller's.
    let op = |t: &T| unsafe { (**t).op };
    if nodes
        .iter()
        .any(|t| op(t) == ffi::ggml_op_GGML_OP_MUL_MAT_ID)
    {
        return Some("it routes experts");
    }
    None
}

/// A decode-sized graph: it multiplies weights, and no matmul has more than [`MAX_COLUMNS`].
///
/// # Safety
/// A live graph.
unsafe fn small_step(nodes: &[T]) -> bool {
    let mut any = false;
    for &t in nodes {
        // SAFETY: the caller's.
        unsafe {
            let ggmls = (*t).op == ffi::ggml_op_GGML_OP_MUL_MAT
                && (ffi::ggml_is_quantized((*(*t).src[0]).type_)
                    || (*(*t).src[0]).type_ == crate::ggml::types::BF16);
            if ggmls || crate::model::fp8::is_mul_mat(t) {
                any = true;
                if ffi::ggml_nrows((*t).src[1]) > MAX_COLUMNS {
                    return false;
                }
            }
        }
    }
    any
}

unsafe fn wants(graph: *mut ffi::ggml_cgraph, cuda: bool) -> bool {
    // SAFETY: the caller's.
    unsafe {
        if (fold::RELAYOUT.wants)(graph, cuda) {
            return true;
        }
        if !enabled() || !cuda {
            return false;
        }
        let nodes = nodes(graph);
        if !small_step(&nodes) {
            return false;
        }
        match unfit(&nodes) {
            Some(why) => {
                say(&format!("nothing fused, the plain graph runs: {why}"));
                false
            }
            None => true,
        }
    }
}

/// Lines said so far: one per kind of step, the first few.
static SAID: AtomicUsize = AtomicUsize::new(0);
static LAST: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn say(line: &str) {
    say_once(line, "");
}

/// Says `line` with `more` the first time `line` comes up.
fn say_once(line: &str, more: &str) {
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.iter().any(|l| l == line) {
        return;
    }
    last.push(line.to_string());
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        let gap = if more.is_empty() { "" } else { "; " };
        tracing::info!("graph fuse: {line}{gap}{more}");
    }
}

/// The lines said so far.
pub fn said() -> Vec<String> {
    LAST.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The rewritten graph as it was, and what must stay true of it.
struct Undo {
    order: Vec<T>,
    saved: Vec<(T, ffi::ggml_tensor)>,
    /// The new nodes' metadata, handed on by `Relaid::keep`.
    side: Context,
    /// The adds left to ggml that it rounds once with the multiply ahead of them.
    contracted: std::collections::HashSet<T>,
    left: std::collections::HashSet<T>,
    line: String,
    /// Where its kernels came from.
    loaded: String,
    /// Tensors that had memory for the engine to fill or read, and must have it again.
    touched: Vec<T>,
    /// For the check against the graph as built, if one is asked for.
    what: String,
    as_built: std::cell::RefCell<Option<Result<twin::Twin, String>>>,
}

unsafe fn rewrite(graph: *mut ffi::ggml_cgraph, cuda: bool) -> Option<Box<dyn Relaid>> {
    // SAFETY: the caller's throughout: a live graph with memory, none of whose nodes has run.
    unsafe {
        if (fold::RELAYOUT.wants)(graph, cuda) {
            if enabled() && small_step(&nodes(graph)) {
                say("nothing fused, the plain graph runs: another rewrite of Legion's takes it");
            }
            return (fold::RELAYOUT.rewrite)(graph, cuda);
        }
        let start = std::time::Instant::now();
        let old = nodes(graph);
        let device = old.iter().find_map(|&t| crate::ggml::cuda_device_of(t))?;
        let cc = crate::hw::per_device::compute_capability(device)?;
        if cc == 70 && !cfg!(test) && !UNCHECKED.load(Ordering::Relaxed) {
            say(
                "nothing fused, the plain graph runs: its tests have not passed on compute \
                 capability 7.0 yet",
            );
            return None;
        }
        // What the engine may touch besides the nodes' results: inputs, read or not, and outputs.
        let used: std::collections::HashSet<T> = old
            .iter()
            .flat_map(|&t| (*t).src)
            .filter(|s| !s.is_null())
            .collect();
        let touched: Vec<T> = crate::ggml::graph_leafs(graph)
            .iter()
            .chain(old.iter().filter(|t| {
                (***t).flags & ffi::ggml_tensor_flag_GGML_TENSOR_FLAG_OUTPUT as i32 != 0
                    || !used.contains(*t)
            }))
            .copied()
            .collect();
        let as_built = match CHECK.load(Ordering::Relaxed) {
            0 => None,
            runs => Some(twin::Twin::of(graph, runs)),
        };
        let saved: Vec<_> = old.iter().map(|&t| (t, std::ptr::read(t))).collect();
        let before = find::contracted(&old, &find::readers(&old));
        let plan = match find::plan(&old, cc) {
            Ok(p) => p,
            Err(why) => {
                for (t, was) in &saved {
                    std::ptr::write(*t, std::ptr::read(was));
                }
                say(&format!("nothing fused, the plain graph runs: {why}"));
                return None;
            }
        };
        if plan.order.len() + old.len() > ffi::ggml_graph_size(graph) as usize {
            for (t, was) in &saved {
                std::ptr::write(*t, std::ptr::read(was));
            }
            say("nothing fused, the plain graph runs: no room in the graph");
            return None;
        }
        twin::refill(graph, &plan.order);
        // Nothing a kernel replaced may come back through a reader the plan forgot.
        let back = nodes(graph)
            .iter()
            .any(|t| plan.gone.contains(t) && (**t).op != ffi::ggml_op_GGML_OP_VIEW);
        if back {
            for (t, was) in &saved {
                std::ptr::write(*t, std::ptr::read(was));
            }
            twin::refill(graph, &old);
            say("nothing fused, the plain graph runs: a replaced op is still read");
            return None;
        }
        let r = &plan.report;
        let list = |m: &std::collections::BTreeMap<String, usize>| {
            let l: Vec<_> = m.iter().map(|(k, n)| format!("{n} x {k}")).collect();
            if l.is_empty() {
                "nothing".into()
            } else {
                l.join(", ")
            }
        };
        let stored = crate::ptx_cache::counts();
        if let Err(why) = launch::load(&plan.kernels, device) {
            for (t, was) in &saved {
                std::ptr::write(*t, std::ptr::read(was));
            }
            twin::refill(graph, &old);
            // It would fail again at every new kind of step.
            set_enabled(false);
            say(&format!("off, the plain graph runs: {why}"));
            return None;
        }
        let now = crate::ptx_cache::counts();
        let line = format!(
            "steps of {} token(s) run {}; left to ggml: {}",
            r.columns.max(1),
            list(&r.made),
            list(&r.left),
        );
        let loaded = format!(
            "{} kernels, {} from the cache, {} compiled",
            plan.kernels.len(),
            now.0 - stored.0,
            now.1 - stored.1
        );
        tracing::debug!(
            "graph fuse: {} nodes rewritten to {} in {:.1} ms; {loaded}",
            old.len(),
            plan.order.len(),
            start.elapsed().as_secs_f64() * 1e3
        );
        // (An old output a kernel writes now is in the order too, as a view.)
        let left: std::collections::HashSet<T> = plan
            .order
            .iter()
            .copied()
            .filter(|t| !plan.gone.contains(t))
            .collect();
        Some(Box::new(Undo {
            order: old,
            saved,
            side: plan.side,
            contracted: before.intersection(&left).copied().collect(),
            left,
            line,
            loaded,
            touched,
            what: format!("steps of {} token(s)", r.columns.max(1)),
            as_built: std::cell::RefCell::new(as_built),
        }))
    }
}

impl Relaid for Undo {
    unsafe fn holds(&self, graph: *mut ffi::ggml_cgraph) -> bool {
        // SAFETY: the caller's.
        let now = unsafe { nodes(graph) };
        // SAFETY: as above; tensors of the graph.
        if let Err(why) = unsafe { self.whole(&now) } {
            say(&format!("nothing fused, the plain graph runs: {why}"));
            return false;
        }
        let mut same = find::contracted(&now, &find::readers(&now));
        same.retain(|t| self.left.contains(t));
        if same != self.contracted {
            say(&format!(
                "nothing fused, the plain graph runs: ggml would round {} adds once, not {}",
                same.len(),
                self.contracted.len()
            ));
            return false;
        }
        say_once(&self.line, &self.loaded);
        match self.as_built.take() {
            // SAFETY: made of this graph before the rewrite.
            Some(Ok(t)) => unsafe { twin::register(t, &self.what) },
            Some(Err(why)) => twin::cannot(&format!("{}: {why}", self.what)),
            None => {}
        }
        true
    }

    /// Undone, it runs where the plan as built put it: nothing is planned again that could fail.
    fn as_built(&self) -> bool {
        true
    }

    unsafe fn undo(&self, graph: *mut ffi::ggml_cgraph) {
        // SAFETY: the caller's; every node's own metadata put back as it was.
        unsafe {
            for (t, was) in &self.saved {
                std::ptr::write(*t, std::ptr::read(was));
            }
            twin::refill(graph, &self.order);
        }
    }

    fn keep(self: Box<Self>) -> Option<Context> {
        Some(self.side)
    }
}

impl Undo {
    /// Whether everything the engine or a kernel touches has the memory for it.
    ///
    /// # Safety
    /// The rewritten graph's nodes, planned.
    unsafe fn whole(&self, now: &[T]) -> Result<(), String> {
        // SAFETY: the caller's; `touched` are tensors of the same graph.
        unsafe {
            let bare = |t: T| {
                (*t).data.is_null()
                    || ((*t).buffer.is_null()
                        && ((*t).view_src.is_null() || (*(*t).view_src).buffer.is_null()))
            };
            if let Some(&t) = self.touched.iter().find(|&&t| bare(t)) {
                let name = std::ffi::CStr::from_ptr((*t).name.as_ptr()).to_string_lossy();
                return Err(format!("`{name}` would have no memory"));
            }
            now.iter().try_for_each(|&t| launch::fits(&*t))
        }
    }
}
