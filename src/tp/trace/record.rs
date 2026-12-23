//! The tracer: the graphs Legion's builders make, copied node by node as the CPU backend is
//! about to run them, with the bytes of every leaf (weights, states, inputs).

use std::cell::RefCell;
use std::collections::HashMap;

use crate::ggml::ffi;

pub type Op = ffi::ggml_op;

/// One tensor of a traced graph.
#[derive(Clone)]
pub struct Node {
    pub name: String,
    pub op: Op,
    /// The name of an external op ([`crate::ggml::external`]).
    pub ext: Option<&'static str>,
    pub ty: ffi::ggml_type,
    pub ne: [i64; 4],
    pub nb: [usize; 4],
    pub src: Vec<Option<usize>>,
    /// The tensor whose memory this one is a view of, and the byte offset in it.
    pub view: Option<(usize, usize)>,
    pub params: Vec<i32>,
}

/// Traced graphs, one after another. `nodes` are in execution order, leaves before their first
/// reader. A leaf that one graph left as the next one found it (a weight, a state) is one node.
#[derive(Clone, Default)]
pub struct Trace {
    pub nodes: Vec<Node>,
    /// Bytes of every leaf before the first graph that reads it ran.
    pub leaves: HashMap<usize, Vec<u8>>,
    /// Every graph's last node and its bytes, as the CPU backend computed them.
    pub outputs: Vec<(usize, Vec<u8>)>,
}

#[derive(Default)]
struct Recorder {
    trace: Trace,
    /// The leaves seen, by address, and their bytes after the last graph.
    kept: HashMap<usize, (usize, Vec<u8>)>,
    /// The current graph's tensors, by address.
    ids: HashMap<usize, usize>,
}

thread_local! {
    static SEEN: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// Runs `f` and returns the graphs this thread's backends computed meanwhile.
pub fn record(f: impl FnOnce()) -> Trace {
    SEEN.with(|s| *s.borrow_mut() = Some(Recorder::default()));
    f();
    let mut t = SEEN.with(|s| s.borrow_mut().take()).unwrap().trace;
    t.whole_copies();
    t
}

/// Called with each graph before it runs.
///
/// # Safety
/// `g` is an allocated graph in host memory.
pub unsafe fn before(g: *mut ffi::ggml_cgraph) {
    SEEN.with(|s| {
        if let Some(r) = s.borrow_mut().as_mut() {
            r.ids.clear();
            for t in nodes(g) {
                // SAFETY: the caller's.
                unsafe { r.visit(t) };
            }
        }
    });
}

/// Called with each graph after it ran.
///
/// # Safety
/// As for [`before`].
pub unsafe fn after(g: *mut ffi::ggml_cgraph) {
    SEEN.with(|s| {
        if let Some(r) = s.borrow_mut().as_mut()
            && let Some(last) = nodes(g).last()
        {
            // SAFETY: the caller's.
            let out = (r.ids[&(last as usize)], unsafe { bytes(last) });
            r.trace.outputs.push(out);
            for (&at, &i) in r.ids.iter().filter(|x| r.trace.leaves.contains_key(x.1)) {
                // SAFETY: the caller's.
                (r.kept).insert(at, (i, unsafe { bytes(at as *const ffi::ggml_tensor) }));
            }
        }
    });
}

fn nodes(g: *mut ffi::ggml_cgraph) -> impl Iterator<Item = *const ffi::ggml_tensor> {
    // SAFETY: called with live graphs only.
    let n = unsafe { ffi::ggml_graph_n_nodes(g) } as usize;
    (0..n).map(move |i| unsafe { *ffi::ggml_graph_nodes(g).add(i) } as *const _)
}

unsafe fn bytes(t: *const ffi::ggml_tensor) -> Vec<u8> {
    unsafe {
        if (*t).data.is_null() {
            return Vec::new();
        }
        std::slice::from_raw_parts((*t).data as *const u8, ffi::ggml_nbytes(t)).to_vec()
    }
}

impl Recorder {
    /// Adds `t` (its sources and the tensor it views first) and returns its index.
    ///
    /// # Safety
    /// `t` is a tensor of a live graph in host memory.
    unsafe fn visit(&mut self, t: *const ffi::ggml_tensor) -> usize {
        if let Some(&i) = self.ids.get(&(t as usize)) {
            return i;
        }
        // SAFETY: the caller's, as its sources and what it views are.
        let n = unsafe { &*t };
        let src: Vec<Option<usize>> = (n.src.iter())
            // A cast has itself as its second source.
            .map(|&s| (!s.is_null() && s as *const _ != t).then(|| unsafe { self.visit(s) }))
            .collect();
        let view =
            (!n.view_src.is_null()).then(|| (unsafe { self.visit(n.view_src) }, n.view_offs));
        let leaf = n.op == ffi::ggml_op_GGML_OP_NONE && view.is_none();
        let data = leaf.then(|| unsafe { bytes(t) });
        if let Some((i, was)) = self.kept.get(&(t as usize))
            && data.as_ref() == Some(was)
            && self.trace.nodes[*i].ne == n.ne
        {
            self.ids.insert(t as usize, *i);
            return *i;
        }
        let i = self.trace.nodes.len();
        self.trace.leaves.extend(data.map(|d| (i, d)));
        self.trace.nodes.push(Node {
            // SAFETY: ggml's names end with a zero.
            name: unsafe { std::ffi::CStr::from_ptr(n.name.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
            op: n.op,
            ext: unsafe { crate::ggml::op_of(t) }.map(|o| o.name),
            ty: n.type_,
            ne: n.ne,
            nb: n.nb,
            src,
            view,
            params: n.op_params.to_vec(),
        });
        self.ids.insert(t as usize, i);
        i
    }
}

impl Trace {
    /// Undoes splits of a copy's dims that neither the tensor it reads nor the one it writes
    /// has: rows copied as two halves because a GPU does that faster. A rank halves its own.
    fn whole_copies(&mut self) {
        let mut readers = vec![0; self.nodes.len()];
        for &s in self.nodes.iter().flat_map(|n| n.src.iter().flatten()) {
            readers[s] += 1;
        }
        for i in 0..self.nodes.len() {
            let n = &self.nodes[i];
            let (ffi::ggml_op_GGML_OP_CPY, [Some(a), Some(b), ..]) = (n.op, &n.src[..]) else {
                continue;
            };
            let (a, b) = (*a, *b);
            if readers[a] != 1 || readers[b] != 1 || readers[i] != 0 {
                continue;
            }
            // Dim `d` and the next are one in the memory of both.
            let split = |d: usize| {
                [a, b].iter().all(|&x| {
                    let x = &self.nodes[x];
                    let Some((root, _)) = x.view else {
                        return false;
                    };
                    let next = x.nb[d + 1];
                    x.ne[d] > 1
                        && x.ne[d + 1] > 1
                        && next == x.nb[d] * x.ne[d] as usize
                        && !self.nodes[root].nb.contains(&next)
                })
            };
            if self.nodes[a].ne != self.nodes[b].ne {
                continue;
            }
            if let Some(d) = (0..3).find(|&d| split(d)) {
                for x in [a, b, i] {
                    let x = &mut self.nodes[x];
                    x.ne[d] *= x.ne[d + 1];
                    x.ne[d + 1..].rotate_left(1);
                    x.ne[3] = 1;
                    x.nb[d + 1..].rotate_left(1);
                    x.nb[3] = x.nb[2] * x.ne[2] as usize;
                }
            }
        }
    }
}

/// ggml's name of `op`.
pub fn op_name(op: Op) -> &'static str {
    // SAFETY: a static string of ggml's.
    unsafe { std::ffi::CStr::from_ptr(ffi::ggml_op_name(op)) }
        .to_str()
        .unwrap()
}
