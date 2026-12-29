use super::*;

// Buffers: the cache pool, the weights, the target's and the head's compute buffers.
const POOL: usize = 0x1000;
const WEIGHTS: usize = 0x2000;
const TARGET: usize = 0x3000;
const HEAD: usize = 0x4000;

const VERIFY: u64 = 1;
const TAKE_IN: u64 = 2;
const DRAFT: u64 = 3;

fn resident(serial: u64) -> &'static [usize] {
    match serial {
        VERIFY => &[POOL, TARGET],
        _ => &[POOL, HEAD],
    }
}

fn used(serial: u64) -> &'static [usize] {
    match serial {
        VERIFY => &[POOL, WEIGHTS, TARGET],
        _ => &[POOL, WEIGHTS, HEAD],
    }
}

#[test]
fn a_graph_never_initialized_is_not_valid() {
    let s = State::default();
    assert!(!s.valid(VERIFY));
}

#[test]
fn graphs_initialized_together_stay_valid_across_each_others_computes() {
    let mut s = State::default();
    for g in [VERIFY, TAKE_IN, DRAFT] {
        s.init(g, resident(g));
    }
    // Steps of verify, take-in, two draft passes: rebuilds only clear the spare containers.
    for _ in 0..3 {
        for g in [VERIFY, TAKE_IN, DRAFT, DRAFT] {
            assert!(s.valid(g), "graph {g}");
            s.computed(Some((g, used(g))));
        }
    }
}

#[test]
fn an_initialization_after_a_rebuild_drops_the_others() {
    let mut s = State::default();
    s.init(VERIFY, resident(VERIFY));
    s.init(TAKE_IN, resident(TAKE_IN));
    s.computed(Some((VERIFY, used(VERIFY))));
    assert!(s.valid(TAKE_IN));
    // A new head graph built after that rebuild: the pool switches container.
    s.init(DRAFT, resident(DRAFT));
    assert!(s.valid(DRAFT));
    assert!(!s.valid(VERIFY));
    assert!(!s.valid(TAKE_IN));
}

#[test]
fn initializations_without_a_rebuild_between_share_the_container() {
    let mut s = State::default();
    s.init(VERIFY, resident(VERIFY));
    s.computed(Some((VERIFY, used(VERIFY))));
    s.init(TAKE_IN, resident(TAKE_IN));
    s.init(VERIFY, resident(VERIFY));
    assert!(s.valid(TAKE_IN));
    assert!(s.valid(VERIFY));
}

#[test]
fn a_plain_graph_drops_every_kept_graph() {
    let mut s = State::default();
    s.init(VERIFY, resident(VERIFY));
    s.computed(None);
    assert!(!s.valid(VERIFY));
}

#[test]
fn a_rebuild_over_unrelated_buffers_keeps_a_graph() {
    let mut s = State::default();
    s.init(VERIFY, resident(VERIFY));
    s.computed(Some((DRAFT, &[HEAD][..])));
    s.init(TAKE_IN, &[HEAD]);
    assert!(s.valid(VERIFY));
}

#[test]
fn recent_keeps_the_last_distinct_graphs() {
    let mut s = State::default();
    for g in 0..(RECENT as u64 + 5) {
        s.computed(Some((g, &[][..])));
        s.computed(Some((g, &[][..])));
    }
    assert_eq!(s.recent.len(), RECENT);
    assert_eq!(s.recent.back(), Some(&(RECENT as u64 + 4)));
    s.computed(Some((5, &[][..])));
    assert_eq!(s.recent.back(), Some(&5));
    assert_eq!(s.recent.iter().filter(|&&g| g == 5).count(), 1);
    s.forget(5);
    assert!(!s.recent.contains(&5));
}

#[test]
fn active_graphs_are_those_computed_since_the_last_co_init_or_lately() {
    let mut s = State::default();
    s.computed(Some((VERIFY, used(VERIFY))));
    // Many computes of the prompt graph since.
    for _ in 0..ACTIVE {
        s.computed(Some((TAKE_IN, used(TAKE_IN))));
    }
    assert!(!s.active(VERIFY, s.last[&VERIFY]));
    assert!(s.active(TAKE_IN, s.computes));
    assert!(s.active(VERIFY, s.last[&VERIFY] - 1));
}

#[test]
fn only_the_buffers_whose_container_switched_are_stale() {
    let mut s = State::default();
    s.init(VERIFY, resident(VERIFY));
    assert_eq!(s.stale(VERIFY, resident(VERIFY)), Vec::<usize>::new());
    assert_eq!(s.stale(DRAFT, resident(DRAFT)), resident(DRAFT).to_vec());
    s.computed(Some((DRAFT, used(DRAFT))));
    s.init(DRAFT, resident(DRAFT));
    // The pool switched under the head's initialization; the target's own buffer did not.
    assert_eq!(s.stale(VERIFY, resident(VERIFY)), vec![POOL]);
    s.init(VERIFY, &[POOL]);
    assert!(s.valid(VERIFY));
    assert!(s.valid(DRAFT));
}

#[test]
fn pinned_verify_graphs_go_along_while_one_of_them_runs() {
    // Two verify depths of one sequence (both target graphs), the head's take-in and draft.
    const VERIFY4: u64 = 4;
    let mut s = State::default();
    for g in [VERIFY, VERIFY4, TAKE_IN, DRAFT] {
        s.computed(Some((g, used(g))));
    }
    // Many steps at the first depth since VERIFY4 last ran: it is not active.
    for _ in 0..ACTIVE {
        s.computed(Some((VERIFY, used(VERIFY))));
        s.computed(Some((DRAFT, used(DRAFT))));
    }
    s.co_at = s.computes;
    assert!(!s.active(VERIFY4, s.co_at));
    assert_eq!(s.companions(VERIFY, s.co_at), vec![DRAFT]);
    s.pin(VERIFY, 0);
    s.pin(VERIFY4, 0);
    let mut c = s.companions(VERIFY, s.co_at);
    c.sort_unstable();
    assert_eq!(c, vec![DRAFT, VERIFY4]);
    // From the head's graph too, since a pinned one is active.
    let mut c = s.companions(DRAFT, s.co_at);
    c.sort_unstable();
    assert_eq!(c, vec![VERIFY, VERIFY4]);
    // Valid ones are left as they are.
    s.init(VERIFY4, resident(VERIFY4));
    assert_eq!(s.companions(VERIFY, s.co_at), vec![DRAFT]);
    s.forget(VERIFY4);
    assert!(!s.pinned.contains_key(&VERIFY4));
}

#[test]
fn pinned_graphs_stay_behind_when_none_of_them_runs() {
    // Several sequences decoding: the one-sequence verify graphs are not dragged along.
    const VERIFY4: u64 = 4;
    const BATCH: u64 = 5;
    let mut s = State::default();
    s.computed(Some((VERIFY4, used(VERIFY))));
    s.pin(VERIFY4, 0);
    for _ in 0..ACTIVE {
        s.computed(Some((BATCH, used(VERIFY))));
        s.computed(Some((DRAFT, used(DRAFT))));
    }
    s.co_at = s.computes;
    let mut c = s.companions(BATCH, s.co_at);
    c.sort_unstable();
    assert_eq!(c, vec![DRAFT]);
}

#[test]
fn verify_graphs_of_earlier_chats_do_not_pile_up() {
    // Chat after chat, each with two draft depths' graphs of its own, all still kept (#1491).
    let mut s = State::default();
    let chat = |c: u64| [10 + 2 * c, 11 + 2 * c];
    for c in 0..8 {
        for _ in 0..ACTIVE {
            for g in chat(c) {
                s.pin(g, c);
                s.computed(Some((g, used(VERIFY))));
            }
            s.computed(Some((DRAFT, used(DRAFT))));
        }
        // A change of depth, or the head's graph made ready: this chat's graphs only, also
        // when the last co-initialization is long ago.
        let [a, b] = chat(c);
        assert_eq!(s.companions(a, 0), vec![b, DRAFT], "chat {c}");
        assert_eq!(s.companions(DRAFT, 0), vec![a, b], "chat {c}");
    }
    // Back at the first chat's context: all of its graphs go along again.
    let [a, b] = chat(0);
    s.pin(a, 0);
    let mut c = s.companions(a, s.computes);
    c.sort_unstable();
    assert_eq!(c, [&[DRAFT, b][..], &chat(7)].concat());
}

#[test]
fn a_co_initialization_forgets_dropped_graphs_of_any_family() {
    use crate::ggml::{ComputeAllocator, Context, KeptParts, device_by_kind, types};
    let cpu = device_by_kind(crate::ggml::DeviceKind::Cpu).unwrap();
    let backend = cpu.init().unwrap();
    let kept = || {
        let ctx = Context::new(8, 8);
        let parts = {
            let x = ctx.new_tensor(types::F32, &[8]).as_input();
            let y = ctx.scale_bias(x, 2.0, 1.0).as_output();
            let mut graph = ctx.new_graph(8);
            graph.expand(y);
            ctx.alloc_graph(&graph, ComputeAllocator::new(backend.buffer_type()))
                .unwrap();
            KeptParts::new(&graph, &[x, y])
        };
        // SAFETY: the graph reads no tensor outside its own context.
        unsafe { KeptGraph::new(ctx, parts) }
    };
    let (runs, idle) = (kept(), kept());
    // `idle` in the registry whatever `--meta-co-init` is; declared after it, so removed first.
    let entry = Entry {
        graph: NonNull::new(idle.graph().raw()).unwrap(),
        tensors: Vec::new(),
        resident: Vec::new(),
    };
    reg()
        .get_or_insert_with(HashMap::new)
        .insert(idle.serial(), entry);
    let _filed = Registration(Some(idle.serial()));

    let mut s = State::default();
    // Earlier chats' verify graphs and a prompt's, all dropped; no family of theirs runs again.
    let gone: Vec<u64> = (0..100).map(|i| u64::MAX - 1 - i).collect();
    for (&g, family) in gone.iter().zip(1..) {
        s.pin(g, family);
        s.init(g, resident(VERIFY));
        s.known.insert(g);
        s.computed(Some((g, used(VERIFY))));
    }
    s.solo(gone[0]);
    s.pin(idle.serial(), 1);
    s.computed(Some((idle.serial(), used(VERIFY))));
    s.pin(runs.serial(), 0);
    // SAFETY: no graph runs.
    unsafe { co_init(&mut s, &runs).unwrap() };
    let mut left: Vec<u64> = s.pinned.keys().copied().collect();
    left.sort_unstable();
    assert_eq!(left, vec![runs.serial(), idle.serial()]);
    for g in gone {
        assert!(!s.last.contains_key(&g) && !s.recs.contains_key(&g));
        assert!(!s.known.contains(&g) && !s.solo.contains(&g) && !s.recent.contains(&g));
    }
    // A live graph keeps its records, though its family does not run.
    assert!(s.last.contains_key(&idle.serial()) && s.recent.contains(&idle.serial()));
}

#[test]
fn a_verify_graph_of_another_family_goes_along_while_it_takes_turns() {
    // Near a padded length's end the depths' contexts differ: both keep running.
    const LONGER: u64 = 4;
    let mut s = State::default();
    for _ in 0..ACTIVE {
        for (g, family) in [(VERIFY, 0), (LONGER, 1)] {
            s.pin(g, family);
            s.computed(Some((g, used(VERIFY))));
        }
    }
    s.pin(VERIFY, 0);
    assert_eq!(s.companions(VERIFY, s.computes), vec![LONGER]);
    // Past it, the shorter one stays behind.
    for _ in 0..ACTIVE {
        s.pin(LONGER, 1);
        s.computed(Some((LONGER, used(VERIFY))));
    }
    assert_eq!(s.companions(LONGER, 0), Vec::<u64>::new());
}

#[test]
fn a_prompt_graph_is_never_a_companion_and_gets_the_steps_graphs() {
    // A prompt step's graph (solo) after a reply's steps: the step's graphs go along with it,
    // it never goes along with them.
    const PROMPT: u64 = 6;
    let mut s = State::default();
    s.solo(PROMPT);
    for g in [VERIFY, TAKE_IN, DRAFT] {
        s.init(g, resident(g));
    }
    for _ in 0..ACTIVE {
        for g in [VERIFY, TAKE_IN, DRAFT] {
            s.computed(Some((g, used(g))));
        }
    }
    // Its initialization after those rebuilds drops the others.
    s.init(PROMPT, resident(VERIFY));
    s.computed(Some((PROMPT, used(VERIFY))));
    let mut c = s.companions(PROMPT, s.co_at);
    c.sort_unstable();
    assert_eq!(c, vec![VERIFY, TAKE_IN, DRAFT]);
    // Initialized behind its launch: they stay valid through the next steps.
    for g in c {
        s.init(g, resident(g));
    }
    for g in [VERIFY, TAKE_IN, DRAFT] {
        assert!(s.valid(g), "graph {g}");
        s.computed(Some((g, used(g))));
    }
    // And the prompt graph, dropped meanwhile, is never initialized with them.
    assert!(!s.valid(PROMPT));
    s.init(TAKE_IN, resident(TAKE_IN));
    assert!(!s.companions(VERIFY, 0).contains(&PROMPT));
}

#[test]
fn forgetting_a_solo_graph_drops_its_wait() {
    const PROMPT: u64 = 6;
    let mut s = State::default();
    s.solo(PROMPT);
    s.behind = Some(PROMPT);
    assert!(s.behind(PROMPT));
    s.forget(PROMPT);
    assert!(!s.behind(PROMPT));
    assert!(!s.solo.contains(&PROMPT));
}

#[test]
fn a_companion_can_drop_the_graph_made_ready_which_is_initialized_again() {
    // #1400: two target graphs in the target's shared compute buffer (a decode graph and a
    // verify graph of another shape), the step's last compute the verify graph's.
    const DECODE: u64 = 7;
    let mut s = State::default();
    s.init(VERIFY, resident(VERIFY));
    s.init(DECODE, resident(VERIFY));
    s.computed(Some((VERIFY, used(VERIFY))));
    // A head graph built since: the pool switched, the target's buffer only has a rebuild
    // pending.
    s.init(DRAFT, resident(DRAFT));
    assert_eq!(s.stale(VERIFY, resident(VERIFY)), vec![POOL]);
    // `co_init` of the verify graph: its stale buffer, then the decode graph as a companion.
    s.init(VERIFY, &[POOL]);
    assert!(s.valid(VERIFY));
    // Stale in the pool; its nodes in the target's buffer read the pool's views, so that
    // buffer is initialized again whole too (`KeptGraph::reinit_raw`).
    assert_eq!(s.stale(DECODE, resident(VERIFY)), vec![POOL]);
    s.init(DECODE, &[POOL, TARGET]);
    // The companion switched the target's buffer: the verify graph's tensors there are gone,
    // and only that buffer is initialized again (`init_again`), with no switch.
    assert!(!s.valid(VERIFY));
    assert_eq!(s.stale(VERIFY, resident(VERIFY)), vec![TARGET]);
    s.init(VERIFY, &[TARGET]);
    assert!(s.valid(VERIFY));
    assert!(s.valid(DECODE));
}

#[test]
fn on_by_default_on_a_meta_device_only() {
    // #1361: `--tp` on one machine (a meta device) turns it on when no flag is given; a load
    // without one sets nothing (it stays off from the start, or on from a meta load).
    assert_eq!(default_set(None, true), Some(true));
    assert_eq!(default_set(None, false), None);
    // `--no-meta-co-init` opts out under `--tp`; `--meta-co-init` is taken as given.
    assert_eq!(default_set(Some(false), true), Some(false));
    assert_eq!(default_set(Some(false), false), Some(false));
    assert_eq!(default_set(Some(true), true), Some(true));
    assert_eq!(default_set(Some(true), false), Some(true));
}
