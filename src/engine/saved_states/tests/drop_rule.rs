//! [`DropRule::Cost`] (#1515): which state goes when the slots are full.

use super::*;

/// `n` tokens of a text of its own.
fn text(id: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| id * 1_000_000 + i).collect()
}

fn slots(n: usize, rule: DropRule) -> SavedStates {
    SavedStates::new(n).dropping(rule)
}

/// Saves a prompt's end and its reply's, as a request does, each in a step of its own.
fn chat(s: &mut SavedStates, prompt: &[u32], reply: usize) {
    s.store(prompt, Kind::Anchor, None).unwrap();
    s.read(prompt);
    s.settle();
    let all = [prompt, &text(999, reply)].concat();
    let end = Kind::Reply {
        prompt_end: prompt.len(),
    };
    s.store(&all, end, None).unwrap();
    s.settle();
}

/// The example of the card: eight slots, a 100K chat, then seven 2K ones.
#[test]
fn a_long_chat_outlives_seven_short_ones() {
    for (rule, kept) in [(DropRule::Age, false), (DropRule::Cost, true)] {
        let mut s = slots(8, rule);
        let long = text(1, 100_000);
        chat(&mut s, &long, 200);
        for id in 2..=8 {
            chat(&mut s, &text(id, 2000), 200);
        }
        assert_eq!(s.contains(&long), kept, "{rule:?}");
    }
}

#[test]
fn an_abandoned_long_chat_goes_in_the_end() {
    let mut s = slots(8, DropRule::Cost);
    let long = text(1, 100_000);
    chat(&mut s, &long, 200);
    let mut n = 0;
    while s.contains(&long) {
        n += 1;
        assert!(n < 1000, "it never goes");
        chat(&mut s, &text(1 + n, 2000), 200);
    }
    assert!(n > 50, "gone after {n} short chats");
    // One that somebody returns to is worth its length again.
    let mut s = slots(8, DropRule::Cost);
    chat(&mut s, &long, 200);
    let next = [&long[..], &[7]].concat();
    for id in 2..2 * n {
        chat(&mut s, &text(id, 2000), 200);
        if id % 20 == 0 {
            assert!(found(&mut s, &next, usize::MAX, 1).is_some(), "chat {id}");
        }
    }
}

#[test]
fn of_equal_costs_the_least_recently_used_goes() {
    let mut s = slots(3, DropRule::Cost);
    for id in 1..=3 {
        store(&mut s, &text(id, 50));
    }
    s.settle();
    s.find(&text(1, 51), usize::MAX, 1).unwrap();
    store(&mut s, &text(4, 50));
    assert!(!s.contains(&text(2, 50)));
    for id in [1, 3, 4] {
        assert!(s.contains(&text(id, 50)), "{id}");
    }
}

#[test]
fn branches_of_one_chat_cost_what_lies_past_their_fork() {
    let mut s = slots(4, DropRule::Cost);
    let trunk = text(1, 1000);
    let branch = |id, n| [&trunk[..], &text(id, n)].concat();
    store(&mut s, &branch(2, 100));
    store(&mut s, &branch(3, 300));
    let at = store(&mut s, &trunk);
    let other = store(&mut s, &text(4, 400));
    // Two chats go on from the trunk: it is worth all of its tokens, each branch its own.
    assert_eq!((s.cost(at), s.cost(other)), (1000, 400));
    s.settle();
    store(&mut s, &text(5, 500));
    assert!(!s.contains(&branch(2, 100)), "100 tokens past the trunk");
    // One is left, 300 past the trunk: the chat's next turn does not need the trunk.
    assert_eq!(s.cost(at), 300);
}

#[test]
fn a_growing_chat_keeps_its_latest_state_not_its_first() {
    let mut s = slots(3, DropRule::Cost);
    let chat = text(1, 9000);
    for n in [6000, 6500, 9000] {
        store(&mut s, &chat[..n]);
        s.settle();
    }
    store(&mut s, &text(2, 700));
    assert!(!s.contains(&chat[..6000]));
    assert!(s.contains(&chat[..6500]) && s.contains(&chat));
}

/// The next turn may leave the reply (or its reasoning) out: it resumes at the prompt's end.
#[test]
fn a_reply_goes_before_its_prompts_end() {
    let mut s = slots(3, DropRule::Cost);
    let long = text(1, 5000);
    chat(&mut s, &long, 200);
    store(&mut s, &text(2, 3000));
    s.settle();
    store(&mut s, &text(3, 3000));
    assert!(s.contains(&long) && s.contains(&text(2, 3000)));
}

#[test]
fn a_state_without_its_kv_goes_first_and_is_nothing_to_resume_from() {
    let mut s = slots(3, DropRule::Cost);
    let long = text(1, 9000);
    let start = store(&mut s, &long[..8000]);
    let end = store(&mut s, &long);
    store(&mut s, &text(2, 50));
    s.settle();
    // Still being read: their K/V is nowhere yet, and they count.
    assert!(s.weighs());
    s.look(|_| false);
    assert_eq!(s.cost(end), 1000);
    s.read(&long);
    s.read(&text(2, 50));
    // The start's K/V alone gone (it cannot be in the tree, which drops ends first).
    s.look(|p| p.len() != 8000);
    assert_eq!(s.cost(end), 9000);
    let st = s.store(&text(3, 60), Kind::Anchor, None).unwrap();
    assert_eq!(st.slot, start);
    assert_eq!(s.bar, 0, "it cost nothing");
    // A prompt that ended half read: its K/V never comes.
    s.settle();
    s.read(&text(3, 70));
    s.look(|p| p[0] != 3_000_000);
    assert_eq!(
        s.store(&text(4, 10), Kind::Anchor, None).unwrap().slot,
        start
    );
}

#[test]
fn the_other_limits_stay_under_the_cost_rule() {
    // Used-up states first, whatever they cost.
    let mut s = slots(2, DropRule::Cost);
    let long = store(&mut s, &text(1, 9000));
    store(&mut s, &text(2, 10));
    s.settle();
    s.spend(long);
    assert_eq!(store(&mut s, &text(3, 10)), long);
    // Spaced states replace each other once they fill half the slots.
    let mut s = slots(4, DropRule::Cost);
    for id in 1..=2 {
        store(&mut s, &text(id, 10));
    }
    let prompt = text(9, 9000);
    for n in 1..=8 {
        s.store(&prompt[..n * 1000], Kind::Spaced, None).unwrap();
    }
    assert!(s.contains(&text(1, 10)) && s.contains(&text(2, 10)));
    // Step ends and messages keep to their own slots.
    let mut s = SavedStates::with_steps(1, 1, 1).dropping(DropRule::Cost);
    store(&mut s, &text(1, 10));
    s.settle();
    for id in 2..=4 {
        s.store(&text(id, 9000), Kind::Step, None).unwrap();
        s.store(&text(id + 10, 9000), Kind::Message, None).unwrap();
    }
    assert!(s.contains(&text(1, 10)));
}

/// More saves in one step than slots: the last ones stay, as under the age rule.
#[test]
fn saves_of_one_step_can_fill_every_slot() {
    let mut s = slots(2, DropRule::Cost);
    for id in 1..=5 {
        store(&mut s, &text(id, 10 * id as usize));
    }
    assert!(s.contains(&text(4, 40)) && s.contains(&text(5, 50)));
}
