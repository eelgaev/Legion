use std::collections::{HashMap, VecDeque};

use super::*;

const N: usize = 4096;
const AT: u64 = 0x10000;
const OLD: u64 = 1;
const NEW: u64 = 2;
const ZERO: u64 = 3;

/// What is mapped where; the next calls that map fail as `fails` says (none left: they work).
#[derive(Default)]
struct Fake {
    mapped: HashMap<u64, u64>,
    fails: VecDeque<bool>,
    unmap_fails: bool,
}

impl Mapper for Fake {
    fn map(&mut self, at: u64, _: usize, piece: u64) -> Result<(), String> {
        if self.fails.pop_front().unwrap_or(false) {
            return Err(format!("no room for {piece}"));
        }
        if self.mapped.contains_key(&at) {
            return Err("already mapped".into());
        }
        self.mapped.insert(at, piece);
        Ok(())
    }

    fn unmap(&mut self, at: u64, _: usize) -> Result<(), String> {
        if self.unmap_fails {
            return Err("busy".into());
        }
        (self.mapped.remove(&at))
            .map(|_| ())
            .ok_or("not mapped".into())
    }
}

fn holding_old(fails: &[bool]) -> Fake {
    Fake {
        mapped: HashMap::from([(AT, OLD)]),
        fails: fails.iter().copied().collect(),
        unmap_fails: false,
    }
}

#[test]
fn a_swap_that_works_leaves_the_new_piece() {
    let (mut m, mut gaps) = (holding_old(&[]), Gaps::default());
    gaps.swap(&mut m, AT, N, OLD, NEW).unwrap();
    assert_eq!((m.mapped[&AT], gaps.len()), (NEW, 0));
}

#[test]
fn a_swap_that_fails_puts_the_old_piece_back() {
    let (mut m, mut gaps) = (holding_old(&[true]), Gaps::default());
    let e = gaps.swap(&mut m, AT, N, OLD, NEW).unwrap_err();
    assert_eq!(e, "no room for 2");
    assert_eq!((m.mapped[&AT], gaps.len()), (OLD, 0));
    // One that cannot even be unmapped is where it was.
    m.unmap_fails = true;
    assert_eq!(gaps.swap(&mut m, AT, N, OLD, NEW).unwrap_err(), "busy");
    assert_eq!((m.mapped[&AT], gaps.len()), (OLD, 0));
}

/// The new piece fails and so does putting the old one back: the gap is known, mending says so
/// as long as it is there, and what comes back is the piece that holds the rows.
#[test]
fn a_stretch_left_unmapped_is_a_gap_until_its_rows_are_back() {
    let (mut m, mut gaps) = (holding_old(&[true, true, true]), Gaps::default());
    let e = gaps.swap(&mut m, AT, N, OLD, NEW).unwrap_err();
    assert_eq!(
        e,
        "no room for 2; the memory that was there is not back either: no room for 1"
    );
    assert!(m.mapped.is_empty());
    assert_eq!(gaps.len(), 1);
    assert_eq!(gaps.mend(&mut m).unwrap_err(), "no room for 1");
    assert!(m.mapped.is_empty() && !gaps.is_empty());
    gaps.mend(&mut m).unwrap();
    assert_eq!((m.mapped[&AT], gaps.is_empty()), (OLD, true));
    // Nothing left to do: nothing is touched.
    gaps.mend(&mut m).unwrap();
    assert_eq!(m.mapped[&AT], OLD);
}

/// One gap that stays does not keep another from being mended.
#[test]
fn every_gap_is_tried() {
    let mut m = holding_old(&[true, true, true, true]);
    let at2 = AT + N as u64;
    m.mapped.insert(at2, 7);
    let mut gaps = Gaps::default();
    gaps.swap(&mut m, AT, N, OLD, NEW).unwrap_err();
    gaps.swap(&mut m, at2, N, 7, 8).unwrap_err();
    assert_eq!(gaps.len(), 2);
    m.fails = [true, false].into();
    gaps.mend(&mut m).unwrap_err();
    assert_eq!(
        (gaps.len(), m.mapped.get(&AT), m.mapped[&at2]),
        (1, None, 7)
    );
    gaps.mend(&mut m).unwrap();
    assert_eq!((gaps.len(), m.mapped[&AT]), (0, OLD));
}

/// A slot given back with a gap in it: the zeros belong there now, not the piece it had.
#[test]
fn a_slot_given_back_forgets_the_piece_it_had() {
    let (mut m, mut gaps) = (holding_old(&[true, true]), Gaps::default());
    gaps.swap(&mut m, AT, N, OLD, NEW).unwrap_err();
    m.fails = [true].into();
    gaps.fill(&mut m, AT, N, ZERO).unwrap_err();
    assert_eq!(gaps.len(), 1);
    gaps.mend(&mut m).unwrap();
    assert_eq!((m.mapped[&AT], gaps.len()), (ZERO, 0));
}
