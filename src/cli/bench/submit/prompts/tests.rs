use super::*;

const BOTH: [Set; 2] = [Set::Prose, Set::Code];

#[test]
fn every_prompt_is_different_from_its_start() {
    for set in BOTH {
        let (a, b) = (set.prompt(1, 4000), set.prompt(2, 4000));
        assert_ne!(a[..16], b[..16]);
        assert_ne!(a[40..], b[40..]);
        assert_eq!(a, set.prompt(1, 4000));
    }
}

#[test]
fn prompts_have_the_length_asked_for() {
    for set in BOTH {
        for chars in [200, 2000, 40_000, 400_000] {
            let text = set.prompt(7, chars);
            let body = text.len() - set.task().len();
            assert!(
                body <= chars + 2 && body + 80 > chars,
                "{set:?} {chars}: {body}"
            );
            assert!(text.ends_with(set.task()));
        }
    }
}

#[test]
fn no_blank_is_left_open() {
    for set in BOTH {
        assert!(set.pieces().len() >= 14, "{set:?}: {}", set.pieces().len());
        let text = set.prompt(3, 100_000);
        assert!(text.is_ascii());
        for blank in ["name", "place", "thing", "noun", "Noun", "field", "n"] {
            // Code has braces of its own: `{err}`, `${id}`, but none of these.
            assert!(!text.contains(&format!("{{{blank}}}")), "{set:?}: {blank}");
        }
    }
}

/// Published results compare only with the same texts: a changed set needs a new version.
#[test]
fn version_1_stays_as_it_is() {
    let sizes = BOTH.map(|s| s.pieces().iter().map(|p| p.len()).sum::<usize>());
    assert_eq!(sizes, [PROSE_CHARS, CODE_CHARS], "make a v2 set instead");
}

const PROSE_CHARS: usize = 6370;
const CODE_CHARS: usize = 5600;
