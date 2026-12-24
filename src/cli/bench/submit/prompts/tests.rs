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

/// Published results compare only with the same prompts: any change to the texts, the names, their
/// order or how they are put together needs a new version. The digests were worked out by a second
/// implementation (Python).
#[test]
fn version_1_stays_as_it_is() {
    let digest = |set: Set| {
        let of = [(1, 2000), (2, 32_768), (0xDEAD_BEEF, 200_000)];
        let all = of.map(|(seed, chars)| set.prompt(seed, chars)).join("\0");
        legion::engine::lm::conv_tier::sha256_hex(all.as_bytes())
    };
    let want = [
        "e09c6f79bf1518f21acd806000ee0b69c01be3b1fdbd211585b3936881aebde5",
        "5562d8173c92f1382d2ff61843661a04b77e15df1f3af77979dde6755ce09186",
    ];
    assert_eq!(BOTH.map(digest), want, "make a v2 set instead");
}
