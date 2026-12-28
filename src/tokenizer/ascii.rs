//! The Qwen pre-tokenizer patterns ([`super::RE_QWEN2`], [`super::RE_QWEN35`]) on plain ASCII
//! text, without the regex engine: it took 1.3 of the 1.7 ms a 2,000-token prompt spends in the
//! tokenizer before its first GPU work (#1375).
//!
//! [`word_end`] answers only where a few bytes decide the first alternative that matches and its
//! whole length; the caller asks the regex everywhere else, so the pre-tokens are the regex's.

/// Where the pre-token starting at `pos` ends, if it is one of
/// - `[^\r\n\p{L}\p{N}]?\p{L}+`: ASCII letters, a printable character or space before them or not;
/// - `\p{N}`: an ASCII digit;
/// - ` ?[^\s\p{L}\p{N}]+[\r\n]*`: ASCII punctuation;
/// - `\s+`: one space before a digit;
///
/// with an ASCII byte (or nothing) after it that surely ends it. `None`: ask the regex. `pos`
/// is a character boundary below the text's length.
pub(super) fn word_end(text: &[u8], pos: usize) -> Option<usize> {
    let at = |i: usize| text.get(i).copied();
    // The end of the run of `is` from `i`, if an ASCII byte or the text's end stops it.
    let run = |mut i: usize, is: fn(&u8) -> bool| {
        while at(i).is_some_and(|b| is(&b)) {
            i += 1;
        }
        at(i).is_none_or(|b| b.is_ascii()).then_some(i)
    };
    let first = at(pos)?;
    // Contractions (`'s`) come before every other alternative.
    if first == b'\'' {
        return None;
    }
    if first.is_ascii_alphabetic() {
        return run(pos + 1, u8::is_ascii_alphabetic);
    }
    if first.is_ascii_digit() {
        return Some(pos + 1);
    }
    let space = first == b' ';
    if !space && !first.is_ascii_punctuation() {
        return None;
    }
    let second = at(pos + 1);
    if second.is_some_and(|b| b.is_ascii_alphabetic()) {
        return run(pos + 2, u8::is_ascii_alphabetic);
    }
    if space && second.is_some_and(|b| b.is_ascii_digit()) {
        return Some(pos + 1);
    }
    if space && !second.is_some_and(|b| b.is_ascii_punctuation()) {
        return None;
    }
    let end = run(pos + 1, u8::is_ascii_punctuation)?;
    // Other control characters go on with the run.
    match at(end) {
        None | Some(b' ' | b'\t') => Some(end),
        Some(b'\r' | b'\n') => {
            let more = text[end..]
                .iter()
                .take_while(|b| matches!(b, b'\r' | b'\n'));
            Some(end + more.count())
        }
        Some(b) if b.is_ascii_alphanumeric() => Some(end),
        Some(_) => None,
    }
}
