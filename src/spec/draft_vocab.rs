//! A fixed list of token ids an MTP head drafts over (`--spec-draft-vocab-list`, #1394): a
//! draft pass then scores only those rows of the output head (a copy of them, made at load)
//! instead of all of them, so it reads a tenth of the head on Qwen4 (24,000 of 248,320 rows).
//! Every draft is still verified by the target with its whole head, so the output does not
//! depend on the list; a token outside it is never drafted.
//!
//! Same idea as Basalt's MTP draft vocabulary (github.com/jesdga95/basalt, MIT): its converter
//! writes the list into the pack and its drafter scores those rows. The list shipped here
//! (`builtin`) is Basalt's `data/draft-vocab/qwen4-mtp.txt`: the 24,000 tokens Qwen4-35B-A3B
//! generates most over chat, writing, math, structured output, code and tool calls, plus the
//! control tokens.

/// The shipped list for Qwen4 vocabularies (`builtin`), from Basalt (see the module docs).
const QWEN4_MTP: &str = include_str!("../../data/draft-vocab/qwen4-mtp.txt");

/// The vocabulary size the shipped list is for (Qwen4-35B-A3B, Qwen3.8-Flash-Next).
pub const QWEN4_VOCAB: usize = 248_320;

/// The `--spec-draft-vocab-list` value that names the shipped list.
pub const BUILTIN: &str = "builtin";

/// The token ids of a list's text: decimal ids separated by white space, `#` starting a comment
/// to the end of its line. Returned ascending, each once.
pub fn parse(text: &str) -> Result<Vec<u32>, String> {
    let mut ids = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        for word in line.split_whitespace() {
            let id = word
                .parse::<u32>()
                .map_err(|_| format!("line {}: {word:?} is not a token id", n + 1))?;
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

/// The token ids `--spec-draft-vocab-list list` names for a vocabulary of `n_vocab` tokens:
/// the shipped list ([`BUILTIN`], Qwen4 vocabularies only) or a file's ([`parse`]). Every id
/// must be below `n_vocab`, and the list must leave some out (else it changes nothing).
pub fn load(list: &str, n_vocab: usize) -> Result<Vec<u32>, String> {
    let ids = if list == BUILTIN {
        if n_vocab != QWEN4_VOCAB {
            return Err(format!(
                "the builtin list is for Qwen4's {QWEN4_VOCAB}-token vocabulary, not {n_vocab} \
                 tokens: pass a file"
            ));
        }
        parse(QWEN4_MTP)?
    } else {
        let text = std::fs::read_to_string(list).map_err(|e| format!("reading {list}: {e}"))?;
        parse(&text).map_err(|e| format!("{list}: {e}"))?
    };
    check(ids, n_vocab)
}

/// `ids` (ascending) and the vocabulary's first `n` tokens (`--spec-draft-vocab n` beside the
/// list; 0: none), ascending, each once.
pub fn with_first(ids: Vec<u32>, n: usize) -> Vec<u32> {
    if n == 0 {
        return ids;
    }
    let mut out: Vec<u32> = (0..n as u32).collect();
    out.extend(ids.into_iter().filter(|&i| i as usize >= n));
    out
}

/// `ids` (ascending) if they fit a vocabulary of `n_vocab` tokens and leave some out.
fn check(ids: Vec<u32>, n_vocab: usize) -> Result<Vec<u32>, String> {
    match ids.last() {
        None => Err("the list holds no token id".into()),
        Some(&last) if last as usize >= n_vocab => Err(format!(
            "token id {last} is past the {n_vocab}-token vocabulary"
        )),
        _ if ids.len() >= n_vocab => Err(format!(
            "the list holds the whole {n_vocab}-token vocabulary: no effect"
        )),
        _ => Ok(ids),
    }
}

#[cfg(test)]
mod tests;
