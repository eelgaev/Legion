//! The texts around the flags in `legion bench --help`: what it does, examples and what the
//! columns mean. Lines stay under 90 columns, and the tests parse every example.

/// Above the flags in `--help`.
pub const ABOUT: &str = "\
Measure how fast a running server answers.

Start the server first; `legion bench` loads no model, it only sends requests. It works with
Legion and with any other OpenAI- or Anthropic-compatible server (vLLM, llama.cpp, SGLang).

Without flags it asks http://127.0.0.1:8090 with 1, 4 and 16 users at once, prompts of about
512 tokens and replies of 256 tokens.

With --submit it writes a small result file you can send in for the website's benchmark page.
It sends nothing itself.

Pick what to measure with --workload:

  bench      Many users at once: total speed, speed per user, waiting times (default)
  chats      Three fixed chat prompts, one after the other: speed for one user
  prefill    How fast long prompts are read, one at a time
  mixed      Do chats stutter while others send long prompts?
  bandwidth  Memory traffic against what the GPU can do (Legion servers only)";

/// Below the flags in `-h`.
pub const SHORT: &str = "\
Examples:
  legion bench --concurrency 1,4,16
  legion bench --workload prefill --prompt-tokens 8000,32000
  legion bench --workload mixed
  legion bench --submit

`legion bench --help` has more examples and explains the numbers.";

/// Below the flags in `--help`.
pub const LONG: &str = "\
Examples:
  1, 4 and 32 users, saved with the command line and the date:
    legion bench --concurrency 1,4,32 --save results/my-run

  How fast are prompts of 8K, 32K and 128K tokens read?
    legion bench --workload prefill --prompt-tokens 8000,32000,128000

  16 users with long prompts and short replies:
    legion bench --concurrency 16 --prompt-tokens 8000 --gen-tokens 64

  Another server, with its model name and a key:
    legion bench --url http://localhost:8000 --model my-model --api-key KEY

  Four chats while a 16K prompt arrives every 10 seconds, for a minute:
    legion bench --workload mixed --duration 60

  A result file for the benchmark page, 1, 4 and 16 users with prompts of 512 and 8K tokens:
    legion bench --submit

  The same with your own sizes:
    legion bench --submit --concurrency 1,2 --prompt-tokens 8192,131072 --gen-tokens 128

  Two DGX Sparks that run one model together: once, on the first one (rank 0):
    legion bench --submit --url http://localhost:8090

What the numbers mean (workload bench, one row per number of users):
  conc       Users at once
  ok/fail    Requests that worked / failed. With failures, don't trust the row.
  wall_s     Seconds from the row's first request until its last one ends
  out tok/s  Tokens written per second, all users together, including the time to read prompts
  user t/s   Tokens per second one user sees once the reply has started (median)
  TTFT       Time to first token: how long a user waits for the reply to start, in ms
  ITL        Time between two pieces of a reply, in ms. With drafting, a piece can be several
             tokens.
  p50, p99   Half of the values, or 99 of 100, are at or below this

  chats shows ttft_s and decode_t/s per prompt; prefill shows prefill_t/s, prompt tokens per
  second until the first token.

  --submit writes read_tok_s (all prompts, until the last user's first token), write_tok_s (all
  replies, from the first token to the last) and first_token_s (the user who waited longest).

For numbers you can compare:
  - Compare the same prompt length, reply length and number of users.
  - More users than the server takes at once (--max-seqs) wait in line, and TTFT grows.
  - The first run after a start can be slower. Run it twice.
  - A repeated prompt can come from the server's prefix cache. Give another --seed (workloads
    bench and mixed), or start Legion with --prefix-cache-states 0 for prefill.
  - With drafting, speed depends on the text, and synthetic prompts say little. Use chats.

More: docs/bench.md";

#[cfg(test)]
mod tests;
