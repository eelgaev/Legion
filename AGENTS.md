# Commit messages and pull request descriptions

Write every pull request description, and the body of every commit message, in the structure of
`.github/pull_request_template.md`, following the comments under each section. Fill the Tooling
section honestly: name the coding agent(s) and model(s) you are, or that were used, and which parts
of the change they wrote.

# GPU tests

Run them with `scripts/gpu-tests` (see `docs/testing.md`), never one at a time with
`cargo test -- --ignored`: it runs them in parallel over all GPUs and CPU cores, and repeats only the
failures alone. Give a new GPU test one of the ignore reasons listed there.
