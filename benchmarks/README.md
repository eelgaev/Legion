# Benchmark results

Results people measured with their own machines. The website builds its benchmark page from these
files. Yours is welcome, whatever the hardware: an old gaming PC is as interesting as a big server.

## Send in yours

You need a running Legion server with an NVIDIA GPU, and a GitHub account. No git, no fork by hand.

1. **Measure.** On the machine with the server:

   ```sh
   legion bench --submit
   ```

   It takes a few minutes, asks a few things (Enter skips most of them) and writes one small
   `.toml` file. It sends nothing. Two Sparks or other machines together: see
   [Two machines](../docs/bench.md#two-machines).

2. **Read the file.** It has your hardware, versions, the command and the speeds. No names,
   addresses, folders or keys. You can change `title` and `description`. If `weights_link` is empty,
   paste the link to the exact file on huggingface.co, best with the commit in it:
   `https://huggingface.co/<org>/<repo>/blob/<commit>/<file>.gguf`. Leave the numbers alone.

3. **Add it on GitHub.** The bench prints a link that opens GitHub's "new file" page with the right
   folder and name filled in. Paste the text there. GitHub offers to fork the repository for you: say yes.
   Without the link: open this folder on GitHub, "Add file", "Create new file", and type
   `<machine>/<file name>` as the name.

4. **Open the pull request.** "Commit changes" or "Propose changes", then "Create pull request". One
   file per pull request is best.

A check looks at the file within a minute or so. If it is red, its log says which field and why. Edit
the file in your pull request and it runs again.

Your name and picture on the page come from the GitHub account that opens the pull request. They are
not in the file.

## Good to know

- Let the machine do nothing else while it measures.
- The writing speed counts only the time in which all users are writing, so prompts still being read
  don't slow it down.
- Results only stand next to each other when model file, prompts, users and prompt length are the
  same. Your own sizes are fine too, also 1M tokens.
- Only Legion's results go here. If this repo has a comparison with other engines for your test, you can
  link it: `comparison = "https://github.com/eelgaev/Legion/blob/main/docs/run/<file>.md"`, above
  `command`.
- Found a better command? Send in another file, the old one can stay.
- What each field means: [docs/bench.md](../docs/bench.md#send-in-a-result).

To check a file yourself (Python 3.11 or newer): `python3 scripts/check_benchmarks.py`
