# Legion website

The site's source lives on this `website` branch, not on main. Changes are pushed here directly (no pull
request), then published with `site/publish.sh`. README.md (for the Models page's tables) and the two images
come from main at publish time.

The project site for GitHub Pages: plain HTML and CSS, no build step, no third-party JS, CSS or fonts. It looks like
the web UI (`web/`): the same palette, mark and type, light and dark from the system setting.

| Page | |
|---|---|
| `index.html` | Home: the README's banner, headline numbers, machines, quick start, latest posts |
| `features.html` | What Legion does |
| `models.html` | Supported models per machine: hand-written intros and run-command links, and a `<!-- readme-tables: <README ### heading> -->` marker where `publish.sh` puts that model's README tables |
| `dashboard.html` | Screenshots of the live dashboard (`legion top`), one section per kind of machine |
| `blog/index.html` | The list of posts and the tag bar, both filled at publish time |
| `blog/YYYY-MM-DD-slug.md` | One post: a header and Markdown; `publish.sh` turns it into `blog/YYYY-MM-DD-slug.html` |
| `blog/tags.txt` | The allowed tags (slug and display name); each gets a `blog/tag/<slug>.html` page |
| `blog/_template.md` | A sample post (a draft, never published; the build checks it stays valid) |
| `screens/*.html` | Dashboard captures as coloured text, shown in frames on `dashboard.html` |
| `assets/style.css` | The one stylesheet |
| `assets/local-time.js` | Shows each post's `<time>` in the reader's time zone (the only script, our own) |
| `tools/ansi2html.py` | Turns a terminal capture into a `screens/` page (Python standard library only) |
| `tools/contributors.py` | Fills the home page's contributors strip from the GitHub API at publish time (`gh api`, else the public REST API; bots skipped; on failure only the Contribute link stays) |
| `tools/readme_tables.py` | Fills the Models page's markers from the README's per-machine tables (standard library only) |
| `tools/blog.py` | Builds the blog from `blog/*.md` with its own Markdown renderer: the posts (in `tools/post_page.html`), both post lists, the tag pages, `blog/feed.xml` (Atom), and every check (standard library only) |
| `tools/compare.py` | Compares generated pages with older HTML: element tree, text, chart bars, and screenshots pixel by pixel in a headless Chrome |

The banner (`docs/legion.png`) and the icon (`web/legion.svg`) are not copied here: `publish.sh` adds them to
`assets/` when it publishes.

The benchmark numbers on the Models page are not copied by hand either: `publish.sh` runs `tools/readme_tables.py`,
which reads the README's `## Performance` section (`###` per model, `####` per machine, one row per engine) and puts
each model's tables at its marker. Per machine: Legion's rows, then a `<details>` with the whole table (every
engine, Legion's rows tinted, the best value of each column bold).

"Best" follows the README's bold: like with like. Rows compete only with rows of the same kind of weights: GGUF
(the GGUF rows, llama.cpp, Project Maya, Strata) against GGUF, safetensors (NVFP4, FP8, BF16; vLLM) against
safetensors, and on tables with a RAM column only rows with the same RAM. Within that group the highest value of each
number column is bold, whichever engine has it; a range such as 44-64 counts as its middle; a group with one value
in a column gets no mark. A new README model section needs a marker on the
page; the script names any section no marker uses, and stops on a marker with no section. Opening `site/models.html`
straight from the repo shows the page without its tables: preview through `publish.sh --out`.

## Preview

```sh
site/publish.sh --out /tmp/legion-site
python3 -m http.server -d /tmp/legion-site 8000     # then open http://localhost:8000/
```

The directory must be new, empty or an earlier preview (which is emptied first, so removed pages go too), and outside
`site/`.

## Publish

GitHub Pages serves a branch's root or its `docs/` folder, so the site goes to its own branch, `gh-pages`:

```sh
site/publish.sh
```

It copies the site into one new commit on top of `gh-pages` (the branch's first commit the first time) and pushes it;
`--no-push` only makes the commit. Once, in the repository's settings: **Pages > Build and deployment > Deploy from a
branch > `gh-pages`, `/ (root)`**. The site is then at `https://eelgaev.github.io/Legion/`.

## A new blog post

1. Copy `blog/_template.md` to `blog/YYYY-MM-DD-slug.md` and write it. The header, between two `---` lines:

   ```
   ---
   title: Qwen4-35B-A3B Q5_K_M: up to 8% faster long-prompt prefill, same output
   time: 2026-12-18T21:31Z
   description: One sentence for the post lists, the feed and link previews.
   prs: 507
   tags: dgx-spark, sm120, qwen4-35b-a3b
   ---
   ```

   - `title`: names the exact model and quant (e.g. "Qwen4-35B-A3B Q5_K_M: ..."); the build stops on a title
     with no known model, unless the header says `general: true`. `page-title:` (optional) gives the browser tab
     and link previews a different, shorter title.
   - `time`: UTC, the time the post's pull request merges. `assets/local-time.js` shows it in the reader's own
     time zone; without JavaScript the UTC text stays.
   - `prs`: the pull requests the post is about; each must be linked in the post. `prs: none` if there is none.
   - `tags`: slugs from `blog/tags.txt` (machines, GPUs, models). A new tag goes into `tags.txt` first.
   - optional: `draft: true` (left out of every page and the feed), `kind: release notes` (shown next to the
     date), `old-chart-notes: true` (only the posts converted from HTML, whose charts predate the Hardware/CLI rule).
2. The body is Markdown: the first paragraph is the lede; `##` to `####` headings, paragraphs, `-` and `1.`
   lists (not nested), `[links](url)`, `**bold**`, `*italic*`, `` `code` ``, fenced code blocks, `|` tables, and
   HTML blocks (a line starting with `<div`, `<p`, `<figure`, `<table`, ...; passed through as written, up to the
   next blank line). `<`, `&` and `--flags` are escaped for you; `\*`, `\[`, `\<` write the character itself.
   Anything else (block quotes, rules, nested lists, unknown inline HTML) stops the build with the line number.
3. Charts are before/after bars in a ` ```chart ` block. The layout is fixed whatever the line order: title,
   notes, legend, bars, then the Hardware and CLI lines under the bars:

   ````
   ```chart
   title: GLM-5.3-Flash NVFP4, AC922 with 2 GPUs
   note: Decode tok/s per sequence, temperature 0. Before = [#511](https://github.com/eelgaev/Legion/pull/511).
   series: before | after
   1 user | decode | 160.6 | 179.7 (+12%)
   4 users | decode, per user | 90.2 | 107.3 (+19%)
   hardware: IBM AC922, 2 x V100-SXM2 16GB
   cli Legion: legion serve --model GLM-5.3-Flash-L5-NVFP4-test \
     --device cuda --gpus 2 --max-seqs 8 --ctx-size 16384
   ```
   ````

   A row is `label | small text | before | after`; the bar shows the cell as written, and its width is the
   value (the cell's leading number) over the chart's largest value. `-` leaves a bar out. Every new chart needs
   a `hardware:` line and one `cli <Engine>:` line per engine (continue a command with `\` at the line end;
   `cli Legion, before and after:` adds words after the engine). For special cases: `max: N` (a fixed scale),
   `max: row` (each row on its own scale), `widths: whole` (whole-percent widths), and `value @W` (a bar's width
   given by hand).
4. Numbers come from measured runs (the README's tables, the run docs or a pull request), never estimates.
5. Check it: `site/publish.sh --check` builds the whole site into a temporary directory and runs every check
   (header fields, tags, PR links, title, charts, Markdown, and no host names, IP addresses or local paths on any
   page), then deletes it. `python3 site/tools/blog.py --render site/blog/<post>.md` prints one post's HTML. To
   look at it, preview with `publish.sh --out` (above).

The post pages, both post lists (`blog/index.html` and "From the blog" on `index.html`, newest first), the tag
pages with their counts and `blog/feed.xml` are all generated at publish time; nothing generated is kept in this
branch.

The posts were hand-written HTML until 2026-12-18. `tools/compare-report.txt` records that every converted post
renders pixel-identical to its old HTML (1280 and 390 px wide, light and dark) apart from the tag chips; rerun it
with (needs a headless Chrome):

```sh
git archive <last-html-commit> site | tar -x -C /tmp/old      # 4154782e, the last hand-written version
site/publish.sh --out /tmp/new
python3 site/tools/compare.py /tmp/old/site /tmp/new --shots /tmp/shots --report site/tools/compare-report.txt
```

## A new dashboard screenshot

Run `legion top` (or `serve --tui`) in a tmux pane of a fixed size, then capture it with its colours:

```sh
tmux new-session -d -s top -x 160 -y 50 'COLORTERM=truecolor legion top --url http://localhost:8090'
# Wait (up to 30 s) for a full frame with live numbers; a capture taken at once can be empty or partial.
for i in $(seq 30); do tmux capture-pane -p -t top | grep -q 'tok/s' && break; sleep 1; done
sleep 3   # let the rates settle over a few refreshes
tmux capture-pane -e -p -t top > screen.ansi
python3 site/tools/ansi2html.py screen.ansi site/screens/<machine>.html --cols 160 --title "Legion dashboard: <machine>"
```

The tool prints the aspect ratio for the frame (`960 / 600` for 160 x 50). On `dashboard.html`, replace the machine's
"Screenshot coming" block with a `<figure class="screen">` like the others, with that ratio. 160 x 50 shows the full
layout; 100 x 30 the compact one.

Public pages: no host names, IP addresses (other than `localhost` and the RFC 5737 examples), user names or local
paths. Check a capture's header and log lines before adding it.
