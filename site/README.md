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
| `benchmarks/` | Speeds people submitted, per model (`index.html`) and per machine (`machines.html`). Generated: there is nothing in this folder here, see "The Benchmarks page" |
| `blog/index.html` | The list of posts and the tag bar, both filled at publish time |
| `blog/YYYY-MM-DD-slug.md` | One post: a header and Markdown; `publish.sh` turns it into `blog/YYYY-MM-DD-slug.html` |
| `blog/tags.txt` | The allowed tags (slug and display name); each gets a `blog/tag/<slug>.html` page |
| `blog/_template.md` | A sample post (a draft, never published; the build checks it stays valid) |
| `screens/*.html` | Dashboard captures as coloured text, shown in frames on `dashboard.html` |
| `assets/style.css` | The one stylesheet |
| `assets/benchmarks.js` | The Benchmarks page's filters and copy buttons; without JavaScript every result is shown |
| `assets/local-time.js` | Shows each post's `<time>` in the reader's time zone (the only script, our own) |
| `tools/ansi2html.py` | Turns a terminal capture into a `screens/` page (Python standard library only) |
| `tools/contributors.py` | Fills the home page's contributors strip from the GitHub API at publish time (`gh api`, else the public REST API; bots skipped; on failure only the Contribute link stays) |
| `tools/readme_tables.py` | Fills the Models page's markers from the README's per-machine tables (standard library only) |
| `tools/blog.py` | Builds the blog from `blog/*.md` with its own Markdown renderer: the posts (in `tools/post_page.html`), both post lists, the tag pages, `blog/feed.xml` (Atom), and every check (standard library only) |
| `tools/benchmarks.py` | Builds the Benchmarks page (in `tools/benchmarks_page.html`) from main's `benchmarks/` folder and adds it to every page's menu (standard library only) |
| `tools/testdata/benchmarks/` | Sample result files with invented speeds, for the builder's self-test and `publish.sh --out DIR --sample` |
| `tools/sitemap.py` | Generates `sitemap.xml` for search engines and gives each page its official address (`rel=canonical`), on every publish |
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

## The Benchmarks page

One card per result file: whose machine, the setup, a table of four columns for each kind of text, and everything else
folded away. Fastest first; the filters for users, prompt length and text leave the same test in every card.

`publish.sh` builds it from the TOML files in main's `benchmarks/` folder, which people write with
`legion bench --submit` and send as pull requests. As long as there is no file, there is no page and no menu entry.
To see it with sample data (invented speeds, and a line on the page that says so; it can't be published):

```sh
site/publish.sh --out /tmp/legion-site --sample && python3 -m http.server -d /tmp/legion-site 8000
```

Then open `http://localhost:8000/benchmarks/`. The files are text from strangers: `tools/benchmarks.py` checks every
field, escapes it, and makes links only from a checked GitHub name or a
checked link to a model on Hugging Face or to a Markdown file of the repo (`comparison`, shown as "Comparison with
other engines", never with numbers: the page is for Legion's results only). The command, which has a copy button, must be one
plain `legion serve`. A file with an unknown `format`, a missing or unknown
field, or something private in it is left out of the page, and `publish.sh` ends with a warning that names it and says
why; the rest of the site is published as always. Only `publish.sh --check` fails on such a file. The submitter is
not in the file: the builder finds the commit that first added it and asks GitHub's API who opened its pull request (else
the commit author's account), and keeps the answers in `~/.cache/legion-site/`. When GitHub names nobody, a publish
leaves that result out with a warning and the next one tries again; a preview shows "(no GitHub name yet)". The
submitters' pictures are fetched when the site is built and stored with the page; without
one, their initials are shown. Fields are listed at the top of `tools/benchmarks.py`; add a new optional one there and
in `details()`.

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
4. Three more chart kinds take a `kind:` line; a block without one is the before/after bars above. They are
   drawn at build time as static HTML and inline SVG (no script), in the site's fonts, light and dark, and with
   their own phone layout. Nothing in them is specific to one post: everything comes from the block.

   - `kind: lines`: one line per series over a few steps (sets, prompt lengths, versions), the value and name
     at each line's end (nudged apart so they never collide; no legend box).
   - `kind: ranked`: small multiples, one panel of sorted horizontal bars per `panel:`, the value at the bar end.
   - `kind: heatmap`: series x columns, each cell shaded on one hue (darker is higher) with its number printed;
     phones get it transposed.

   Lines all three kinds share:

   | Line | Meaning |
   |---|---|
   | `kind: lines` / `ranked` / `heatmap` | the kind (once) |
   | `title:` | one sentence that states the finding (once, required) |
   | `note:` | a line under the title (any number; Markdown) |
   | `series: key \| short label \| full name \| colour` | one per series, in drawing order. The short label is drawn; the full name goes into tooltips (empty = the short label). Colour is a slot 1-8 of `--c1` to `--c8` in `style.css` (blue, orange, aqua, yellow, magenta, green, violet, red); left out, series take the slots in order. Give a series the same slot in every chart of a post. More than 8 series: split into small multiples |
   | `key \| value \| value ...` | a data row for a declared series (one value per `x:` step or `columns:` column; one value under a `panel:`) |
   | `unit:` | appended to values: `%`, `tok/s` (with a space, as it starts with a letter), `/5`; `none` for none |
   | `ghost:` | what ghost values are (e.g. "as-run, before the reruns"); shown in the chart's key, its first words in tooltips |
   | `partial:` | what a partial value means; shown in the key |
   | `hardware:`, `cli <Engine>:` | as for the bars, under the chart (required, like every chart) |
   | `cli-fold: #id Summary text` | put this chart's `cli` lines in a closed `<details id="id">` with that summary |
   | `cli-ref: #id link text` | instead of `cli` lines: a link to the commands of another chart's `cli-fold: #id` in the same post (the build checks the id exists) |

   A value is `number; detail; was number detail; partial`, every field after the number optional:
   `95; 19/20; was 90 18/20` is 95, with "19/20" in its tooltip (and next to ranked bars), and a ghost at 90.
   `-` leaves a value out (a gap in a line, an empty cell). The number is drawn as written (`99.3`, `3,743`).

   Per kind:

   | Kind | Line | Meaning |
   |---|---|---|
   | lines | `x: a \| b \| c` | the steps along the x axis (required) |
   | lines | `y: min \| max` | the y axis; either may be `auto` (whole tick steps around the data) |
   | lines | `y-label:` | a label over the y axis |
   | ranked | `panel: name \| unit \| min \| max` | starts a panel; unit, min and max are optional (`none` for no unit; min 0 and max = the panel's largest value by default). The rows under it are its bars |
   | ranked | `order: as written` | keep the written order instead of sorting by value |
   | heatmap | `columns: a \| b \|\| c` | the columns (Markdown, so `Instruc&shy;tions` may hyphenate); an empty one (`\|\|`) starts a new group |
   | heatmap | `scale: min \| max` | the shading range of every column (default: the data's) |
   | heatmap | `scale <column>: min \| max` | one column on its own range (e.g. a 1-5 grade next to percentages) |

   Marks: a ghost value is a faint hollow point (lines), a faint wider bar with an end tick behind the final bar
   (ranked) or a tooltip line (heatmap). A partial value has a dashed segment into a hollow point with the word
   "partial" (lines), a striped bar (ranked) or a dashed cell outline (heatmap). Values outside an axis or scale,
   rows for unknown series and a wrong number of values stop the build.

   ````
   ```chart
   kind: lines
   title: Qwen4 checkpoints drop off on the harder sets; NemoChonk high and Muse hold
   note: Share of correct answers per set; hover a point for the counts.
   ghost: as-run, before the session-cap reruns
   partial: NemoChonk max answered 18 of the 20 Y samples
   unit: %
   x: Main set | X set | Y set
   y: 40 | 100
   series: nch | NemoChonk high | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (high)
   series: ncm | NemoChonk max | unsloth NemoChonk-Nano-95B-A7B UD-Q4_K_XL (max)
   series: muse | Muse UD-Q4_K_XL | unsloth Muse Glimmer 1.5 30B UD-Q4_K_XL (xhigh) | 7
   nch | 100; 140/140 | 100; 20/20 | 90; 18/20
   ncm | 99.3; 139/140 | 75; 15/20 | 94; 17/18; partial
   muse | 99.3; 139/140; was 95.0 133/140 | 100; 20/20 | 95; 19/20; was 90 18/20
   hardware: DGX Spark (GB10) 128GB
   cli-fold: #serve Serve commands, one per row
   cli Legion, NemoChonk: legion serve --model NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
     --device cuda --max-seqs 16 --ctx-size 65536
   cli Legion, Muse: legion serve --model Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf --device cuda --max-seqs 16
   ```

   ```chart
   kind: ranked
   title: Median thinking tokens: NemoChonk max thinks longest
   unit: none
   series: nch | NemoChonk high
   series: ncm | NemoChonk max
   series: muse | Muse UD-Q4_K_XL | | 7
   panel: X set
   nch | 3,743
   ncm | 10,071; 5 at the limit
   muse | 5,080
   panel: Writing | none | 1 | 5
   nch | 3.92; was 4.00
   ncm | 4.08
   muse | 3.75; was 3.42
   hardware: DGX Spark (GB10) 128GB
   cli-ref: #serve the serve commands under the first chart
   ```

   ```chart
   kind: heatmap
   title: Hard coding is where they split
   columns: Math | Hard coding || X set || Writing
   scale: 50 | 100
   scale Writing: 1 | 5
   series: nch | NemoChonk high
   series: muse | Muse UD-Q4_K_XL | | 7
   nch | 100; 24/24 | 100; 12/12 | 100; 20/20 | 3.92
   muse | 100; 24/24 | 92; 11/12; was 67 8/12 | 100; 20/20 | 3.75
   hardware: DGX Spark (GB10) 128GB
   cli-ref: #serve the serve commands under the first chart
   ```
   ````

   `blog/_template.md` has a small example of each kind; `blog.py --self-test` (run by `publish.sh --check`)
   renders them and checks the label spreading and the error checks.
5. Numbers come from measured runs (the README's tables, the run docs or a pull request), never estimates.
6. Check it: `site/publish.sh --check` builds the whole site into a temporary directory and runs every check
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
