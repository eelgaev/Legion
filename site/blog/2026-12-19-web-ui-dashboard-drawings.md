---
title: Legion's web UI: a live dashboard, SVG drawings, code colours and Mermaid diagrams
time: 2026-12-19T00:28Z
description: The built-in web UI gets a live stats and logs dashboard behind --admin-key, shows SVG drawings from replies (sanitized), and colours code blocks and draws Mermaid diagrams with libraries it loads only when you say yes.
prs: 523, 516, 517, 502
tags: rtx-4090, sm89, fara1.5-4b
general: true
---
Four web UI changes landed together. The UI now has a live dashboard for the server, and replies can show more than text:
SVG drawings, coloured code and Mermaid diagrams. The UI is still our own JS and CSS with no build step and nothing
third-party in it. The two features that need a library ask before they fetch one. I tried all four on an RTX 4090 with
Fara1.5-4B before they went in.

## A live dashboard, behind --admin-key

[#523](https://github.com/eelgaev/Legion/pull/523) puts the stats and logs routes (`/v1/stats`, `/v1/stats/stream`,
`/v1/logs/stream`) behind their own key: `legion serve --admin-key KEY`. With one set, those routes need it, a chat
`--api-key` gets a 403 there, and the admin key also works on the chat routes. Without one, they answer loopback callers
only, and a loopback request with `Forwarded`, `X-Forwarded-For` or `X-Real-IP` counts as remote, so a reverse proxy
doesn't open them up by accident. The chat routes don't change. `legion top --admin-key` sends it too.

The web UI's new Dashboard view is built as a web page, not a copy of the terminal one:

- headline cards for decode, prefill, requests and time to first token, with trend sparklines;
- a tile per slot with its state, a context bar, speed, TTFT and tokens;
- decode and prefill line charts with hover values and a 60 s / 10 min toggle;
- KV, speculative acceptance by draft position, the engine step split, MoE, GPU tiles, memory-bandwidth gauges (measured
  with GPM where the GPU has it, otherwise estimated from Legion's own bytes and labelled that way) and link RX/TX;
- a log list with level filters, search and follow.

It does light and dark, phone width and reduced motion. The streams use `fetch()` with the key in the `Authorization`
header, kept in `sessionStorage` apart from the chat key, and a 401/403 shows a key form.

The same PR gives `legion top` a slots panel: one row per `--max-seqs` slot (prefill, decode, warm or free), with the
request number, a context bar over `--ctx-size`, prompt and generated tokens, tok/s, TTFT and age, and the queue under
it. The engine fills that board with relaxed atomics when its sequences change, and every 100 ms while a dashboard is
attached, so there's no lock on the step path.

## SVG drawings in replies

Ask a model to draw something and it often answers with an SVG. [#516](https://github.com/eelgaev/Legion/pull/516)
shows an ```` ```svg ```` block (or an xml/html/unlabelled fence holding one `<svg>`, or raw `<svg>` lines) as a drawing,
with a Source/Drawing toggle and a button that flips the background between the light and dark page colour.

SVG can carry script, so it goes through a sanitizer first, our own and no library. A small XML reader rebuilds the
drawing from an allowlist of SVG elements. `<script>`, `<foreignObject>`, `<feImage>` and unknown tags go with their
content. Event handlers, links and `url()` references that point outside the drawing, CSS with `@import`, and animations
that target links or handlers get dropped. Embedded PNG/JPEG/GIF/WebP images stay, and a note under the drawing lists
what was removed. The result is then shown as an `<img>` from a `data:` URL, where the browser runs no script and loads
nothing, so even a sanitizer miss can't run code or leak data. A block that's still streaming stays as source until it
closes.

## Colours for code blocks

[#517](https://github.com/eelgaev/Legion/pull/517) colours code with [highlight.js](https://highlightjs.org/), loaded
only if you want it. The first finished code block with a language asks whether to load it from cdnjs, with the script
URL in an editable field, a "Remember my choice" box and No / Yes. The default is a pinned highlight.js 11.13.0 common
bundle with its SRI hash; an edited URL (a mirror on your own network, say) loads without the integrity check, and the
prompt says so. The choice is stored only if you tick "remember".

The common bundle covers Rust, Python, C, C++, JS/TS, shell, JSON, YAML, SQL, Go and more, and CUDA fences use the C++
grammar. highlight.js only tokenizes: its token tree becomes `<span>` nodes we build ourselves, so its HTML output is
never used. The colours are our own CSS variables, light and dark. If you say no, the load fails (offline, LAN-only,
blocked, SRI mismatch, 20 s timeout), the language is unknown or the block is over 100 KB, the code stays plain, and a
"Colours" button in the block header asks again.

## Mermaid diagrams

Models also like to answer with ```` ```mermaid ```` blocks (flowcharts, sequence diagrams, gantt charts), and the UI
used to show only the source. I didn't want to ship a third-party library in the UI or write our own renderer, so
[#502](https://github.com/eelgaev/Legion/pull/502) loads [Mermaid](https://mermaid.js.org/) from a CDN the same way,
only when you ask: the same prompt with an editable URL (pinned Mermaid 12.4.1 on cdnjs, with its SRI hash) and
"Remember my choice". I pinned 12.4.1 rather than 13.0.0, which was a full rewrite two days old whose own README still
called it a beta.

On Yes, one script is added, Mermaid runs with `securityLevel: "strict"` and draws every mermaid block on the page
locally; the diagram text never leaves the browser. Drawn blocks get a Source/Diagram toggle, and a diagram Mermaid can't
parse keeps its source with the parse error. Nothing is fetched unless a reply has a mermaid block and you said yes. The
prompt and the script loader are shared with the code colours, so both behave the same.
