# Legion web UI

The chat page served by `legion serve` at `/`. **No npm, no build step, no CSS compilers: edit the
files directly.** No frameworks either. `web/` is embedded in the binary (`src/server/routes/webui.rs`);
in debug builds the files are read from disk, so reload the page after editing. `/assets/<path>`
serves `web/<path>`, so `web/js/chat.js` is `/assets/js/chat.js`.

## Layout

| File | Job |
|---|---|
| `index.html` | Page skeleton. Add new UI containers here, with an `id`. Also holds the `#legion-mark` SVG symbol (the logo mark, drawn in `currentColor`) and the `#empty` section (shown by CSS while `#messages` is empty). |
| `legion.svg` | Favicon: the same mark on a dark tile (fixed colors). |
| `style.css` | All styling. Colors are variables in `@layer base`; components go in `@layer components`. The look follows `docs/legion.png`: phosphor green accent and amber "LED" dots, monospace for brand, labels, stats and code, system sans for reading text; light mode is the same accents on warm off-white. Block comments only (`//` is not a CSS comment and silently eats the next rule). |
| `js/main.js` | Entry point: loads `/v1/models`, calls each feature module's `init...()`. |
| `js/empty.js` | Empty state: fills in the served model name and sends an example prompt when one is clicked. |
| `js/api.js` | With `adminstream.js` and `upload.js`, the only files that send requests. `listModels()`, `streamChat(body, signal)`; adds `Authorization: Bearer` from the settings. After `[DONE]` it reads the body to its end (no cancelled request); a dropped connection or an unreachable server throws an Error that says so, with the browser's message. A request with pictures goes through `upload.js`. Tested by `node --test tests/web_stream.test.mjs`. |
| `js/dashboard.js` | The Dashboard view (#1406): the header's Dashboard button shows it instead of the chat (`#app[data-view=dashboard]`, remembered for the tab in `sessionStorage` `legion.view`); the terminal dashboard's panels drawn as DOM nodes and SVG (link bars on the load gradient with the 10 s peak ghost and the max tick, half-dial memory gauges, sparklines, the step bar, logs with level filter and search); Pause (freeze the drawing, then pull what the freeze missed), Reset (start the view now, `localStorage` `legion.dash.cursor` — see *Charts that survive a reload*), an admin-key form (kept in `sessionStorage` `legion.adminKey`, apart from the chat key) shown on 401/403. Streams only while open. |
| `js/dashdata.js` | The Dashboard's data, no DOM: rates between snapshots, the prefill rate, 10 s peaks and maxes, ten minutes of per-second history (each row stamped with the server second and the wall clock it covers), `replay()` over the server's kept snapshots, the view's Reset cursor, link gauges, memory dials, n/a reasons, the log filter, the terminal's number formats (`src/dashboard/ui.rs` semantics). Tested by `node --test tests/web_dashboard.test.mjs`. |
| `js/adminstream.js` | The admin routes: `follow()` for the event streams (`/v1/stats/stream`, `/v1/logs/stream`) — `fetch()` + `ReadableStream` + `sse.js`, the key in `Authorization` (never in a URL), reconnecting 0.5 s doubling to 10 s, stopping on 401/403 (`AdminError`); `fetchJson()` for one-shot reads (`/v1/stats/history`). The one file to swap for another transport. Tested by `node --test tests/web_dashboard.test.mjs`. |
| `js/sse.js` | SSE parser (handles chunks split anywhere). `parseSse(textChunks)`. Tested by `node --test tests/web_stream.test.mjs`. |
| `js/finish.js` | Pure helper `replyNotice(...)`: the notice under a reply that ended early (token limit, error, dropped stream, Stop before the answer). Tested by `node --test tests/web_finish.test.mjs`. |
| `js/bus.js` | `on(name, handler)` / `emit(name, detail)`: modules talk through events. |
| `js/state.js` | One shared plain object: current model, conversation id, messages, busy flag. |
| `js/store.js` | IndexedDB `legion`: `conversations` and `messages` (with `parentId`, `stats`, `images`); promise API incl. `deleteMessages`; helpers `messagesAfter`, `isInterruptedReply`. Pure helpers are tested by `node --test tests/web_store.test.mjs`. |
| `js/sidebar.js` | Conversation list, search, new/rename/delete; the open id is the URL hash `#/c/<id>`; refreshes on `messages` (chat.js persists messages itself; persisting any id-less message is the fallback). |
| `js/chat.js` | Renders messages, sends on submit, streams the reply: collapsible thinking block (`delta.reasoning_content`), per-message stats from the final `usage` chunk, `reasoning_effort` from the Thinking toggle; merges the settings (system prompt, sampling, custom JSON) into every request. Per-message actions: Edit + resend (drops everything after), Regenerate, Copy, Delete; a Stop button aborts streaming and keeps the partial reply. A reply cut short (`finish_reason` `"length"`, an error event or a dropped connection) keeps its answer and thinking with a notice (`finish.js`), stored as the message's `notice`; only a reply with neither is dropped, and its error shows in an error bubble. Persists as it goes: the user message on send, the assistant reply created at stream start and updated on finish/stop. |
| `js/attach.js` | Image attachments for vision models: paperclip button (visible only when the selected model's `/v1/models` entry has `capabilities.image_input.supported`), paste and drag-and-drop; thumbnails above the textarea (max 16, <= 20 MiB, png/jpeg/webp/gif/heic; a picture the browser can't show, as HEIC outside Safari, is a box with its name) with inline errors, also for any other file the browser can't read as a picture; on send hands chat.js `{mime, blob}` items; reads them and builds the `image_url` + `text` content array. Pure helpers tested by `node --test tests/web_attach.test.mjs`. |
| `js/waiting.js` | What a reply shows until its first token: "Uploading… 42%" from the click on Send until the whole request is sent, if it carries pictures, then "Processing… 3 s", and a light band over the message's new pictures (none with `prefers-reduced-motion`). Without new pictures the line shows only after 500 ms; a follow-up sends the chat's older ones again, so it can say "Uploading…" too. Ends at the first token, on Stop, an error or when another conversation opens; never stored. `role="status"`, announced once per phase. Tested by `node --test tests/web_waiting.test.mjs`. |
| `js/upload.js` | `postWithUpload(url, {...})`: `fetch()`'s streaming Response over `XMLHttpRequest`, for its upload events (percentage, all sent). The response headers can't mark the end of the upload: the server runs the vision tower before it sends them. Used only for requests with pictures. Tested by `node --test tests/web_waiting.test.mjs`. |
| `js/cvec.js` | Control vector switch and Strength stepper (0.1 to 2, 1 is the tested strength) next to Thinking, visible only when the selected model's `/v1/models` entry has `capabilities.control_vector.supported` and not `fixed` (a vector that is part of the weights). The setting is kept per chat and model (the conversation record's `controlVector`); a new chat takes the model's last used one (`localStorage` `legion.controlVector`), else the server's default. Tested by `node --test tests/web_cvec.test.mjs`. |
| `js/request.js` | Pure helper `requestBody(...)`: the chat request from the settings, Thinking and the control vector; the custom JSON wins. Tested by `node --test tests/web_cvec.test.mjs`. |
| `js/settings.js` | Settings `<dialog>`: system prompt, sampling parameters, custom JSON, model, theme, glow, scanlines, font, API key; persisted in `localStorage` under `legion.settings`. Pure helpers tested by `node --test tests/web_settings.test.mjs`. |
| `js/markdown.js` | Our own markdown, no third-party code: `parse(text)` builds a plain block tree, `setMarkdown(el, text)` renders it as DOM nodes (model text is never parsed as HTML, so no sanitizer), `streamInto(el)` (re-render throttled to ~50 ms), `initMarkdown(root)` (Copy buttons). Pure parts tested by `node --test tests/web_markdown.test.mjs`. |
| `js/optional.js` | Optional renderers: the shared "load <library> from a CDN?" prompt and script loader used by `mermaid.js` and `syntax.js`. Yes/No, the script URL in an editable field (default: a pinned cdnjs file with its SRI hash, `crossorigin=anonymous`; another CDN or a local mirror loads without the integrity check and the prompt says so), "Remember my choice" (`localStorage`, with the URL); one `<script>`, a 20 s timeout, a note with "Try again" when it does not load. Pure helpers tested by `node --test tests/web_mermaid.test.mjs`. |
| `js/mermaid.js` | ```` ```mermaid ```` blocks (`markdown.js` hands them over): shows the source and asks (`optional.js`, remembered in `localStorage` `legion.mermaid`) whether to load Mermaid from a CDN. Yes draws every block in the page with `securityLevel: "strict"` (the diagram text never leaves the browser), with a Source/Diagram toggle; No or a failed load keeps the source with a note. Nothing is fetched without a mermaid block and a yes. Pure helpers tested by `node --test tests/web_mermaid.test.mjs`. |
| `js/svg.js` | SVG drawings: a ```` ```svg ```` block (or `xml`/`html`/no-language fence holding one `<svg>` element, or raw `<svg>` lines in a reply; `markdown.js` hands them over) is shown as a drawing with a Source/Drawing toggle and a Background (light/dark) flip. Own code, no library: a small XML reader rebuilds the SVG from an allowlist of SVG elements (no `<script>`, `<foreignObject>` or unknown tags), drops `on*` handlers, `href`/`xlink:href` and `url()` that point outside the drawing (`data:` PNG/JPEG/GIF/WebP images are kept), `@import`/escapes in CSS and animations that target links; a note lists what was removed. The result is shown as an `<img>` from a `data:` URL, where the browser runs no script and loads nothing. Still-streaming blocks stay as source. Tested by `node --test tests/web_svg.test.mjs`. |
| `js/syntax.js` | Syntax colours for fenced code blocks with a language: the first finished code block of a reply asks (`optional.js`, remembered in `localStorage` `legion.highlight`) whether to load highlight.js (pinned cdnjs common bundle + SRI: Rust, Python, C/C++, JS/TS, shell, JSON, YAML, SQL, Go and more; `cuda` fences use C++). The library only tokenizes: its token tree becomes `<span class="hljs-...">` nodes built here (its HTML output is never used), coloured by our own CSS variables (`--hl-*`). No, a failed load, an unknown language, a still-open fence or >100 KB of code stays plain; a "Colours" button in the block header asks again. Pure helpers tested by `node --test tests/web_syntax.test.mjs`. |
| `js/stats.js` | Pure helpers for the stats line and the "Thought for N s" label: `computeStats(usage, startMs, firstTokenMs, endMs)`, `formatStats(stats)`, `thinkingLabel(seconds)`. Tested by `node --test tests/web_stats.test.mjs`. |

## Conventions

- One ES module per feature in `js/` (`store.js`, `sidebar.js`, `markdown.js`, `settings.js`, ...).
  Export an `initX()` and call it from `main.js`; add your markup to `index.html` and CSS to `style.css`.
- Share data through `state.js`; announce changes with `emit()`. Events in use:
  `models {models}`, `model {model}` (chosen in the settings dialog), `messages {messages}` (the conversation changed; sidebar refreshes — chat.js persists messages itself),
  `conversation {id, messages, controlVector}` (another conversation opened), `busy {busy}`, `settings {settings}` (saved to localStorage).
  Add new ones to this list.
- The UI only calls our API: `GET /v1/models` and `POST /v1/chat/completions` with `stream: true`
  and `stream_options.include_usage: true` (both added by `streamChat`); the Dashboard reads the
  admin routes `GET /v1/stats/stream`, `GET /v1/logs/stream` and `GET /v1/stats/history`
  (`adminstream.js`).
- Model output is never parsed as HTML. Assistant text goes through `markdown.js`
  (`setMarkdown`/`streamInto`), which builds DOM nodes directly; user text and errors use
  `textContent`. The string-to-HTML DOM APIs are banned in `web/js/` (a node test enforces it),
  and `web/` contains no third-party code. SVG drawings are rebuilt from an allowlist by
  `js/svg.js` and shown only as `<img>` from a `data:` URL. The exceptions are Mermaid and highlight.js, which the
  user may load from a CDN at run time (`js/optional.js`); they are never shipped in `web/`.
- Colors only through variables from `style.css`; no hard-coded colors in components.
- Check syntax: `for f in web/js/*.js; do node --check "$f"; done`. The Rust tests cover serving.

## Charts that survive a reload

The charts' data is the server's, not the browser's. The stats route keeps its own ten minutes of
snapshots (`src/server/history.rs`: one every half second at most, dropped by age and count, and a
capture stamped behind the one already kept is dropped rather than clearing the ring), and
`GET /v1/stats/history` hands them back oldest first as `{version, seconds, count, snapshots}` — the
same snapshot objects the stream sends, so the page runs them through the same per-second estimator
(`Dash.replay`). Because the ring thins as it ages, a backfilled second is the same measurement in
kind and can differ slightly in value from one watched live.

The page pulls that ring when the Dashboard opens, when a dropped stats stream reconnects and when
the view resumes, and never stores the charts anywhere: a reload redraws the kept minutes from the
server's own samples.

- **Pause** freezes the drawing only, and refills the frozen minutes on Resume.
- **Reset** moves the view's start to now. What it hides — points, log lines, finished requests —
  stays on the server and in the page's rows, and the maxes and 10 s peaks start over with the view.
  The one thing the browser keeps is that instant (`localStorage` `legion.dash.cursor`), so a reload
  comes back to the same cleared view instead of repainting the old minutes. Nothing else goes to
  durable storage, and no key ever does (a node test enforces both).

The ring costs a few MB (roughly 10 KiB per snapshot) and is dropped by the route, not the engine,
so it does not hold anything the inference path needs.

## Where future features go

| Feature | Goes in |
|---|---|
| Conversation storage / sidebar | `js/store.js`, `js/sidebar.js`; sidebar markup beside `#app` content |
| Markdown, math | `js/markdown.js`; used by `chat.js` when setting bubble content |
| Attachments | `js/attach.js` |
| Shortcuts, export/import | `js/shortcuts.js`, `sidebar.js` |

## Platform features we rely on

Targets current evergreen Chrome, Edge, Firefox and Safari only; no polyfills. Use these instead of
writing code:

- CSS: custom properties, `color-scheme: light dark` with `light-dark()`, native nesting, `@layer`,
  `:has()` and container queries instead of toggling classes in JS, `text-wrap: pretty`,
  `field-sizing: content` (auto-growing textarea), `scrollbar-gutter: stable`.
- HTML: `<dialog>` with `showModal()` for modals, the Popover API for menus, `<details>/<summary>`
  for collapsible blocks.
- JS: ES modules, `fetch` + `response.body.pipeThrough(new TextDecoderStream())` for streams,
  `AbortController`, `navigator.clipboard`, `structuredClone`, `Intl` for dates and numbers.
