// What a reply shows until its first word: one line in its place and, when the message it answers
// has pictures, a light band over their thumbnails (style.css, [data-wait]).
//   "Uploading… 42%"   with pictures: from the click on Send until the whole request is sent
//   "Processing… 3 s"  from then to the first token
// Every request carries the chat's older pictures again, so a follow-up uploads too. Without new
// pictures the line shows only after QUIET_MS and there is no band.
// Both ends are real events (upload.js, the first token). What the server is doing in between
// (picture, queue, prompt) it doesn't say, so neither does the line.
// The pure parts are tested by node --test tests/web_waiting.test.mjs.

export const QUIET_MS = 500; // quick replies to plain messages show no line at all

// The message a reply answers: the last one from the user, or null.
export const answeredMessage = (messages) => messages.findLast((m) => m.role === "user") ?? null;

// Whether the request for these messages carries pictures, so that sending it can take a while.
export const carriesPictures = (messages) => messages.some((m) => m.images?.length > 0);

/**
 * The phases and their clock. `show({phase, text, detail})` runs at each change: `text` names the
 * phase, `detail` is the percentage sent or the seconds of processing ("" while there is none).
 * `uploads`: the request carries pictures. `quiet`: nothing shows for the first QUIET_MS.
 * Returns progress(fraction), sent() and stop(); after stop() no timer is left and nothing shows.
 */
export function waitPhases({ uploads, quiet }, show, now = () => performance.now()) {
  let phase = uploads ? "uploading" : "processing";
  let since = now();
  let percent = 0;
  let timer = 0;
  let shown = false;
  let over = false;
  const tick = () => {
    clearTimeout(timer);
    shown = true;
    if (phase === "uploading") {
      show({ phase, text: "Uploading…", detail: percent > 0 ? `${percent}%` : "" });
      return;
    }
    const ms = now() - since;
    const seconds = Math.floor(ms / 1000);
    show({ phase, text: "Processing…", detail: seconds > 0 ? `${seconds} s` : "" });
    timer = setTimeout(tick, 1000 - (ms % 1000));
  };
  timer = setTimeout(tick, quiet ? QUIET_MS : 0);
  return {
    progress(fraction) {
      const next = Math.floor(fraction * 100);
      if (over || phase !== "uploading" || next === percent || next >= 100) return;
      percent = next;
      if (shown) tick();
    },
    sent() {
      if (over || phase !== "uploading") return;
      phase = "processing";
      since = now();
      if (shown || !quiet) tick();
    },
    stop() {
      over = true;
      clearTimeout(timer);
    },
  };
}

/**
 * Shows the wait before `answer` (the reply's empty content element) and on `asked`, the element
 * of the message with new pictures (null without). `uploads`: the request carries pictures, new or
 * older. It ends with stop() or when `signal` aborts.
 */
export function showWait(answer, asked, uploads, signal) {
  const line = document.createElement("div");
  line.className = "waiting";
  // Announced once per phase: the line is in the page before its text, and the numbers are hidden
  // from screen readers.
  line.role = "status";
  const label = document.createElement("span");
  const detail = document.createElement("span");
  detail.ariaHidden = "true";
  line.append(label, detail);
  answer.before(line);
  const phases = waitPhases({ uploads, quiet: asked === null }, (now) => {
    line.dataset.phase = now.phase;
    if (asked) asked.dataset.wait = now.phase;
    if (label.textContent !== now.text) label.textContent = now.text;
    detail.textContent = now.detail;
  });
  const stop = () => {
    phases.stop();
    signal.removeEventListener("abort", stop);
    line.remove();
    if (asked) delete asked.dataset.wait;
  };
  signal.addEventListener("abort", stop);
  return { progress: phases.progress, sent: phases.sent, stop };
}
