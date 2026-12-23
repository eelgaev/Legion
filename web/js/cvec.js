// Control vector switch and strength stepper, next to Thinking in the message box (#1441).
// Shown only while the selected model's /v1/models entry has
// `capabilities.control_vector.supported`; every request to such a model then says
// `control_vector` explicitly (request.js puts it in the body): false when off, true at
// strength 1, the number otherwise.
// A setting is {on, strength}, kept per model id: on the open conversation (its stored
// `controlVector` record) and, for new chats, the last used one in localStorage
// "legion.controlVector". Without either the switch starts at the server's default.
// Tested by node --test tests/web_cvec.test.mjs.
import { on } from "./bus.js";
import { state } from "./state.js";
import { formatStrength } from "./stats.js";
import { updateConversation } from "./store.js";

const STORAGE_KEY = "legion.controlVector";
const MIN_STRENGTH = 0.1; // off is the switch, so there is no 0
const MAX_STRENGTH = 2;
const HOLD_MS = 400; // holding a stepper button repeats after this long,
const REPEAT_MS = 100; // then this often

// The nearest step of 0.1 in range, as a clean number (0.7, never 0.7000000000000001).
export function toStep(x) {
  return Math.min(MAX_STRENGTH, Math.max(MIN_STRENGTH, Math.round(x * 10) / 10));
}

// The capability of a /v1/models entry as {defaultOn, fixed}, or null when it has no control
// vector. A `fixed` one is part of the weights: always on, so there is nothing to show or send,
// but replies still say they were written with it.
export function vectorCapability(model) {
  const cap = model?.capabilities?.control_vector;
  if (cap?.supported !== true) return null;
  const fixed = cap.fixed === true;
  return { defaultOn: fixed || cap.default === "on", fixed };
}

const valid = (s) =>
  typeof s?.on === "boolean" && Number.isFinite(s.strength) && s.strength >= 0 && s.strength <= MAX_STRENGTH;

// The setting for a model: the chat's own, else the last used one, else the server's default.
// Strengths saved by the earlier slider (0.65) move to the nearest step.
export function pickSetting(cap, chat, last) {
  const { on, strength } = [chat, last].find(valid) ?? { on: cap.defaultOn, strength: 1 };
  return { on, strength: toStep(strength) };
}

// The request field for a setting: false, true (exactly 1) or the number.
export function fieldValue({ on, strength }) {
  if (!on) return false;
  return strength === 1 ? true : strength;
}

// The strength a request's `control_vector` value stands for; 0 means not steered. A value left
// out (or null) gets the server's default.
export function strengthOf(value, cap) {
  if (value === undefined || value === null) return cap?.defaultOn ? 1 : 0;
  return Number.isFinite(value) ? value : Number(value === true);
}

// Saved settings by model id; anything broken counts as empty.
function parse(raw) {
  try {
    const saved = JSON.parse(raw);
    return saved && typeof saved === "object" && !Array.isArray(saved) ? saved : {};
  } catch {
    return {};
  }
}

let cap = null; // the selected model's capability, null: no control vector
let setting = null; // what the controls show, null without the capability or with a fixed vector
let chat = {}; // the open conversation's settings by model id
let saveChat = updateConversation;

// The last used settings by model id, read fresh: another tab may have saved meanwhile.
const readLast = () => parse(globalThis.localStorage?.getItem(STORAGE_KEY) ?? null);

function persist() {
  const last = { ...readLast(), [state.model]: { ...setting } };
  globalThis.localStorage?.setItem(STORAGE_KEY, JSON.stringify(last));
  chat[state.model] = { ...setting };
  if (state.convId) saveChat(state.convId, { controlVector: chat });
}

// For the request being built: {cap, value}, or null when the model has no control vector; no
// value for a fixed one.
// The chat and the next new chat remember what was used.
export function useControlVector() {
  if (!cap) return null;
  if (cap.fixed) return { cap };
  persist();
  return { cap, value: fieldValue(setting) };
}

export function initControlVector({ save = updateConversation } = {}) {
  saveChat = save;
  const toggle = document.querySelector("#vector-toggle");
  const checkbox = document.querySelector("#vector");
  const strength = document.querySelector("#vector-strength");
  const minus = document.querySelector("#vector-minus");
  const plus = document.querySelector("#vector-plus");
  const spin = document.querySelector("#vector-spin");
  const value = document.querySelector("#vector-value");

  const show = () => {
    toggle.hidden = !setting;
    strength.hidden = !setting?.on;
    if (!setting) return;
    checkbox.checked = setting.on;
    const text = formatStrength(setting.strength);
    const above = setting.strength > 1;
    value.textContent = text;
    spin.ariaValueNow = text;
    spin.ariaValueText = above ? `${text}, above the tested strength` : text;
    spin.title = above ? "Above the tested strength. Tap to go back to 1" : "1 is the tested strength";
    spin.dataset.changed = setting.strength !== 1;
    spin.dataset.above = above;
    minus.disabled = setting.strength <= MIN_STRENGTH;
    plus.disabled = setting.strength >= MAX_STRENGTH;
  };
  const load = () => {
    setting = cap && !cap.fixed ? pickSetting(cap, chat[state.model], readLast()[state.model]) : null;
    show();
  };
  const change = (changes) => {
    Object.assign(setting, changes);
    persist();
    show();
  };

  // "models" carries the full entries, "model" only the id chosen in the settings dialog
  // (main.js updates state.model before our handler).
  let models = [];
  const select = () => {
    cap = vectorCapability(models.find((m) => m.id === state.model));
    load();
  };
  on("models", (e) => {
    models = e.models;
    select();
  });
  on("model", select);
  on("conversation", ({ controlVector }) => {
    chat = { ...controlVector };
    load();
  });

  checkbox.addEventListener("change", () => change({ on: checkbox.checked }));
  const setStrength = (x) => {
    const next = toStep(x);
    if (setting?.on && next !== setting.strength) change({ strength: next });
  };
  stepButton(minus, () => setStrength(setting.strength - 0.1));
  stepButton(plus, () => setStrength(setting.strength + 0.1));
  spin.addEventListener("click", () => setStrength(1));
  const keys = {
    ArrowUp: () => setting.strength + 0.1,
    ArrowRight: () => setting.strength + 0.1,
    ArrowDown: () => setting.strength - 0.1,
    ArrowLeft: () => setting.strength - 0.1,
    Home: () => MIN_STRENGTH,
    End: () => MAX_STRENGTH,
  };
  spin.addEventListener("keydown", (e) => {
    if (!Object.hasOwn(keys, e.key) || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault();
    setStrength(keys[e.key]());
  });
}

// A button that steps when pressed and repeats while held. Clicks without a pointer (keyboard,
// assistive technology: detail 0) step once.
function stepButton(button, step) {
  let timer = null;
  const stop = () => {
    clearTimeout(timer);
    timer = null;
  };
  const repeat = () => {
    step();
    timer = button.disabled ? null : setTimeout(repeat, REPEAT_MS); // disabled: at the end of the range
  };
  button.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    stop();
    step();
    timer = setTimeout(repeat, HOLD_MS);
  });
  for (const type of ["pointerup", "pointercancel", "pointerleave"]) button.addEventListener(type, stop);
  button.addEventListener("contextmenu", (e) => e.preventDefault()); // a long press on a phone
  button.addEventListener("click", (e) => {
    if (e.detail === 0) step();
  });
}
