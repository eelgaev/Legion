// Control vector switch and strength slider, next to Thinking in the message box (#1441).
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
export const MAX_STRENGTH = 2;

// The capability of a /v1/models entry as {defaultOn}, or null when it has no control vector.
export function vectorCapability(model) {
  const cap = model?.capabilities?.control_vector;
  return cap?.supported === true ? { defaultOn: cap.default === "on" } : null;
}

const valid = (s) =>
  typeof s?.on === "boolean" && Number.isFinite(s.strength) && s.strength >= 0 && s.strength <= MAX_STRENGTH;

// The setting for a model: the chat's own, else the last used one, else the server's default.
export function pickSetting(cap, chat, last) {
  const { on, strength } = [chat, last].find(valid) ?? { on: cap.defaultOn, strength: 1 };
  return { on, strength };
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
let setting = null; // what the controls show, null without the capability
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

// For the request being built: {cap, value}, or null when the model has no control vector.
// The chat and the next new chat remember what was used.
export function useControlVector() {
  if (!cap) return null;
  persist();
  return { cap, value: fieldValue(setting) };
}

export function initControlVector({ save = updateConversation } = {}) {
  saveChat = save;
  const toggle = document.querySelector("#vector-toggle");
  const checkbox = document.querySelector("#vector");
  const strength = document.querySelector("#vector-strength");
  const slider = document.querySelector("#vector-slider");
  const reset = document.querySelector("#vector-reset");
  const value = document.querySelector("#vector-value");

  const show = () => {
    toggle.hidden = !setting;
    strength.hidden = !setting?.on;
    if (!setting) return;
    checkbox.checked = setting.on;
    slider.value = setting.strength;
    value.textContent = formatStrength(setting.strength);
    reset.dataset.changed = setting.strength !== 1;
  };
  const load = () => {
    setting = cap && pickSetting(cap, chat[state.model], readLast()[state.model]);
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
  // Dragging updates the setting at once and saves it when the thumb is let go.
  slider.addEventListener("input", () => {
    setting.strength = Number(slider.value);
    show();
  });
  slider.addEventListener("change", () => change({ strength: Number(slider.value) }));
  slider.addEventListener("dblclick", () => change({ strength: 1 }));
  reset.addEventListener("click", () => change({ strength: 1 }));
}
