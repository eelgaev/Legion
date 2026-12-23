// Run with: node --test tests/web_cvec.test.mjs
// web/js/cvec.js against stub page elements, and the request body (web/js/request.js).
import assert from "node:assert/strict";
import test from "node:test";

const elements = {};
for (const id of ["toggle", "strength", "slider", "reset", "value"]) elements[`#vector-${id}`] = null;
elements["#vector"] = null;
for (const id of Object.keys(elements)) elements[id] = Object.assign(new EventTarget(), { hidden: true, dataset: {} });
globalThis.document = { querySelector: (id) => elements[id] };
const storage = new Map();
globalThis.localStorage = { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v) };

const { emit } = await import("../web/js/bus.js");
const { state } = await import("../web/js/state.js");
const { DEFAULTS } = await import("../web/js/settings.js");
const { requestBody } = await import("../web/js/request.js");
const { fieldValue, initControlVector, pickSetting, strengthOf, useControlVector, vectorCapability } = await import(
  "../web/js/cvec.js"
);

const model = (id, control_vector) => ({ id, capabilities: { control_vector } });
const MODELS = [
  model("off", { supported: true, default: "off" }),
  model("on", { supported: true, default: "on" }),
  model("none", { supported: false }),
  { id: "old-server" },
];
const chats = new Map(); // conversation id -> its stored changes
initControlVector({ save: (id, changes) => chats.set(id, structuredClone(changes)) });

const checkbox = elements["#vector"];
const slider = elements["#vector-slider"];
const pick = (id) => {
  state.model = id;
  emit("model", { model: id });
};
const open = (id) => {
  state.convId = id;
  emit("conversation", { id, messages: [], ...chats.get(id) });
};
// A fresh page: nothing stored, a new chat, the model "off" selected.
const start = () => {
  storage.clear();
  chats.clear();
  state.model = "off";
  open(null);
  emit("models", { models: MODELS });
};
const flip = (on) => {
  checkbox.checked = on;
  checkbox.dispatchEvent(new Event("change"));
};
const slide = (value) => {
  slider.value = String(value);
  slider.dispatchEvent(new Event("input"));
  slider.dispatchEvent(new Event("change"));
};
const shown = () => ({
  toggle: !elements["#vector-toggle"].hidden,
  slider: !elements["#vector-strength"].hidden,
  on: checkbox.checked,
  value: elements["#vector-value"].textContent,
});
const body = (settings = {}) =>
  requestBody({ model: state.model, messages: [], thinking: false, vector: useControlVector(), settings: { ...DEFAULTS, ...settings } });

test("hidden, and the field never sent, without the capability", () => {
  start();
  for (const id of ["none", "old-server"]) {
    pick("on");
    assert.equal(shown().toggle, true);
    pick(id); // also when the model changes
    assert.equal(shown().toggle, false);
    assert.equal(shown().slider, false);
    assert.ok(!("control_vector" in body()));
  }
  assert.equal(vectorCapability(undefined), null);
});

test("starts at the server's default", () => {
  start();
  assert.deepEqual(shown(), { toggle: true, slider: false, on: false, value: "1.0" });
  assert.equal(body().control_vector, false);
  pick("on");
  assert.deepEqual(shown(), { toggle: true, slider: true, on: true, value: "1.0" });
  assert.equal(body().control_vector, true);
});

test("sends false, true at exactly 1, else the number", () => {
  start();
  assert.equal(body().control_vector, false);
  flip(true);
  assert.equal(body().control_vector, true);
  slide(0.65);
  assert.equal(shown().value, "0.65");
  assert.equal(body().control_vector, 0.65);
  slide(1);
  assert.equal(body().control_vector, true);
  slide(0);
  assert.equal(body().control_vector, 0);
  assert.equal(fieldValue({ on: false, strength: 1.5 }), false);
});

test("double-click and the value button go back to 1", () => {
  start();
  flip(true);
  for (const [id, type] of [["#vector-slider", "dblclick"], ["#vector-reset", "click"]]) {
    slide(1.4);
    elements[id].dispatchEvent(new Event(type));
    assert.equal(shown().value, "1.0");
    assert.equal(body().control_vector, true);
  }
});

test("each chat keeps its setting; a new chat takes the model's last used one", () => {
  start();
  flip(true);
  slide(0.5);
  state.convId = "a"; // the first message creates the conversation, then the request is built
  assert.equal(body().control_vector, 0.5);
  open(null);
  assert.equal(shown().value, "0.5"); // last used
  flip(false);
  state.convId = "b";
  assert.equal(body().control_vector, false);
  open("a");
  assert.deepEqual(shown(), { toggle: true, slider: true, on: true, value: "0.5" });
  slide(1.2); // saved without sending
  open("b");
  assert.equal(shown().on, false);
  open("a");
  assert.equal(shown().value, "1.2");
  pick("on"); // another model has its own setting, here its server default
  assert.equal(shown().value, "1.0");
  pick("off");
  assert.equal(shown().value, "1.2");
});

test("a broken saved setting falls back to the server's default", () => {
  const cap = { defaultOn: true };
  for (const bad of [null, 3, {}, { on: "yes", strength: 1 }, { on: false, strength: 9 }, { on: false, strength: null }]) {
    assert.deepEqual(pickSetting(cap, bad, bad), { on: true, strength: 1 });
  }
  start();
  for (const raw of ["{oops", "[]", "7"]) {
    storage.set("legion.controlVector", raw);
    open(null);
    assert.equal(shown().on, false);
  }
});

test("the custom JSON wins, and the stats follow what was sent", () => {
  start();
  flip(true);
  const sent = body({ customJson: '{"control_vector": 1.7}' });
  assert.equal(sent.control_vector, 1.7);
  assert.equal(strengthOf(sent.control_vector), 1.7);
  assert.equal(body({ customJson: '{"control_vector": false}' }).control_vector, false);
  assert.equal(strengthOf(false), 0);
  assert.equal(strengthOf(true), 1);
  assert.equal(strengthOf(null, { defaultOn: true }), 1); // null: the server's default
  assert.equal(strengthOf(undefined, null), 0); // a model without a control vector
});

test("requestBody keeps the system prompt, sampling and thinking", () => {
  const messages = [{ role: "user", content: "hi" }];
  const settings = { ...DEFAULTS, systemPrompt: "Be terse.", temperature: "0.5" };
  assert.deepEqual(requestBody({ model: "m", messages, thinking: true, vector: null, settings }), {
    model: "m",
    messages: [{ role: "system", content: "Be terse." }, ...messages],
    reasoning_effort: "high",
    temperature: 0.5,
  });
});
