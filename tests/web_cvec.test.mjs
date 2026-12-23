// Run with: node --test tests/web_cvec.test.mjs
// web/js/cvec.js against stub page elements, and the request body (web/js/request.js).
import assert from "node:assert/strict";
import test from "node:test";

const elements = {};
for (const id of ["toggle", "strength", "minus", "plus", "spin", "value"]) elements[`#vector-${id}`] = null;
elements["#vector"] = null;
for (const id of Object.keys(elements)) elements[id] = Object.assign(new EventTarget(), { hidden: true, dataset: {} });
globalThis.document = { querySelector: (id) => elements[id] };
const storage = new Map();
globalThis.localStorage = { getItem: (k) => storage.get(k) ?? null, setItem: (k, v) => storage.set(k, v) };

const { emit } = await import("../web/js/bus.js");
const { state } = await import("../web/js/state.js");
const { DEFAULTS } = await import("../web/js/settings.js");
const { requestBody } = await import("../web/js/request.js");
const { computeStats, formatStats } = await import("../web/js/stats.js");
const { fieldValue, initControlVector, pickSetting, strengthOf, toStep, useControlVector, vectorCapability } = await import(
  "../web/js/cvec.js"
);

const model = (id, control_vector) => ({ id, capabilities: { control_vector } });
const MODELS = [
  model("off", { supported: true, default: "off" }),
  model("on", { supported: true, default: "on" }),
  model("none", { supported: false }),
  { id: "old-server" },
  model("fixed", { supported: true, default: "on", fixed: true }),
];
const chats = new Map(); // conversation id -> its stored changes
initControlVector({ save: (id, changes) => chats.set(id, structuredClone(changes)) });

const checkbox = elements["#vector"];
const minus = elements["#vector-minus"];
const plus = elements["#vector-plus"];
const spin = elements["#vector-spin"];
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
const fire = (el, type, props = {}) =>
  el.dispatchEvent(Object.assign(new Event(type, { cancelable: true }), { button: 0, detail: 1, ...props }));
const tap = (button) => {
  for (const type of ["pointerdown", "pointerup", "click"]) fire(button, type);
};
const key = (name) => fire(spin, "keydown", { key: name });
// Steps from 1 to `value` with the buttons.
const step = (value) => {
  fire(spin, "click");
  for (let n = Math.round((value - 1) * 10); n !== 0; n -= Math.sign(n)) tap(n > 0 ? plus : minus);
};
const shown = () => ({
  toggle: !elements["#vector-toggle"].hidden,
  stepper: !elements["#vector-strength"].hidden,
  on: checkbox.checked,
  value: elements["#vector-value"].textContent,
});
const body = (settings = {}) =>
  requestBody({ model: state.model, messages: [], thinking: false, vector: useControlVector(), settings: { ...DEFAULTS, ...settings } });

test("hidden, and the field never sent, without the capability", () => {
  start();
  for (const id of ["none", "old-server", "fixed"]) {
    pick("on");
    assert.equal(shown().toggle, true);
    pick(id); // also when the model changes
    assert.equal(shown().toggle, false);
    assert.equal(shown().stepper, false);
    assert.ok(!("control_vector" in body()));
  }
  assert.equal(vectorCapability(undefined), null);
});

test("a vector in the weights: nothing to switch or send, but replies say it was on", () => {
  start();
  flip(true);
  step(0.5);
  const saved = storage.get("legion.controlVector");
  pick("fixed");
  assert.equal(shown().toggle, false);
  assert.equal(shown().stepper, false);
  const vector = useControlVector();
  const sent = body();
  assert.ok(!("control_vector" in sent));
  const strength = strengthOf(sent.control_vector, vector.cap);
  assert.equal(strength, 1);
  const stats = computeStats({ prompt_tokens: 5, completion_tokens: 10 }, 0, 100, 1100, undefined, strength);
  assert.match(formatStats(stats), /vector 1\.0/);
  assert.equal(storage.get("legion.controlVector"), saved); // no setting is kept for it
  pick("off");
  assert.equal(shown().value, "0.5");
});

test("starts at the server's default", () => {
  start();
  assert.deepEqual(shown(), { toggle: true, stepper: false, on: false, value: "1.0" });
  assert.equal(body().control_vector, false);
  pick("on");
  assert.deepEqual(shown(), { toggle: true, stepper: true, on: true, value: "1.0" });
  assert.equal(body().control_vector, true);
});

test("sends false, true at exactly 1, else the number", () => {
  start();
  assert.equal(body().control_vector, false);
  flip(true);
  assert.equal(body().control_vector, true);
  step(0.7);
  assert.equal(shown().value, "0.7");
  assert.equal(body().control_vector, 0.7);
  step(1);
  assert.equal(body().control_vector, true);
  assert.equal(fieldValue({ on: false, strength: 1.5 }), false);
});

test("steps of 0.1 from 0.1 to 2 give clean numbers, and the ends disable a button", () => {
  start();
  flip(true);
  const seen = [];
  key("Home");
  assert.equal(minus.disabled, true);
  for (let i = 0; i < 25; i++) {
    seen.push(body().control_vector);
    tap(plus);
  }
  const steps = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, true, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2];
  assert.deepEqual(seen, [...steps, 2, 2, 2, 2, 2]);
  assert.equal(plus.disabled, true);
  assert.equal(minus.disabled, false);
});

test("holding a button repeats until it is let go or the range ends", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  start();
  flip(true);
  fire(plus, "pointerdown");
  assert.equal(shown().value, "1.1"); // at once
  t.mock.timers.tick(399);
  assert.equal(shown().value, "1.1");
  t.mock.timers.tick(1);
  t.mock.timers.tick(100);
  assert.equal(shown().value, "1.3");
  fire(plus, "pointerup");
  fire(plus, "click");
  t.mock.timers.tick(5000);
  assert.equal(shown().value, "1.3");
  fire(minus, "pointerdown");
  for (let i = 0; i < 60; i++) t.mock.timers.tick(100);
  assert.equal(shown().value, "0.1");
  fire(plus, "pointerdown", { button: 2 }); // not the right button
  assert.equal(shown().value, "0.1");
  fire(plus, "click", { detail: 0 }); // keyboard or assistive technology
  assert.equal(shown().value, "0.2");
});

test("arrow keys, Home and End work on the number, a tap on it goes back to 1", () => {
  start();
  flip(true);
  for (const [name, value] of [["ArrowUp", "1.1"], ["ArrowRight", "1.2"], ["ArrowDown", "1.1"], ["ArrowLeft", "1.0"], ["End", "2.0"], ["Home", "0.1"], ["a", "0.1"]]) {
    key(name);
    assert.equal(shown().value, value, name);
  }
  assert.equal(spin.dataset.changed, true);
  fire(spin, "click");
  assert.equal(body().control_vector, true);
  assert.equal(spin.dataset.changed, false);
});

test("above 1 it says so, to the eye and to a screen reader", () => {
  start();
  flip(true);
  assert.equal(spin.dataset.above, false);
  assert.equal(spin.ariaValueText, "1.0");
  step(1.5);
  assert.equal(spin.dataset.above, true);
  assert.equal(spin.ariaValueNow, "1.5");
  assert.equal(spin.ariaValueText, "1.5, above the tested strength");
  assert.match(spin.title, /above the tested strength/i);
});

test("a remembered value between steps moves to the nearest one", () => {
  start();
  storage.set("legion.controlVector", JSON.stringify({ off: { on: true, strength: 0.65 } }));
  open(null);
  assert.equal(body().control_vector, 0.7);
  assert.deepEqual([0, 0.04, 0.33, 0.95, 1.05, 1.96].map(toStep), [0.1, 0.1, 0.3, 1, 1.1, 2]);
});

test("each chat keeps its setting; a new chat takes the model's last used one", () => {
  start();
  flip(true);
  step(0.5);
  state.convId = "a"; // the first message creates the conversation, then the request is built
  assert.equal(body().control_vector, 0.5);
  open(null);
  assert.equal(shown().value, "0.5"); // last used
  flip(false);
  state.convId = "b";
  assert.equal(body().control_vector, false);
  open("a");
  assert.deepEqual(shown(), { toggle: true, stepper: true, on: true, value: "0.5" });
  step(1.2); // saved without sending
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
