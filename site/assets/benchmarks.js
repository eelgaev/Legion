// Benchmarks pages: the filters and the copy buttons. Without JavaScript both stay hidden and everything is shown.
// With few results the page has no filters.
const form = document.querySelector(".filters");
const cards = [...document.querySelectorAll(".result")];
const names = [...(form?.querySelectorAll("select") ?? [])].map((s) => s.name);
const ofCard = ["model", "machine", "vendor"]; // the others choose tests inside a card
const best = (card) => Math.max(...[...card.querySelectorAll("tbody tr:not([hidden])")].map((r) => +r.dataset.write));

function apply() {
  const want = names.map((n) => [n, form.elements[n].value]).filter(([, v]) => v);
  const fits = (el, some) => some.every(([n, v]) => el.dataset[n] === v);
  const forCard = want.filter(([n]) => ofCard.includes(n));
  const forTest = want.filter(([n]) => !ofCard.includes(n));
  let shown = 0;
  for (const card of cards) {
    for (const row of card.querySelectorAll("tbody tr")) row.hidden = !fits(row, forTest);
    for (const table of card.querySelectorAll("table")) table.hidden = !table.querySelector("tbody tr:not([hidden])");
    card.hidden = !fits(card, forCard) || !card.querySelector("table:not([hidden])");
    shown += !card.hidden;
  }
  for (const box of document.querySelectorAll(".bench")) {
    box.hidden = !box.querySelector(".result:not([hidden])");
    // Fastest first among the tests that are shown.
    box.querySelector(".results").append(...[...box.querySelectorAll(".result")].sort((a, b) => best(b) - best(a)));
  }
  const all = `${cards.length} ${cards.length === 1 ? "result" : "results"}`;
  form.querySelector("output").textContent = shown === cards.length ? all : `${shown} of ${all}`;
  // The choice stays in the address, and goes along to the other view.
  const query = new URLSearchParams(want).toString();
  history.replaceState(null, "", (query ? "?" + query : location.pathname) + location.hash);
  for (const a of document.querySelectorAll(".tabs a")) a.search = query;
}

function start() {
  const given = new URLSearchParams(location.search);
  for (const n of names) {
    form.elements[n].value = given.get(n) ?? "";
    if (form.elements[n].selectedIndex < 0) form.elements[n].value = "";
  }
  form.addEventListener("change", apply);
  form.addEventListener("submit", (e) => e.preventDefault());
  form.addEventListener("reset", () => setTimeout(apply));
  form.hidden = false;
  apply();
}
if (form) start();

for (const button of document.querySelectorAll(".copy")) {
  button.hidden = false;
  button.addEventListener("click", async () => {
    const code = button.parentElement.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      button.textContent = "Copied";
    } catch {
      // No clipboard access (a page opened without https): select it for Ctrl+C.
      getSelection().selectAllChildren(code);
      button.textContent = "Selected";
    }
    setTimeout(() => { button.textContent = "Copy"; }, 1500);
  });
}
