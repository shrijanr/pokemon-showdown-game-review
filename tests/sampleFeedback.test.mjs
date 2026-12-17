import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

test("sample scores and navigation work while feedback loads and when offline", async (t) => {
  const elements = {};
  const preferences = new Map();
  const storage = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
  Object.defineProperty(globalThis, "localStorage", {
    configurable: true,
    value: {
      getItem: key => preferences.get(key) ?? null,
      setItem: (key, value) => preferences.set(key, value)
    }
  });
  t.after(() => {
    if (storage) Object.defineProperty(globalThis, "localStorage", storage);
    else delete globalThis.localStorage;
  });
  globalThis.document = {
    documentElement: { dataset: {} },
    createElement: () => ({}),
    getElementById: id => elements[id] ??= {
      dataset: {},
      addEventListener(type, handler) { this[type] = handler; },
      appendChild() {}, querySelector() {}, setAttribute(name, value) { this[name] = value; }, removeAttribute() {}
    }
  };
  t.after(() => { delete globalThis.document; });
  const feedback = Promise.withResolvers();
  let calls = 0;
  t.mock.method(globalThis, "fetch", async url => {
    if (url.endsWith("/api/example")) {
      if (++calls === 1) return feedback.promise;
      throw new Error("Offline");
    }
    return new Response(readFileSync(new URL("../" + url, import.meta.url)));
  });
  await import("../js/sidepanel.js");
  const theme = elements["theme-toggle"];
  assert.equal(document.documentElement.dataset.theme, "light");
  theme.click();
  assert.equal(document.documentElement.dataset.theme, "dark");
  assert.equal(theme["aria-pressed"], "true");
  assert.equal(preferences.get("battle-review-theme"), "dark");
  const setup = elements["setup-toggle"];
  const form = elements["review-form"];
  assert.equal(setup.hidden, true);
  assert.equal(form.hidden, false);
  await elements["sample-btn"].click();
  assert.equal(form.hidden, true);
  assert.equal(setup.hidden, false);
  setup.click();
  assert.equal(form.hidden, false);
  setup.click();
  assert.equal(form.hidden, true);
  const explanation = elements["decision-explanation"];
  assert.match(explanation.textContent, /Generating/);
  const rows = readFileSync(new URL("../symbolic/examples/turns.jsonl", import.meta.url), "utf8")
    .trim().split(/\r?\n/).map(line => JSON.parse(line));
  const index = rows.findIndex(row => row.turn === 8);
  const tone = () => elements["decision-view"].dataset.tone;
  const engineIndex = rows.findIndex(row => row.played === row.preferred);
  elements["decision-select"].change({ target: { value: String(engineIndex) } });
  assert.equal(tone(), "engine");
  elements["decision-select"].change({ target: { value: String(index) } });
  assert.equal(tone(), "alternative");
  assert.equal(document.documentElement.dataset.theme, "dark");
  theme.click();
  assert.equal(theme["aria-pressed"], "false");
  assert.equal(preferences.get("battle-review-theme"), "light");
  assert.equal(elements["played-probability"].textContent, "72% win chance");
  assert.equal(elements["suggested-probability"].textContent, "90% win chance");
  assert.equal(elements["played-meter"].value, rows[index].action_scores[rows[index].played]);
  assert.equal(elements["suggested-meter"].value, rows[index].action_scores[rows[index].preferred]);
  assert.equal(elements["sample-note"].textContent, `Alice vs. Bob · ${index + 1}/${rows.length}`);
  setup.click();
  const grades = ["Good", "Inaccuracy", "Mistake", "Blunder", "Unreviewed"];
  feedback.resolve(Response.json({
    replayId: "gen9randombattle-0000000000", player: "p1",
    decisions: rows.map((row, i) => ({ ...row, label: grades[i], explanation: "Feedback for turn " + row.turn }))
  }));
  await new Promise(setImmediate);
  assert.equal(explanation.textContent, "Feedback for turn 8");
  assert.equal(form.hidden, false, "feedback must not collapse setup while editing");
  assert.equal(elements["played-probability"].textContent, "72% win chance");
  for (const [i, expected] of ["positive", "caution", "negative", "negative", "neutral"].entries()) {
    elements["decision-select"].change({ target: { value: String(i) } });
    assert.equal(tone(), expected);
  }
  await elements["sample-btn"].click();
  await new Promise(setImmediate);
  assert.match(explanation.textContent, /local server/);
  assert.equal(elements["next-btn"].disabled, false);
  assert.equal(elements["played-probability"].hidden, false);
  assert.equal(elements["played-meter"].hidden, false);
  assert.equal(elements["played-meter"].value, rows[0].action_scores[rows[0].played]);
});
