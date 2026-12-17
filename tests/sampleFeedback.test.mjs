import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

test("sample scores and navigation work while feedback loads and when offline", async (t) => {
  const elements = {};
  globalThis.document = {
    createElement: () => ({}),
    getElementById: id => elements[id] ??= {
      dataset: {},
      addEventListener(type, handler) { this[type] = handler; },
      appendChild() {}, querySelector() {}, setAttribute() {}, removeAttribute() {}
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
  await elements["sample-btn"].click();
  const explanation = elements["decision-explanation"];
  assert.match(explanation.textContent, /Generating/);
  const rows = readFileSync(new URL("../symbolic/examples/turns.jsonl", import.meta.url), "utf8")
    .trim().split(/\r?\n/).map(line => JSON.parse(line));
  const index = rows.findIndex(row => row.turn === 8);
  elements["decision-select"].change({ target: { value: String(index) } });
  assert.equal(elements["played-probability"].textContent, "72% win chance");
  assert.equal(elements["suggested-probability"].textContent, "90% win chance");
  feedback.resolve(Response.json({
    replayId: "gen9randombattle-0000000000", player: "p1",
    decisions: rows.map(row => ({ ...row, explanation: "Feedback for turn " + row.turn }))
  }));
  await new Promise(setImmediate);
  assert.equal(explanation.textContent, "Feedback for turn 8");
  assert.equal(elements["played-probability"].textContent, "72% win chance");
  await elements["sample-btn"].click();
  await new Promise(setImmediate);
  assert.match(explanation.textContent, /local server/);
  assert.equal(elements["next-btn"].disabled, false);
  assert.equal(elements["played-probability"].hidden, false);
});
