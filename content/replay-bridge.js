// src/content/replay-bridge.js
// bridges the sidepanel with the pokemon showdown replay in the browser page seamlessly
// so that the replay can be controlled from the sidepanel
// and vice versa, so the browser replay page can update the sidepanel


(() => {
  if (window.__psgrBridgeInstalled) {
    return;
  }
  window.__psgrBridgeInstalled = true;

  const CHANNEL = "psgr-sync";
  let lastEmittedTurn = null;
  let lastCommandedTurn = null;
  let suppressUntil = 0;
  let hookedBattle = null;

  function getBattleInstance() {
    if (window.battle) {
      return window.battle;
    }
    if (window.Replays?.battle) {
      return window.Replays.battle;
    }
    return null;
  }

  function getReplayId() {
    const hiddenId = document.querySelector('input[name="replayid"]')?.value?.trim();
    if (hiddenId) {
      return hiddenId;
    }
    const raw = window.location.pathname.replace(/^\/+|\/+$/g, "");
    return raw.replace(/\.(?:json|log)$/i, "");
  }

  function postToContent(payload) {
    window.postMessage(
      {
        channel: CHANNEL,
        source: "bridge",
        ...payload
      },
      window.location.origin
    );
  }

  function getDisplayedTurn(b) {
    // showdown stops right before a turn's moves play, so subtract 1 unless the battle ended
    const raw = Number.isFinite(b.turn) ? b.turn : 0;
    if (b.ended) {
      return raw;
    }
    return raw > 0 ? Math.max(0, raw - 1) : 0;
  }

  function emitTurnIfChanged() {
    const b = getBattleInstance();
    if (!b || b.seeking !== null) {
      return;
    }

    const currentTurn = getDisplayedTurn(b);
    if (currentTurn === lastEmittedTurn) {
      return;
    }

    lastEmittedTurn = currentTurn;

    if (Date.now() < suppressUntil && currentTurn === lastCommandedTurn) {
      lastCommandedTurn = null;
      suppressUntil = 0;
      return;
    }

    lastCommandedTurn = null;
    suppressUntil = 0;

    postToContent({
      type: "REPLAY_TURN_CHANGED",
      replayId: getReplayId(),
      turn: currentTurn,
      paused: Boolean(b.paused),
      ended: Boolean(b.ended)
    });
  }

  function hookBattleInstance(b) {
    if (!b || hookedBattle === b) {
      return;
    }
    hookedBattle = b;

    // include winner/endLastTurn so the final turn updates when the battle finishes
    for (const methodName of ["setTurn", "stopSeeking", "resetStep", "winner", "endLastTurn"]) {
      const original = b[methodName];
      if (typeof original === "function") {
        b[methodName] = function (...args) {
          const result = original.apply(this, args);
          emitTurnIfChanged();
          return result;
        };
      }
    }

    lastEmittedTurn = getDisplayedTurn(b);
  }

  function ensureBattleHooked() {
    const b = getBattleInstance();
    if (b && hookedBattle !== b) {
      hookBattleInstance(b);
    }
    emitTurnIfChanged();
  }

  setInterval(ensureBattleHooked, 200);
  ensureBattleHooked();

  window.addEventListener("message", (event) => {
    if (event.source !== window) {
      return;
    }
    const msg = event.data;
    if (!msg || msg.channel !== CHANNEL || msg.source !== "content") {
      return;
    }

    if (msg.type === "GET_REPLAY_STATE") {
      const b = getBattleInstance();
      if (!b) {
        postToContent({
          type: "REPLAY_STATE_RESPONSE",
          requestId: msg.requestId,
          ok: false,
          replayId: getReplayId()
        });
        return;
      }

      hookBattleInstance(b);
      postToContent({
        type: "REPLAY_STATE_RESPONSE",
        requestId: msg.requestId,
        ok: true,
        replayId: getReplayId(),
        turn: getDisplayedTurn(b),
        paused: Boolean(b.paused),
        ended: Boolean(b.ended),
        p1Name: b.p1?.name ?? null,
        p2Name: b.p2?.name ?? null,
        stepQueue: Array.isArray(b.stepQueue) ? b.stepQueue.map(String) : []
      });
      return;
    }

    if (msg.type === "SEEK_TURN") {
      const b = getBattleInstance();
      if (!b || typeof b.seekTurn !== "function") {
        postToContent({
          type: "SEEK_TURN_RESPONSE",
          requestId: msg.requestId,
          ok: false
        });
        return;
      }

      hookBattleInstance(b);
      const targetTurn = Math.max(0, Math.floor(Number(msg.turn) || 0));
      // seek to turn + 1 so the target turn's played moves show up in the battle log
      const seekTarget = targetTurn > 0 ? targetTurn + 1 : 0;
      lastCommandedTurn = targetTurn;
      suppressUntil = Date.now() + 600;

      if (getDisplayedTurn(b) !== targetTurn) {
        b.seekTurn(seekTarget);
      }
      if (!b.paused && typeof b.pause === "function") {
        b.pause();
      }

      lastEmittedTurn = getDisplayedTurn(b);
      if (b.seeking === null && lastEmittedTurn === targetTurn) {
        lastCommandedTurn = null;
        suppressUntil = 0;
      }

      postToContent({
        type: "SEEK_TURN_RESPONSE",
        requestId: msg.requestId,
        ok: true,
        turn: lastEmittedTurn
      });
    }
  });
})();
