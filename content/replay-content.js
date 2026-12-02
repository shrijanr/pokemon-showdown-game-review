(() => {
  if (window.__psgrContentInstalled) {
    return;
  }
  window.__psgrContentInstalled = true;

  const CHANNEL = "psgr-sync";
  const pending = new Map();
  let nextRequestId = 1;

  function sendToBridge(type, payload = {}, timeoutMs = 3000) {
    const requestId = `req-${Date.now()}-${nextRequestId++}`;

    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        pending.delete(requestId);
        reject(new Error(`Timed out waiting for replay bridge (${type}).`));
      }, timeoutMs);

      pending.set(requestId, { resolve, timer });

      window.postMessage(
        {
          channel: CHANNEL,
          source: "content",
          type,
          requestId,
          ...payload
        },
        window.location.origin
      );
    });
  }

  window.addEventListener("message", (event) => {
    if (event.source !== window) {
      return;
    }
    const msg = event.data;
    if (!msg || msg.channel !== CHANNEL || msg.source !== "bridge") {
      return;
    }

    if (msg.requestId && pending.has(msg.requestId)) {
      const entry = pending.get(msg.requestId);
      pending.delete(msg.requestId);
      clearTimeout(entry.timer);
      entry.resolve(msg);
      return;
    }

    if (msg.type === "REPLAY_TURN_CHANGED") {
      chrome.runtime
        .sendMessage({
          type: "REPLAY_TURN_CHANGED",
          replayId: msg.replayId,
          turn: msg.turn,
          paused: msg.paused,
          ended: msg.ended
        })
        .catch(() => {});
    }
  });

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg.type !== "string") {
      return false;
    }

    if (msg.type === "GET_REPLAY_STATE") {
      sendToBridge("GET_REPLAY_STATE")
        .then((res) => sendResponse(res))
        .catch((err) => sendResponse({ ok: false, error: err.message }));
      return true;
    }

    if (msg.type === "SEEK_TURN") {
      sendToBridge("SEEK_TURN", { turn: msg.turn })
        .then((res) => sendResponse(res))
        .catch((err) => sendResponse({ ok: false, error: err.message }));
      return true;
    }

    return false;
  });
})();
