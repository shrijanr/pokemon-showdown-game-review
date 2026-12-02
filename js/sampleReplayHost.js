// host page for the bundled sample replay iframe

const CHANNEL = "psgr-sample-frame";
const iframe = document.getElementById("replay-frame");
const pending = new Map();
let nextRequestId = 1;
let frameReady = false;
let replayPayload = null;
let initSent = false;

function parseGame1Html(htmlText) { // pulls log data and metadata from game1.html
  const parser = new DOMParser();
  const doc = parser.parseFromString(htmlText, "text/html");
  const logEl = doc.querySelector("script.battle-log-data");
  const idInput = doc.querySelector('input[name="replayid"]');
  const titleEl = doc.querySelector("title");
  const headingEl = doc.querySelector("h1");

  return {
    replayId: idInput?.value?.trim() || "gen9randombattle-0000000000",
    log: logEl?.textContent || "",
    title: titleEl?.textContent?.trim() || "[Gen 9] Random Battle replay: Alice vs. Bob",
    headingHtml: headingEl?.innerHTML || "<strong>[Gen 9] Random Battle</strong><br />Alice vs. Bob"
  };
}

function trySendInit() { // sends replay log once both iframe and html fetch are ready
  if (initSent || !frameReady || !replayPayload || !iframe.contentWindow) {
    return;
  }
  initSent = true;
  document.title = replayPayload.title;
  iframe.contentWindow.postMessage(
    {
      channel: CHANNEL,
      source: "host",
      type: "INIT_REPLAY",
      ...replayPayload
    },
    "*" // sandboxed frame has an opaque origin
  );
}

function sendToFrame(type, payload = {}, timeoutMs = 4000) { // request/response bridge to sandboxed iframe
  if (!iframe.contentWindow) {
    return Promise.reject(new Error("Sample replay frame is unavailable."));
  }
  const requestId = `sreq-${Date.now()}-${nextRequestId++}`;

  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pending.delete(requestId);
      reject(new Error(`Timed out waiting for sample replay (${type}).`));
    }, timeoutMs);

    pending.set(requestId, { resolve, timer });
    iframe.contentWindow.postMessage(
      {
        channel: CHANNEL,
        source: "host",
        type,
        requestId,
        ...payload
      },
      "*"
    );
  });
}

window.addEventListener("message", (event) => {
  if (event.source !== iframe.contentWindow) {
    return;
  }
  const msg = event.data;
  if (!msg || msg.channel !== CHANNEL || msg.source !== "frame") {
    return;
  }

  if (msg.type === "FRAME_READY") {
    frameReady = true;
    trySendInit();
    return;
  }

  if (msg.requestId && pending.has(msg.requestId)) {
    const entry = pending.get(msg.requestId);
    pending.delete(msg.requestId);
    clearTimeout(entry.timer);
    entry.resolve(msg);
    return;
  }

  if (msg.type === "REPLAY_TURN_CHANGED") { // forwards turn updates from the replay to the sidepanel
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

iframe.addEventListener("load", () => {
  frameReady = true;
  trySendInit();
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => { // handles sidepanel state and seek requests
  if (!msg || typeof msg.type !== "string") {
    return false;
  }

  if (msg.type === "GET_REPLAY_STATE") {
    sendToFrame("GET_REPLAY_STATE")
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: err.message }));
    return true;
  }

  if (msg.type === "SEEK_TURN") {
    sendToFrame("SEEK_TURN", { turn: msg.turn })
      .then((res) => sendResponse(res))
      .catch((err) => sendResponse({ ok: false, error: err.message }));
    return true;
  }

  return false;
});

// load bundled game1.html from the extension package
fetch(chrome.runtime.getURL("symbolic/examples/game1.html"))
  .then((res) => res.text())
  .then((htmlText) => {
    replayPayload = parseGame1Html(htmlText);
    trySendInit();
  })
  .catch((err) => {
    console.error("Failed to load symbolic/examples/game1.html:", err);
  });
