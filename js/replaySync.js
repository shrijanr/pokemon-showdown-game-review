import { detectLocalExampleUrl, validateReplayUrl } from "./validation.js";

function hasTabApis() {
  return typeof chrome !== "undefined" && Boolean(chrome.tabs?.query);
}

function isSidepanelUrl(url) {
  const sidepanelUrl = chrome.runtime?.getURL?.("sidepanel.html") ?? "";
  return Boolean(url && sidepanelUrl && url.startsWith(sidepanelUrl));
}

function isSampleReplayUrl(url) {
  const sampleUrl = chrome.runtime?.getURL?.("sample-replay.html") ?? "";
  return Boolean(url && sampleUrl && url.startsWith(sampleUrl));
}

async function getPrimaryTargetTab() {
  if (!hasTabApis()) {
    return null;
  }

  const currentTabs = await chrome.tabs.query({ active: true, currentWindow: true });
  const activeTab = currentTabs[0] ?? null;

  if (activeTab && activeTab.url && !isSidepanelUrl(activeTab.url)) {
    return activeTab;
  }

  // fallback for standalone extension tabs: find an active non-sidepanel webpage or sample-replay tab
  const allActive = await chrome.tabs.query({ active: true });
  const targetTab = allActive.find(
    (tab) =>
      tab.url &&
      !isSidepanelUrl(tab.url) &&
      !tab.url.startsWith("chrome://") &&
      (!tab.url.startsWith("chrome-extension://") || isSampleReplayUrl(tab.url))
  );
  return targetTab ?? activeTab;
}

/**
 * Inspect the currently focused tab and return replay info if it is a valid Showdown replay URL
 * or the local symbolic Game 1 replay served by symbolic/server.py.
 * @returns {Promise<{ tabId: number, url: string, normalizedUrl: string, replayId: string, isDirectReplayPage: boolean, isLocalExample: boolean } | null>}
 */
export async function getFocusedReplayTab() {
  const tab = await getPrimaryTargetTab();
  if (!tab || !tab.id || !tab.url || isSampleReplayUrl(tab.url)) {
    return null;
  }

  const localExample = detectLocalExampleUrl(tab.url);
  if (localExample) {
    return {
      tabId: tab.id,
      url: tab.url,
      normalizedUrl: localExample.normalizedUrl,
      replayId: localExample.replayId,
      isDirectReplayPage: true,
      isLocalExample: true
    };
  }

  const check = validateReplayUrl(tab.url);
  if (!check.valid || !check.replayId || !check.normalizedUrl) {
    return null;
  }

  let isDirectReplayPage = false;
  try {
    isDirectReplayPage = new URL(tab.url).hostname.toLowerCase() === "replay.pokemonshowdown.com";
  } catch {
    isDirectReplayPage = false;
  }

  return {
    tabId: tab.id,
    url: tab.url,
    normalizedUrl: check.normalizedUrl,
    replayId: check.replayId,
    isDirectReplayPage,
    isLocalExample: false
  };
}

function waitForTabComplete(tabId, expectedSubstring, timeoutMs = 8000) {
  return new Promise((resolve) => {
    let settled = false;

    function finish(tabInfo) {
      if (settled) {
        return;
      }
      settled = true;
      clearTimeout(timer);
      chrome.tabs.onUpdated.removeListener(onUpdated);
      resolve(tabInfo);
    }

    function onUpdated(updatedTabId, changeInfo, tab) {
      if (updatedTabId !== tabId) {
        return;
      }
      if (changeInfo.status === "complete" && (!expectedSubstring || tab?.url?.includes(expectedSubstring))) {
        finish(tab);
      }
    }

    const timer = setTimeout(() => {
      chrome.tabs
        .get(tabId)
        .then((tab) => finish(tab))
        .catch(() => finish(null));
    }, timeoutMs);

    chrome.tabs.onUpdated.addListener(onUpdated);
  });
}

// opens or reuses the bundled sample-replay.html viewer tab side-by-side without a local server
export async function ensureSampleReplayTabOpen() {
  if (!hasTabApis() || !chrome.runtime?.getURL) {
    return null;
  }

  const sampleUrl = chrome.runtime.getURL("sample-replay.html");
  const tab = await getPrimaryTargetTab();

  if (!tab || !tab.id) {
    const created = await chrome.tabs.create({ url: sampleUrl, active: true });
    if (!created?.id) {
      return null;
    }
    const readyTab = await waitForTabComplete(created.id, "sample-replay.html");
    return { tabId: created.id, url: readyTab?.url ?? sampleUrl };
  }

  if (tab.url?.startsWith(sampleUrl)) {
    if (tab.status !== "complete") {
      await waitForTabComplete(tab.id, "sample-replay.html");
    }
    return { tabId: tab.id, url: tab.url };
  }

  await chrome.tabs.update(tab.id, { url: sampleUrl });
  const readyTab = await waitForTabComplete(tab.id, "sample-replay.html");
  return { tabId: tab.id, url: readyTab?.url ?? sampleUrl };
}

/**
 * Ensure the active browser tab displays the target replay URL side-by-side.
 * @param {string} normalizedUrl
 * @param {string} replayId
 * @returns {Promise<{ tabId: number, url: string } | null>}
 */
export async function ensureReplayTabOpen(normalizedUrl, replayId) {
  if (!hasTabApis()) {
    return null;
  }

  let expectedHost = "replay.pokemonshowdown.com";
  try {
    expectedHost = new URL(normalizedUrl).hostname.toLowerCase();
  } catch {
    expectedHost = "replay.pokemonshowdown.com";
  }

  const tab = await getPrimaryTargetTab();
  if (!tab || !tab.id) {
    const created = await chrome.tabs.create({ url: normalizedUrl, active: true });
    if (!created?.id) {
      return null;
    }
    const readyTab = await waitForTabComplete(created.id, expectedHost);
    return { tabId: created.id, url: readyTab?.url ?? normalizedUrl };
  }

  const currentCheck = tab.url ? validateReplayUrl(tab.url) : null;
  let currentHost = "";
  try {
    currentHost = tab.url ? new URL(tab.url).hostname.toLowerCase() : "";
  } catch {
    currentHost = "";
  }

  if (currentCheck?.valid && currentCheck.replayId === replayId && currentHost === expectedHost) {
    if (tab.status !== "complete") {
      await waitForTabComplete(tab.id, expectedHost);
    }
    return { tabId: tab.id, url: tab.url };
  }

  await chrome.tabs.update(tab.id, { url: normalizedUrl });
  const readyTab = await waitForTabComplete(tab.id, expectedHost);
  return { tabId: tab.id, url: readyTab?.url ?? normalizedUrl };
}

async function injectBridgeFiles(tabId) {
  if (!chrome.scripting?.executeScript) {
    return;
  }
  const tab = await chrome.tabs.get(tabId).catch(() => null);
  if (!tab?.url || !tab.url.startsWith("http")) { // skip extension pages like sample-replay.html
    return;
  }
  await chrome.scripting.executeScript({
    target: { tabId },
    files: ["content/replay-bridge.js"],
    world: "MAIN"
  });
  await chrome.scripting.executeScript({
    target: { tabId },
    files: ["content/replay-content.js"],
    world: "ISOLATED"
  });
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/**
 * Ensure the replay sync bridge is active in the tab and return the replay state.
 * @param {number} tabId
 */
export async function getReplayStateFromTab(tabId) {
  if (!hasTabApis() || !tabId) {
    return null;
  }

  for (let attempt = 0; attempt < 25; attempt++) {
    try {
      const response = await chrome.tabs.sendMessage(tabId, { type: "GET_REPLAY_STATE" });
      if (response && response.ok) {
        return response;
      }
    } catch {
      if (attempt === 0) {
        try {
          await injectBridgeFiles(tabId);
        } catch {
          return null;
        }
      }
    }
    await delay(200);
  }

  return null;
}

/**
 * Seek the replay tab to the given turn and pause playback.
 * @param {number | null} tabId
 * @param {number} turn
 */
export async function seekReplayTabToTurn(tabId, turn) {
  if (!hasTabApis() || !tabId || !Number.isFinite(turn)) {
    return { ok: false };
  }

  try {
    const response = await chrome.tabs.sendMessage(tabId, {
      type: "SEEK_TURN",
      turn
    });
    if (response?.ok) {
      return response;
    }
  } catch {
    try {
      await injectBridgeFiles(tabId);
      const retry = await chrome.tabs.sendMessage(tabId, {
        type: "SEEK_TURN",
        turn
      });
      return retry ?? { ok: false };
    } catch {
      return { ok: false };
    }
  }

  return { ok: false };
}

/**
 * Subscribe to browser tab focus/navigation changes and replay turn-change messages.
 * @param {{ onFocusedTabChanged: () => void, onReplayTurnChanged: (msg: { replayId: string, turn: number, paused: boolean, ended: boolean, tabId?: number }) => void }} handlers
 */
export function subscribeToTabAndReplayEvents({ onFocusedTabChanged, onReplayTurnChanged }) {
  if (typeof chrome === "undefined") {
    return;
  }

  if (chrome.tabs?.onActivated) {
    chrome.tabs.onActivated.addListener(() => {
      onFocusedTabChanged();
    });
  }

  if (chrome.tabs?.onUpdated) {
    chrome.tabs.onUpdated.addListener((_tabId, changeInfo, tab) => {
      if (tab?.active && (changeInfo.url || changeInfo.status === "complete")) {
        onFocusedTabChanged();
      }
    });
  }

  if (chrome.windows?.onFocusChanged) {
    chrome.windows.onFocusChanged.addListener(() => {
      onFocusedTabChanged();
    });
  }

  if (chrome.runtime?.onMessage) {
    chrome.runtime.onMessage.addListener((msg, sender) => {
      if (msg && msg.type === "REPLAY_TURN_CHANGED") {
        onReplayTurnChanged({
          ...msg,
          tabId: sender?.tab?.id
        });
      }
    });
  }
}
