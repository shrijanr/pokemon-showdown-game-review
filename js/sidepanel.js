import { validatePlayer, validateReplayUrl } from "./validation.js";
import {
  API_CONFIG,
  buildReplayReview,
  countTeamSheetPokemon,
  fetchLiveReview,
  fetchShowdownReplayJson,
  loadExampleTeamSheet,
  loadSampleReview,
  tryLocalExampleApi
} from "./reviewService.js";
import { createRenderer } from "./renderer.js";
import {
  ensureReplayTabOpen,
  ensureSampleReplayTabOpen,
  getFocusedReplayTab,
  getReplayStateFromTab,
  seekReplayTabToTurn,
  subscribeToTabAndReplayEvents
} from "./replaySync.js";

const elements = {
  sampleIndicator: document.getElementById("sample-indicator"),
  reviewForm: document.getElementById("review-form"),
  setupToggle: document.getElementById("setup-toggle"),
  themeToggle: document.getElementById("theme-toggle"),
  replayUrlInput: document.getElementById("replay-url"),
  loadFocusedBtn: document.getElementById("load-focused-btn"),
  urlError: document.getElementById("url-error"),
  playerSelect: document.getElementById("player-select"),
  reviewBtn: document.getElementById("review-btn"),
  teamSheetToggle: document.getElementById("team-sheet-toggle"),
  loadExampleTeamBtn: document.getElementById("load-example-team-btn"),
  teamSheetBody: document.getElementById("team-sheet-body"),
  teamSheetInput: document.getElementById("team-sheet-input"),
  teamSheetMeta: document.getElementById("team-sheet-meta"),
  clearTeamBtn: document.getElementById("clear-team-btn"),
  sampleBtn: document.getElementById("sample-btn"),
  requestStatus: document.getElementById("request-status"),
  decisionView: document.getElementById("decision-view"),
  sampleNote: document.getElementById("sample-note"),
  decisionHeading: document.getElementById("decision-heading"),
  decisionLabel: document.getElementById("decision-label"),
  playedAction: document.getElementById("played-action"),
  suggestedAction: document.getElementById("suggested-action"),
  playedProbability: document.getElementById("played-probability"),
  suggestedProbability: document.getElementById("suggested-probability"),
  playedMeter: document.getElementById("played-meter"),
  suggestedMeter: document.getElementById("suggested-meter"),
  decisionExplanation: document.getElementById("decision-explanation"),
  feedbackHeading: document.getElementById("feedback-heading"),
  prevBtn: document.getElementById("prev-btn"),
  decisionSelect: document.getElementById("decision-select"),
  nextBtn: document.getElementById("next-btn")
};

const state = {
  setupOpen: true,
  review: null,
  currentIndex: 0,
  isLoading: false,
  urlError: "",
  requestMessage: "",
  requestMessageType: "info",
  focusedReplay: null,
  syncedTabId: null,
  syncedReplayId: null,
  teamSheet: "",
  teamSheetOpen: false,
  teamSheetSource: "",
  teamSheetCount: 0
};

const renderer = createRenderer(elements);

function applyTheme(dark) {
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  elements.themeToggle.setAttribute("aria-pressed", String(dark));
  elements.themeToggle.title = dark ? "Switch to light mode" : "Switch to dark mode";
}

const themeKey = "battle-review-theme";
applyTheme(localStorage.getItem(themeKey) === "dark");
elements.themeToggle.addEventListener("click", () => {
  applyTheme(document.documentElement.dataset.theme !== "dark");
  localStorage.setItem(themeKey, document.documentElement.dataset.theme);
});

function updateAndRender(patch) {
  Object.assign(state, patch);
  renderer.render(state);
}

elements.setupToggle.addEventListener("click", () => {
  updateAndRender({ setupOpen: !state.setupOpen });
});

function findIndexForTurn(decisions, turn) {
  if (!decisions || decisions.length === 0) {
    return 0;
  }
  if (!Number.isFinite(turn) || turn <= 0) {
    return 0;
  }
  const exactIndex = decisions.findIndex((d) => d.turn === turn);
  if (exactIndex >= 0) {
    return exactIndex;
  }
  // If turns.jsonl omitted a turn (e.g., forced switch), stay on the latest prior decision.
  let bestPrior = -1;
  for (let i = 0; i < decisions.length; i++) {
    if (decisions[i].turn <= turn) {
      bestPrior = i;
    } else {
      break;
    }
  }
  return bestPrior >= 0 ? bestPrior : 0;
}

async function refreshFocusedReplay() {
  try {
    const focused = await getFocusedReplayTab();
    const prevKey = state.focusedReplay ? `${state.focusedReplay.tabId}:${state.focusedReplay.replayId}` : "";
    const nextKey = focused ? `${focused.tabId}:${focused.replayId}` : "";
    if (prevKey !== nextKey || Boolean(state.focusedReplay) !== Boolean(focused)) {
      updateAndRender({ focusedReplay: focused });
    }
  } catch {
    if (state.focusedReplay) {
      updateAndRender({ focusedReplay: null });
    }
  }
}

let pendingExample;

async function loadExampleFeedback(review) {
  if (review.decisions.every(d => d.explanation)) return;

  // Keep navigation available while the local model processes the sample.
  const pendingReview = { ...review, feedbackPending: true };
  updateAndRender({ review: pendingReview });
  pendingExample ??= tryLocalExampleApi().finally(() => { pendingExample = null; });
  const result = await pendingExample;
  if (state.review !== pendingReview) return;

  const matches = result?.replayId === review.replayId && result.player === review.player;
  const decisions = review.decisions.map((decision, index) => {
    const generated = matches && result.decisions[index];
    if (!generated?.explanation || generated.id !== decision.id ||
        generated.playedAction !== decision.playedAction ||
        generated.suggestedAction !== decision.suggestedAction) return decision;
    return { ...decision, explanation: generated.explanation, label: generated.label };
  });
  updateAndRender({ review: { ...review, decisions, generatedFeedback: matches,
    feedbackError: result ? "" : "Couldn’t load feedback from the local server. Check the server and reload the sample." } });
}

async function loadLocalExampleIntoPanel({ tabId, replayId, source = "replay" }) {
  const replayState = tabId ? await getReplayStateFromTab(tabId) : null;
  const exampleReview = await loadSampleReview({ source });
  const currentReplayTurn = replayState?.ok && replayState.turn > 0 ? replayState.turn : 1;
  const initialIndex = findIndexForTurn(exampleReview.decisions, currentReplayTurn);
  const targetTurn = exampleReview.decisions[initialIndex]?.turn ?? 1;

  elements.playerSelect.value = exampleReview.player || "p1";

  updateAndRender({
    review: exampleReview,
    setupOpen: false,
    currentIndex: initialIndex,
    isLoading: false,
    urlError: "",
    requestMessage: "",
    requestMessageType: "info",
    syncedTabId: tabId ?? null,
    syncedReplayId: replayId ?? exampleReview.replayId
  });
  void loadExampleFeedback(exampleReview);

  if (tabId && (!replayState?.ok || replayState.turn !== targetTurn)) {
    seekReplayTabToTurn(tabId, targetTurn);
  }
}

async function loadReplayIntoPanel({ tabId, replayId, player }) {
  const replayState = tabId ? await getReplayStateFromTab(tabId) : null;
  let review;

  if (replayState?.ok && Array.isArray(replayState.stepQueue) && replayState.stepQueue.length > 0) {
    review = buildReplayReview({
      replayId,
      log: replayState.stepQueue,
      player,
      players: {
        p1: replayState.p1Name ?? null,
        p2: replayState.p2Name ?? null
      }
    });
  } else {
    const json = await fetchShowdownReplayJson(replayId);
    review = buildReplayReview({
      replayId,
      log: json.log,
      player,
      players: json.players ?? null,
      format: json.format ?? ""
    });
  }

  const currentReplayTurn = replayState?.ok && replayState.turn > 0 ? replayState.turn : 1;
  const initialIndex = findIndexForTurn(review.decisions, currentReplayTurn);
  const targetTurn = review.decisions[initialIndex]?.turn ?? 1;

  updateAndRender({
    review,
    setupOpen: false,
    currentIndex: initialIndex,
    isLoading: false,
    urlError: "",
    requestMessage: "",
    requestMessageType: "info",
    syncedTabId: tabId ?? null,
    syncedReplayId: replayId
  });

  if (tabId && (!replayState?.ok || replayState.turn !== targetTurn)) {
    seekReplayTabToTurn(tabId, targetTurn);
  }
}

function navigateToDecisionIndex(nextIndex) {
  if (!state.review) {
    return;
  }
  const bounded = Math.max(0, Math.min(nextIndex, state.review.decisions.length - 1));
  if (bounded === state.currentIndex) {
    return;
  }

  updateAndRender({ currentIndex: bounded });

  if (state.syncedTabId && state.syncedReplayId === state.review.replayId) {
    const decision = state.review.decisions[bounded];
    if (decision) {
      seekReplayTabToTurn(state.syncedTabId, decision.turn);
    }
  }
}

elements.replayUrlInput.addEventListener("input", () => {
  if (state.urlError || state.requestMessage) {
    updateAndRender({
      urlError: "",
      requestMessage: ""
    });
  }
});

elements.playerSelect.addEventListener("change", () => {
  if (state.review?.source !== "replay" || !state.review.rawLogLines) {
    return;
  }
  const player = elements.playerSelect.value;
  if (!validatePlayer(player)) {
    return;
  }
  const currentTurn = state.review.decisions[state.currentIndex]?.turn ?? 1;
  const updatedReview = buildReplayReview({
    replayId: state.review.replayId,
    log: state.review.rawLogLines,
    player,
    players: state.review.players,
    format: state.review.format
  });
  updateAndRender({
    review: updatedReview,
    currentIndex: findIndexForTurn(updatedReview.decisions, currentTurn)
  });
});

elements.loadFocusedBtn.addEventListener("click", async () => {
  if (state.isLoading) {
    return;
  }

  const focused = (await getFocusedReplayTab()) ?? state.focusedReplay;
  if (!focused) {
    updateAndRender({ focusedReplay: null });
    return;
  }

  elements.replayUrlInput.value = focused.normalizedUrl;

  const player = elements.playerSelect.value;
  if (!validatePlayer(player)) {
    updateAndRender({
      urlError: "",
      requestMessage: "Select Player 1 or Player 2.",
      requestMessageType: "error"
    });
    return;
  }

  updateAndRender({
    isLoading: true,
    urlError: "",
    requestMessage: "",
    requestMessageType: "info"
  });

  try {
    let tabId = focused.tabId;
    if (!focused.isDirectReplayPage) {
      const opened = await ensureReplayTabOpen(focused.normalizedUrl, focused.replayId);
      tabId = opened?.tabId ?? tabId;
    }

    if (focused.isLocalExample) {
      await loadLocalExampleIntoPanel({
        tabId,
        replayId: focused.replayId,
        source: "replay"
      });
      return;
    }

    await loadReplayIntoPanel({
      tabId,
      replayId: focused.replayId,
      player
    });
  } catch (error) {
    updateAndRender({
      isLoading: false,
      requestMessage: error instanceof Error ? error.message : "Could not load focused replay.",
      requestMessageType: "error"
    });
  }
});

elements.reviewForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (state.isLoading) {
    return;
  }

  const urlCheck = validateReplayUrl(elements.replayUrlInput.value);
  if (!urlCheck.valid) {
    updateAndRender({
      urlError: urlCheck.error,
      requestMessage: ""
    });
    elements.replayUrlInput.focus();
    return;
  }

  const player = elements.playerSelect.value;
  if (!validatePlayer(player)) {
    updateAndRender({
      urlError: "",
      requestMessage: "Select Player 1 or Player 2.",
      requestMessageType: "error"
    });
    return;
  }

  updateAndRender({
    isLoading: true,
    urlError: "",
    requestMessage: "",
    requestMessageType: "info"
  });

  try {
    const opened = await ensureReplayTabOpen(urlCheck.normalizedUrl, urlCheck.replayId);
    const tabId = opened?.tabId ?? null;

    if (urlCheck.isLocalExample) {
      await loadLocalExampleIntoPanel({
        tabId,
        replayId: urlCheck.replayId,
        source: "replay"
      });
      return;
    }

    if (API_CONFIG.endpoint) {
      const liveReview = await fetchLiveReview({
        replayUrl: urlCheck.normalizedUrl,
        replayId: urlCheck.replayId,
        player,
        teamSheet: state.teamSheet
      });
      const replayState = tabId ? await getReplayStateFromTab(tabId) : null;
      const initialTurn = replayState?.ok && replayState.turn > 0 ? replayState.turn : 1;
      const initialIndex = findIndexForTurn(liveReview.decisions, initialTurn);

      updateAndRender({
        review: liveReview,
        setupOpen: false,
        currentIndex: initialIndex,
        isLoading: false,
        urlError: "",
        requestMessage: "",
        requestMessageType: "info",
        syncedTabId: tabId,
        syncedReplayId: urlCheck.replayId
      });

      if (tabId && liveReview.decisions[initialIndex]) {
        seekReplayTabToTurn(tabId, liveReview.decisions[initialIndex].turn);
      }
      return;
    }

    await loadReplayIntoPanel({
      tabId,
      replayId: urlCheck.replayId,
      player
    });
  } catch (error) {
    updateAndRender({
      isLoading: false,
      requestMessage: error instanceof Error ? error.message : "Could not load replay.",
      requestMessageType: "error"
    });
  }
});

elements.teamSheetToggle.addEventListener("click", () => { // toggles optional team sheet textarea
  updateAndRender({ teamSheetOpen: !state.teamSheetOpen });
});

elements.teamSheetInput.addEventListener("input", () => { // tracks pasted team sheet edits
  const text = elements.teamSheetInput.value;
  const count = countTeamSheetPokemon(text);
  updateAndRender({
    teamSheet: text,
    teamSheetCount: count,
    teamSheetSource: text.trim() ? "manual" : ""
  });
});

elements.loadExampleTeamBtn.addEventListener("click", async () => { // pulls game1_p1_team.txt from symbolic/examples
  if (state.isLoading) {
    return;
  }

  try {
    const teamText = await loadExampleTeamSheet();
    elements.teamSheetInput.value = teamText;
    updateAndRender({
      teamSheet: teamText,
      teamSheetCount: countTeamSheetPokemon(teamText),
      teamSheetSource: "example",
      teamSheetOpen: true,
      requestMessage: "",
      requestMessageType: "info"
    });
  } catch (error) {
    updateAndRender({
      requestMessage: error instanceof Error ? error.message : "Could not load example team sheet.",
      requestMessageType: "error"
    });
  }
});

elements.clearTeamBtn.addEventListener("click", () => { // clears pasted or loaded team sheet
  elements.teamSheetInput.value = "";
  updateAndRender({
    teamSheet: "",
    teamSheetCount: 0,
    teamSheetSource: ""
  });
});

elements.sampleBtn.addEventListener("click", async () => {
  if (state.isLoading) {
    return;
  }

  updateAndRender({
    isLoading: true,
    urlError: "",
    requestMessage: "",
    requestMessageType: "info"
  });

  try {
    const sampleReview = await loadSampleReview({ source: "sample" });
    elements.playerSelect.value = sampleReview.player || "p1";

    let teamPatch = {};
    try { // auto-pull example team sheet alongside sample review
      const teamText = await loadExampleTeamSheet();
      elements.teamSheetInput.value = teamText;
      teamPatch = {
        teamSheet: teamText,
        teamSheetCount: countTeamSheetPokemon(teamText),
        teamSheetSource: "example"
      };
    } catch {
      teamPatch = {};
    }

    let tabId = null;
    try { // open bundled game1 viewer tab beside the sidepanel
      const opened = await ensureSampleReplayTabOpen();
      tabId = opened?.tabId ?? null;
    } catch {
      tabId = null;
    }

    const replayState = tabId ? await getReplayStateFromTab(tabId) : null;
    const initialTurn = replayState?.ok && replayState.turn > 0 ? replayState.turn : 1;
    const initialIndex = findIndexForTurn(sampleReview.decisions, initialTurn);
    const targetTurn = sampleReview.decisions[initialIndex]?.turn ?? 1;

    updateAndRender({
      review: sampleReview,
      setupOpen: false,
      currentIndex: initialIndex,
      isLoading: false,
      urlError: "",
      requestMessage: "",
      requestMessageType: "info",
      syncedTabId: tabId,
      syncedReplayId: tabId ? sampleReview.replayId : null,
      ...teamPatch
    });
    void loadExampleFeedback(sampleReview);

    if (tabId && replayState?.ok && replayState.turn !== targetTurn) { // align replay tab to starting decision
      seekReplayTabToTurn(tabId, targetTurn);
    }
  } catch (error) {
    updateAndRender({
      isLoading: false,
      requestMessage:
        error instanceof Error ? error.message : "Could not load sample review.",
      requestMessageType: "error"
    });
  }
});

elements.prevBtn.addEventListener("click", () => {
  navigateToDecisionIndex(state.currentIndex - 1);
});

elements.nextBtn.addEventListener("click", () => {
  navigateToDecisionIndex(state.currentIndex + 1);
});

elements.decisionSelect.addEventListener("change", (event) => {
  if (!state.review) {
    return;
  }
  const index = Number(event.target.value);
  if (Number.isInteger(index) && index >= 0 && index < state.review.decisions.length) {
    navigateToDecisionIndex(index);
  }
});

subscribeToTabAndReplayEvents({
  onFocusedTabChanged: () => {
    refreshFocusedReplay();
  },
  onReplayTurnChanged: (msg) => {
    if (!state.review || msg.replayId !== state.review.replayId) {
      return;
    }

    const patch = {};
    if (msg.tabId && msg.tabId !== state.syncedTabId) {
      patch.syncedTabId = msg.tabId;
      patch.syncedReplayId = msg.replayId;
    }

    const currentDecision = state.review.decisions[state.currentIndex];
    if (currentDecision && currentDecision.turn === msg.turn) {
      if (Object.keys(patch).length > 0) {
        updateAndRender(patch);
      }
      return;
    }

    patch.currentIndex = findIndexForTurn(state.review.decisions, msg.turn);
    updateAndRender(patch);
  }
});

renderer.render(state);
refreshFocusedReplay();
