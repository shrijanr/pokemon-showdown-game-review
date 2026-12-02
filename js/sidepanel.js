import { validatePlayer, validateReplayUrl } from "./validation.js";
import { fetchLiveReview, loadSampleReview, ReviewServiceError } from "./reviewService.js";
import { createRenderer } from "./renderer.js";

const elements = {
  sampleIndicator: document.getElementById("sample-indicator"),
  reviewForm: document.getElementById("review-form"),
  replayUrlInput: document.getElementById("replay-url"),
  urlError: document.getElementById("url-error"),
  playerSelect: document.getElementById("player-select"),
  reviewBtn: document.getElementById("review-btn"),
  sampleBtn: document.getElementById("sample-btn"),
  requestStatus: document.getElementById("request-status"),
  emptyState: document.getElementById("empty-state"),
  decisionView: document.getElementById("decision-view"),
  sampleNote: document.getElementById("sample-note"),
  decisionHeading: document.getElementById("decision-heading"),
  decisionLabel: document.getElementById("decision-label"),
  playedAction: document.getElementById("played-action"),
  suggestedAction: document.getElementById("suggested-action"),
  decisionExplanation: document.getElementById("decision-explanation"),
  prevBtn: document.getElementById("prev-btn"),
  decisionSelect: document.getElementById("decision-select"),
  nextBtn: document.getElementById("next-btn")
};

const state = {
  review: null,
  currentIndex: 0,
  isLoading: false,
  urlError: "",
  requestMessage: "",
  requestMessageType: "info"
};

const renderer = createRenderer(elements);

function updateAndRender(patch) {
  Object.assign(state, patch);
  renderer.render(state);
}

elements.replayUrlInput.addEventListener("input", () => {
  if (state.urlError || state.requestMessage) {
    updateAndRender({
      urlError: "",
      requestMessage: ""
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
    const liveReview = await fetchLiveReview({
      replayUrl: urlCheck.normalizedUrl,
      replayId: urlCheck.replayId,
      player
    });

    updateAndRender({
      review: liveReview,
      currentIndex: 0,
      isLoading: false,
      urlError: "",
      requestMessage: "",
      requestMessageType: "info"
    });
  } catch (error) {
    const isLiveUnavailable =
      error instanceof ReviewServiceError && error.code === "LIVE_UNAVAILABLE";
    const showingSample = state.review?.source === "sample";

    const message =
      isLiveUnavailable && showingSample
        ? "Live review is unavailable right now. Showing offline sample data."
        : error instanceof Error
          ? error.message
          : "Live review is unavailable right now.";

    updateAndRender({
      isLoading: false,
      requestMessage: message,
      requestMessageType: "error"
    });
  }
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
    const sampleReview = await loadSampleReview();
    updateAndRender({
      review: sampleReview,
      currentIndex: 0,
      isLoading: false,
      urlError: "",
      requestMessage: "",
      requestMessageType: "info"
    });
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
  if (!state.review || state.currentIndex <= 0) {
    return;
  }
  updateAndRender({ currentIndex: state.currentIndex - 1 });
});

elements.nextBtn.addEventListener("click", () => {
  if (!state.review || state.currentIndex >= state.review.decisions.length - 1) {
    return;
  }
  updateAndRender({ currentIndex: state.currentIndex + 1 });
});

elements.decisionSelect.addEventListener("change", (event) => {
  if (!state.review) {
    return;
  }
  const index = Number(event.target.value);
  if (Number.isInteger(index) && index >= 0 && index < state.review.decisions.length) {
    updateAndRender({ currentIndex: index });
  }
});

renderer.render(state);
