// dom renderer

function renderProbability(element, probability) {
  element.hidden = probability == null;
  element.textContent = element.hidden ? "" : `${Math.round(probability * 100)}% win chance`;
}

export function createRenderer(elements) {
  let lastRenderedReview = null;

  function syncDecisionOptions(decisions) { // syncs options in drop down menu
    const { decisionSelect } = elements;
    decisionSelect.innerHTML = "";

    if (!decisions || decisions.length === 0) { // case when no decisions are present
      const emptyOption = document.createElement("option");
      emptyOption.value = "";
      emptyOption.textContent = "No decisions";
      decisionSelect.appendChild(emptyOption);
      decisionSelect.disabled = true;
      return;
    }

    decisions.forEach((decision, index) => { // iterating through decisions and creating options
      const option = document.createElement("option");
      option.value = String(index);
      option.textContent = `Turn ${decision.turn} · Dec ${decision.decisionNumber}`;
      decisionSelect.appendChild(option);
    });

    decisionSelect.disabled = false;
  }

  function syncPlayerOptions(review) {
    const p1Option = elements.playerSelect.querySelector('option[value="p1"]');
    const p2Option = elements.playerSelect.querySelector('option[value="p2"]');
    const players = review?.players ?? null;

    if (p1Option) {
      p1Option.textContent = players?.p1 ? `Player 1 (${players.p1})` : "Player 1";
    }
    if (p2Option) {
      p2Option.textContent = players?.p2 ? `Player 2 (${players.p2})` : "Player 2";
    }
  }

  function syncTeamSheetUi(state) { // updates collapsible team sheet toggle, body, and status line
    const count = state.teamSheetCount ?? 0;
    const isOpen = Boolean(state.teamSheetOpen);
    const arrow = isOpen ? "▾" : "▸";

    if (elements.teamSheetToggle) {
      elements.teamSheetToggle.textContent =
        count > 0 ? `${arrow} Team sheet (${count})` : `${arrow} Team sheet (optional)`;
      elements.teamSheetToggle.setAttribute("aria-expanded", String(isOpen));
    }

    if (elements.teamSheetBody) {
      elements.teamSheetBody.hidden = !isOpen;
    }

    if (elements.loadExampleTeamBtn) {
      elements.loadExampleTeamBtn.disabled = state.isLoading;
    }

    if (elements.teamSheetInput) {
      elements.teamSheetInput.disabled = state.isLoading;
    }

    if (elements.clearTeamBtn) {
      elements.clearTeamBtn.hidden = count === 0;
      elements.clearTeamBtn.disabled = state.isLoading;
    }

    if (elements.teamSheetMeta) {
      if (state.teamSheetSource === "example") {
        elements.teamSheetMeta.textContent = `Loaded game1_p1_team.txt (${count} Pokemon)`;
      } else if (count > 0) {
        elements.teamSheetMeta.textContent = `${count} Pokemon pasted`;
      } else {
        elements.teamSheetMeta.textContent = "Optional Showdown team export";
      }
    }
  }

  function render(state) {
    const {
      review,
      currentIndex,
      isLoading,
      urlError,
      requestMessage,
      requestMessageType,
      focusedReplay
    } = state;

    const isSample = review?.source === "sample";
    elements.sampleIndicator.hidden = !isSample;

    if (elements.loadFocusedBtn) {
      elements.loadFocusedBtn.hidden = !focusedReplay;
      elements.loadFocusedBtn.disabled = isLoading;
    }

    syncPlayerOptions(review);
    syncTeamSheetUi(state);

    //url validating
    if (urlError) {
      elements.urlError.textContent = urlError;
      elements.urlError.hidden = false;
      elements.replayUrlInput.setAttribute("aria-invalid", "true");
    } else {
      elements.urlError.textContent = "";
      elements.urlError.hidden = true;
      elements.replayUrlInput.removeAttribute("aria-invalid");
    }

    // loading and inline request status
    elements.reviewBtn.disabled = isLoading;
    elements.reviewBtn.textContent = isLoading ? "Reviewing..." : "Review battle";
    elements.sampleBtn.disabled = isLoading;
    elements.playerSelect.disabled = isLoading;

    if (isLoading) {
      elements.requestStatus.textContent = "Loading review...";
      elements.requestStatus.dataset.tone = "info";
      elements.requestStatus.hidden = false;
    } else if (requestMessage) {
      elements.requestStatus.textContent = requestMessage;
      elements.requestStatus.dataset.tone = requestMessageType === "error" ? "error" : "info";
      elements.requestStatus.hidden = false;
    } else {
      elements.requestStatus.textContent = "";
      elements.requestStatus.hidden = true;
    }

    // empty state vs loaded decision state
    const decisions = review?.decisions ?? [];
    if (decisions.length === 0) {
      if (lastRenderedReview !== null) {
        syncDecisionOptions([]);
        lastRenderedReview = null;
      }
      elements.emptyState.hidden = false;
      elements.decisionView.hidden = true;
      elements.sampleNote.hidden = true;
      elements.prevBtn.disabled = true;
      elements.nextBtn.disabled = true;
      elements.decisionSelect.disabled = true;
      return;
    }

    const safeIndex = Math.max(0, Math.min(currentIndex, decisions.length - 1)); // makes sure current index stays in bounds
    const decision = decisions[safeIndex];

    if (review !== lastRenderedReview) { // syncs decisions and updates last rendered review
      syncDecisionOptions(decisions);
      lastRenderedReview = review;
    }

    elements.emptyState.hidden = true;
    elements.decisionView.hidden = false;

    if (isSample) { // case when review is sample or not
      elements.sampleNote.textContent =
        review.warnings[0] ??
        "Offline example (Player 1), separate from above replay URL";
      elements.sampleNote.hidden = false;
    } else {
      elements.sampleNote.textContent = "";
      elements.sampleNote.hidden = true;
    }

    elements.decisionHeading.textContent = `Turn ${decision.turn} · Decision ${decision.decisionNumber}`; // shows turn and decision number
    elements.decisionLabel.textContent = decision.label; // shows the label (player 1 vs player 2)
    elements.playedAction.textContent = decision.playedAction; // shows the action that was played
    elements.suggestedAction.textContent = decision.suggestedAction; // shows the action that was suggested
    renderProbability(elements.playedProbability, decision.playedWinProbability);
    renderProbability(elements.suggestedProbability, decision.suggestedWinProbability);
    elements.feedbackHeading.textContent = decision.explanation && (review.generatedFeedback || review.source === "live")
      ? "AI feedback (unverified)" : "Feedback";
    elements.decisionExplanation.textContent = decision.explanation || review.feedbackError ||
      (review.feedbackPending ? "Generating feedback…" : "No explanation available for this decision.");

    elements.decisionSelect.value = String(safeIndex);
    elements.decisionSelect.disabled = isLoading;
    elements.prevBtn.disabled = isLoading || safeIndex <= 0;
    elements.nextBtn.disabled = isLoading || safeIndex >= decisions.length - 1;
  }

  return { render };
}
