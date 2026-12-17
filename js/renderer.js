// dom renderer

// Only use the supplied grade. An alternative has no implied severity.
const gradeTones = new Map([
  ["engine pick", "engine"], ["best", "positive"], ["good", "positive"],
  ["inaccuracy", "caution"], ["mistake", "negative"], ["blunder", "negative"],
  ["alternative", "alternative"]
]);

function renderProbability(element, meter, probability) {
  element.hidden = probability == null;
  meter.hidden = element.hidden;
  meter.value = probability ?? 0;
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

    if (elements.teamSheetToggle) {
      elements.teamSheetToggle.textContent =
        count > 0 ? `Team sheet (${count})` : "Team sheet";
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
        elements.teamSheetMeta.textContent = `Example team · ${count} Pokémon`;
      } else if (count > 0) {
        elements.teamSheetMeta.textContent = `${count} Pokémon pasted`;
      } else {
        elements.teamSheetMeta.textContent = "Required for live reviews";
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
    const setupOpen = !review || state.setupOpen;
    elements.setupToggle.hidden = !review;
    elements.setupToggle.disabled = isLoading;
    elements.setupToggle.setAttribute("aria-expanded", String(setupOpen));
    elements.reviewForm.hidden = !setupOpen;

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
    elements.reviewBtn.textContent = isLoading ? "Reviewing…" : "Review";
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

    elements.decisionView.hidden = false;

    if (isSample) { // case when review is sample or not
      const { p1, p2 } = review.players ?? {};
      elements.sampleNote.textContent = p1 && p2
        ? `${p1} vs. ${p2} · ${safeIndex + 1}/${decisions.length}`
        : review.warnings[0] ?? "Sample review";
      elements.sampleNote.hidden = false;
    } else {
      elements.sampleNote.textContent = "";
      elements.sampleNote.hidden = true;
    }

    elements.decisionHeading.textContent = `Turn ${decision.turn} · Decision ${decision.decisionNumber}`; // shows turn and decision number
    elements.decisionLabel.textContent = decision.label;
    elements.decisionView.dataset.tone = gradeTones.get(decision.label.trim().toLowerCase()) ?? "neutral";
    elements.playedAction.textContent = decision.playedAction; // shows the action that was played
    elements.suggestedAction.textContent = decision.suggestedAction; // shows the action that was suggested
    renderProbability(elements.playedProbability, elements.playedMeter, decision.playedWinProbability);
    renderProbability(elements.suggestedProbability, elements.suggestedMeter, decision.suggestedWinProbability);
    elements.decisionExplanation.setAttribute("aria-busy", String(Boolean(review.feedbackPending && !decision.explanation)));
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
