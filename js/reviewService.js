/**
  placeholder for backend API config
  set endpoint to deployed POST review URL (e.g. "http://localhost:8000/api/review")
  this is temp until backend is set up
 */
export const API_CONFIG = {
  endpoint: null,
  timeoutMs: 10000
};

export class ReviewServiceError extends Error {
  /**
   * @param {"LIVE_UNAVAILABLE" | "NETWORK_ERROR" | "HTTP_ERROR" | "TIMEOUT" | "INVALID_RESPONSE"} code
   * @param {string} message
   */
  constructor(code, message) {
    super(message);
    this.name = "ReviewServiceError";
    this.code = code;
  }
}

/**
 * @param {unknown} raw
 * @param {"sample" | "live"} [source="live"]
 */
export function normalizeReviewPayload(raw, source = "live") {
  if (!raw || typeof raw !== "object" || !Array.isArray(raw.decisions) || raw.decisions.length === 0) { // validates that decisions is a non-empty array
    throw new ReviewServiceError(
      "INVALID_RESPONSE",
      "Review data is missing decision records."
    );
  }

  const turnCounts = new Map();
  const decisions = raw.decisions.map((item, index) => {
    if (!item || typeof item !== "object") { // iterating decisions
      throw new ReviewServiceError(
        "INVALID_RESPONSE",
        `Decision record at index ${index} is invalid.`
      );
    }

    const turnValue = Number(item.turn); // gets turn value from backend
    if (!Number.isFinite(turnValue) || turnValue < 0) { // throw error if turn value is not a finite number or less than 0
      throw new ReviewServiceError(
        "INVALID_RESPONSE",
        `Decision record at index ${index} is missing a valid turn number.`
      );
    }

    const nextCountForTurn = (turnCounts.get(turnValue) ?? 0) + 1; // gets the next count for the turn value
    turnCounts.set(turnValue, nextCountForTurn);

    const rawDecisionNumber = item.decisionNumber ?? item.decision_number;
    const parsedDecisionNumber = Number(rawDecisionNumber);
    const decisionNumber =
      Number.isFinite(parsedDecisionNumber) && parsedDecisionNumber > 0 // checks if the decision number is a finite number and greater than 0
        ? parsedDecisionNumber // if the decision number is valid, use it
        : nextCountForTurn; // otherwise, use the next count for the turn value

    const playedAction = String(
      item.playedAction ?? item.played_action ?? "Unavailable"
    ).trim(); // gets the played action from backend
    const suggestedAction = String(
      item.suggestedAction ?? item.suggested_action ?? "Unavailable"
    ).trim(); // gets the suggested action from backend
    const label = String(item.label ?? item.classification ?? "Unreviewed").trim();
    const explanation = String(item.explanation ?? "No explanation provided.").trim();
    const evidence = Array.isArray(item.evidence)
      ? item.evidence.map((entry) => String(entry))
      : [];

    return {
      id: String(item.id ?? `t${turnValue}-d${decisionNumber}`),
      turn: turnValue,
      decisionNumber,
      playedAction,
      suggestedAction,
      label,
      evidence,
      explanation
    };
  });

  const warnings = Array.isArray(raw.warnings)
    ? raw.warnings.map((warning) => String(warning))
    : [];

  return {
    source,
    replayId: String(raw.replayId ?? raw.replay_id ?? ""),
    player: String(raw.player ?? "p1"),
    status: String(raw.status ?? source),
    warnings,
    decisions
  };
}

/**
 * load the bundled offline sample review json fixture.
 * @param {{ fetchImpl?: typeof fetch, sampleUrl?: string }} [options]
 */
export async function loadSampleReview(options = {}) { // sample review for demo or if no live review available
  // TODO: rn its a hardcoded example, but we could make this pull a random replay link from a list of urls, or just have a default link placed in the field
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const sampleUrl =
    options.sampleUrl ??
    (typeof chrome !== "undefined" && chrome.runtime?.getURL
      ? chrome.runtime.getURL("data/sample-review.json")
      : "./data/sample-review.json");

  let response;
  try {
    response = await fetchImpl(sampleUrl);
  } catch {
    throw new ReviewServiceError(
      "NETWORK_ERROR",
      "Could not load the bundled sample review."
    );
  }

  if (!response.ok) {
    throw new ReviewServiceError(
      "HTTP_ERROR",
      `Sample review failed to load (HTTP ${response.status}).`
    );
  }

  let data;
  try {
    data = await response.json();
  } catch {
    throw new ReviewServiceError(
      "INVALID_RESPONSE",
      "Bundled sample review JSON is invalid."
    );
  }

  return normalizeReviewPayload(data, "sample");
}

/**
 * request a live battle review from the backend endpoint when configured.
 * @param {{ replayUrl: string, replayId: string, player: string }} params
 * @param {{ endpoint?: string | null, timeoutMs?: number, fetchImpl?: typeof fetch }} [options]
 */
export async function fetchLiveReview({ replayUrl, replayId, player }, options = {}) {
  const endpoint = options.endpoint !== undefined ? options.endpoint : API_CONFIG.endpoint;
  if (!endpoint) {
    throw new ReviewServiceError(
      "LIVE_UNAVAILABLE",
      "Live review is unavailable right now. Use Load sample review for the offline demo."
    );
  }

  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const timeoutMs = options.timeoutMs ?? API_CONFIG.timeoutMs;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);

  let response;
  try {
    response = await fetchImpl(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        replay_url: replayUrl,
        replay_id: replayId,
        player
      }),
      signal: controller.signal
    });
  } catch (error) {
    if (error && error.name === "AbortError") {
      throw new ReviewServiceError(
        "TIMEOUT",
        "Review request timed out. Try again or use Load sample review."
      );
    }
    throw new ReviewServiceError(
      "NETWORK_ERROR",
      "Could not reach the review server. Use Load sample review for the offline demo."
    );
  } finally {
    clearTimeout(timeoutId);
  }

  if (!response.ok) {
    throw new ReviewServiceError(
      "HTTP_ERROR",
      `Review request failed (HTTP ${response.status}).`
    );
  }

  let data;
  try {
    data = await response.json();
  } catch {
    throw new ReviewServiceError(
      "INVALID_RESPONSE",
      "The review server returned invalid JSON."
    );
  }

  return normalizeReviewPayload(data, "live");
}
