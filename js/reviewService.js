import { parseReplayLog } from "./replayParser.js";

/**
  placeholder for backend API config
  set endpoint to deployed POST review URL (e.g. "http://localhost:8000/api/review")
  this is temp until backend is set up
 */
export const API_CONFIG = {
  endpoint: "http://127.0.0.1:8765/api/review",
  localBridgeUrl: "http://127.0.0.1:8765",
  timeoutMs: 360000
};

const KNOWN_MOVE_NAMES = {
  bodypress: "Body Press",
  bodyslam: "Body Slam",
  calmmind: "Calm Mind",
  closecombat: "Close Combat",
  dragonpulse: "Dragon Pulse",
  dynamaxcannon: "Dynamax Cannon",
  earthquake: "Earthquake",
  flamethrower: "Flamethrower",
  flashcannon: "Flash Cannon",
  gigadrain: "Giga Drain",
  hypervoice: "Hyper Voice",
  irondefense: "Iron Defense",
  nastyplot: "Nasty Plot",
  playrough: "Play Rough",
  poltergeist: "Poltergeist",
  psychicnoise: "Psychic Noise",
  psyshock: "Psyshock",
  recover: "Recover",
  shadowball: "Shadow Ball",
  shadowsneak: "Shadow Sneak",
  tailslap: "Tail Slap",
  thunderbolt: "Thunderbolt",
  thunderwave: "Thunder Wave",
  toxic: "Toxic",
  uturn: "U-turn"
};

const KNOWN_SPECIES_NAMES = {
  arceusbug: "Arceus-Bug",
  cinccino: "Cinccino",
  eternatus: "Eternatus",
  exeggutoralola: "Exeggutor-Alola",
  girafarig: "Girafarig",
  houndstone: "Houndstone",
  magnezone: "Magnezone",
  overqwil: "Overqwil",
  wyrdeer: "Wyrdeer"
};

function capitalizeId(rawId) {
  if (!rawId) {
    return "";
  }
  return rawId.charAt(0).toUpperCase() + rawId.slice(1);
}

/**
 * Format poke-engine lowercase action identifiers (e.g. "dragonpulse", "switch exeggutoralola")
 * into readable labels while leaving already formatted strings untouched.
 * @param {string} rawAction
 * @returns {string}
 */
export function formatEngineAction(rawAction) {
  const text = String(rawAction ?? "").trim();
  if (!text) {
    return "Unavailable";
  }

  if (/^switch\s+/i.test(text)) {
    const target = text.replace(/^switch\s+/i, "").trim();
    const id = target.toLowerCase().replace(/[^a-z0-9]/g, "");
    const species = KNOWN_SPECIES_NAMES[id] ?? (/[A-Z\s-]/.test(target) ? target : capitalizeId(id));
    return `Switch to ${species}`;
  }

  // Preserve strings that are already human-formatted (spaces, uppercase, hyphens)
  if (/[A-Z\s—-]/.test(text)) {
    return text;
  }

  const moveId = text.toLowerCase().replace(/[^a-z0-9]/g, "");
  return KNOWN_MOVE_NAMES[moveId] ?? capitalizeId(moveId);
}

function actionProbability(scores, action) {
  if (typeof action !== "string" || !action) return null;
  const score = scores?.[action];
  return Number.isFinite(score) && score >= 0 && score <= 1 ? score : null;
}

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
 * @param {"sample" | "live" | "replay"} [source="live"]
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

    const rawPlayed =
      item.playedAction ??
      item.played_action ??
      item.engine_action ??
      (item.played !== undefined ? formatEngineAction(item.played) : undefined);
    const playedAction = String(rawPlayed ?? "Unavailable").trim(); // gets the played action from backend

    const rawSuggested =
      item.suggestedAction ??
      item.suggested_action ??
      (item.engine?.pick !== undefined ? formatEngineAction(item.engine.pick) : undefined) ??
      (item.preferred !== undefined ? formatEngineAction(item.preferred) : undefined);
    const suggestedAction = String(rawSuggested ?? "Pending evaluator").trim(); // gets the suggested action from backend

    const hasSymbolicCompare = item.played !== undefined && item.preferred !== undefined;
    const compareMatch =
      hasSymbolicCompare &&
      String(item.played).trim().toLowerCase() === String(item.preferred).trim().toLowerCase();
    const defaultLabel = hasSymbolicCompare
      ? compareMatch
        ? "Engine pick"
        : "Alternative"
      : "Unreviewed";

    const label = String(item.label ?? item.classification ?? defaultLabel).trim();
    const explanation = String(item.explanation ?? "").trim();
    const evidence = Array.isArray(item.evidence)
      ? item.evidence.map((entry) => String(entry))
      : [];

    return {
      id: String(item.id ?? `t${turnValue}-d${decisionNumber}`),
      turn: turnValue,
      decisionNumber,
      kind: String(item.kind ?? "turn"),
      playedAction,
      suggestedAction,
      playedWinProbability: actionProbability(item.action_scores, item.played ?? playedAction),
      suggestedWinProbability: actionProbability(item.action_scores, item.engine?.pick ?? item.preferred ?? suggestedAction),
      label,
      evidence,
      explanation
    };
  });

  const warnings = Array.isArray(raw.warnings)
    ? raw.warnings.map((warning) => String(warning))
    : [];

  let players = null;
  if (Array.isArray(raw.players)) {
    players = { p1: raw.players[0] ?? null, p2: raw.players[1] ?? null };
  } else if (raw.players && typeof raw.players === "object") {
    players = { p1: raw.players.p1 ?? null, p2: raw.players.p2 ?? null };
  }

  return {
    source,
    replayId: String(raw.replayId ?? raw.replay_id ?? ""),
    player: String(raw.player ?? "p1"),
    players,
    status: String(raw.status ?? source),
    warnings,
    decisions
  };
}

/**
 * Parse newline-delimited JSON produced by symbolic/src/turns.py or evaluate.py --dump.
 * @param {string} jsonlText
 * @param {{ replayId?: string, player?: string, players?: { p1?: string | null, p2?: string | null } | string[] | null, status?: string, warnings?: string[], source?: "sample" | "live" | "replay" }} [meta]
 */
export function parseTurnsJsonl(jsonlText, meta = {}) {
  const lines = String(jsonlText ?? "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);

  if (lines.length === 0) {
    throw new ReviewServiceError("INVALID_RESPONSE", "turns.jsonl contains no decision records.");
  }

  let decisions;
  try {
    decisions = lines.map((line) => JSON.parse(line));
  } catch {
    throw new ReviewServiceError("INVALID_RESPONSE", "turns.jsonl contains invalid JSON.");
  }

  return normalizeReviewPayload(
    {
      replayId: meta.replayId ?? "",
      player: meta.player ?? "p1",
      players: meta.players ?? null,
      status: meta.status ?? "sample",
      warnings: meta.warnings ?? [],
      decisions
    },
    meta.source ?? "sample"
  );
}

function getExtensionUrl(relativePath) {
  if (typeof chrome !== "undefined" && chrome.runtime?.getURL) {
    return chrome.runtime.getURL(relativePath);
  }
  return `./${relativePath}`;
}

export async function tryLocalExampleApi(fetchImpl = globalThis.fetch) {
  if (!API_CONFIG.localBridgeUrl) {
    return null;
  }
  const controller = new AbortController();
  // The server generates feedback for every decision before responding.
  const timer = setTimeout(() => controller.abort(), API_CONFIG.timeoutMs);
  try {
    const response = await fetchImpl(`${API_CONFIG.localBridgeUrl}/api/example`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
      signal: controller.signal
    });
    if (!response.ok) {
      return null;
    }
    const data = await response.json();
    return normalizeReviewPayload(data, "sample");
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * load the bundled example review (preferring local symbolic/server.py if running,
 * otherwise symbolic/examples/turns.jsonl, falling back to data/sample-review.json).
 * @param {{ fetchImpl?: typeof fetch, sampleUrl?: string, preferLocalServer?: boolean, source?: "sample" | "replay" }} [options]
 */
export async function loadSampleReview(options = {}) { // sample review for demo or if no live review available
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const targetSource = options.source ?? "sample";

  // Explicit sampleUrl (used by unit tests or direct overrides)
  if (options.sampleUrl) {
    let response;
    try {
      response = await fetchImpl(options.sampleUrl);
    } catch {
      throw new ReviewServiceError("NETWORK_ERROR", "Could not load the bundled sample review.");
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
      throw new ReviewServiceError("INVALID_RESPONSE", "Bundled sample review JSON is invalid.");
    }
    return normalizeReviewPayload(data, targetSource);
  }

  if (options.preferLocalServer === true && typeof chrome !== "undefined" && chrome.runtime?.getURL) {
    const liveLocal = await tryLocalExampleApi(fetchImpl);
    if (liveLocal) {
      return { ...liveLocal, source: targetSource };
    }
  }

  // Primary repo sample: Michael's symbolic/examples/turns.jsonl
  try {
    const turnsResponse = await fetchImpl(getExtensionUrl("symbolic/examples/turns.jsonl"));
    if (turnsResponse.ok) {
      const jsonlText = await turnsResponse.text();
      return parseTurnsJsonl(jsonlText, {
        replayId: "gen9randombattle-0000000000",
        player: "p1",
        players: { p1: "Alice", p2: "Bob" },
        status: targetSource,
        source: targetSource,
        warnings: ["Loaded from symbolic/examples/turns.jsonl (Alice — Game 1)."]
      });
    }
  } catch {
    // Fall back to data/sample-review.json below
  }

  let response;
  try {
    response = await fetchImpl(getExtensionUrl("data/sample-review.json"));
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

  return normalizeReviewPayload(data, targetSource);
}

// counts pokemon blocks in a showdown export team sheet
export function countTeamSheetPokemon(teamSheetText) {
  const trimmed = typeof teamSheetText === "string" ? teamSheetText.trim() : "";
  if (!trimmed) {
    return 0;
  }
  return trimmed
    .split(/\r?\n\s*\r?\n/)
    .map((block) => block.trim())
    .filter(Boolean).length;
}

// loads the bundled example team sheet from symbolic/examples/game1_p1_team.txt
export async function loadExampleTeamSheet(options = {}) {
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const teamUrl = options.teamUrl ?? getExtensionUrl("symbolic/examples/game1_p1_team.txt");

  let response;
  try {
    response = await fetchImpl(teamUrl);
  } catch {
    throw new ReviewServiceError("NETWORK_ERROR", "Could not load the example team sheet.");
  }

  if (!response.ok) {
    throw new ReviewServiceError(
      "HTTP_ERROR",
      `Example team sheet failed to load (HTTP ${response.status}).`
    );
  }

  const text = (await response.text()).trim();
  if (!text) {
    throw new ReviewServiceError("INVALID_RESPONSE", "Example team sheet is empty.");
  }

  return text;
}

/**
 * request a live battle review from the backend endpoint when configured.
 * @param {{ replayUrl: string, replayId: string, player: string, teamSheet?: string }} params
 * @param {{ endpoint?: string | null, timeoutMs?: number, fetchImpl?: typeof fetch }} [options]
 */
export async function fetchLiveReview({ replayUrl, replayId, player, teamSheet }, options = {}) {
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

  // include optional team_sheet when provided so symbolic/server.py can run turns.py
  const requestBody = {
    replay_url: replayUrl,
    replay_id: replayId,
    player
  };
  const trimmedTeam = typeof teamSheet === "string" ? teamSheet.trim() : "";
  if (trimmedTeam) {
    requestBody.team_sheet = trimmedTeam;
  }

  let response;
  try {
    response = await fetchImpl(endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify(requestBody),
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

/**
 * Fetch the official JSON log for a Pokémon Showdown replay.
 * @param {string} replayId
 * @param {{ timeoutMs?: number, fetchImpl?: typeof fetch }} [options]
 */
export async function fetchShowdownReplayJson(replayId, options = {}) {
  const fetchImpl = options.fetchImpl ?? globalThis.fetch;
  const timeoutMs = options.timeoutMs ?? API_CONFIG.timeoutMs;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  const url = `https://replay.pokemonshowdown.com/${encodeURIComponent(replayId)}.json`;

  let response;
  try {
    response = await fetchImpl(url, { signal: controller.signal });
  } catch (error) {
    if (error && error.name === "AbortError") {
      throw new ReviewServiceError("TIMEOUT", "Timed out fetching the Showdown replay.");
    }
    throw new ReviewServiceError("NETWORK_ERROR", "Could not fetch the Showdown replay log.");
  } finally {
    clearTimeout(timeoutId);
  }

  if (!response.ok) {
    throw new ReviewServiceError(
      "HTTP_ERROR",
      `Could not load Showdown replay (HTTP ${response.status}).`
    );
  }

  let data;
  try {
    data = await response.json();
  } catch {
    throw new ReviewServiceError("INVALID_RESPONSE", "Showdown replay JSON was invalid.");
  }

  if (!data || typeof data !== "object" || typeof data.log !== "string") {
    throw new ReviewServiceError("INVALID_RESPONSE", "Showdown replay log is missing.");
  }

  return data;
}

/**
 * Build a decision-by-decision review model from a Showdown replay log.
 * @param {{ replayId: string, log: string | string[], player?: string, players?: { p1?: string | null, p2?: string | null } | string[] | null, format?: string }} params
 */
export function buildReplayReview(params) {
  return parseReplayLog(params);
}
