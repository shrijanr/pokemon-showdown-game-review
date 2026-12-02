const REPLAY_HOST = "replay.pokemonshowdown.com";
const SHORT_REPLAY_HOSTS = new Set(["psim.us", "www.psim.us"]);
const REPLAY_ID_PATTERN = /^[a-z0-9-]+-\d+(?:-[a-z0-9]+)?$/i;

/**
 * validate and normalize a Pokémon Showdown replay URL.
 * supports full replay.pokemonshowdown.com links and psim.us/r/ short links.
 * @param {string} rawInput
 * @returns {{ valid: boolean, normalizedUrl: string | null, replayId: string | null, error: string | null }}
 */
export function validateReplayUrl(rawInput) {
  const trimmed = typeof rawInput === "string" ? rawInput.trim() : "";

  if (!trimmed) {
    return {
      valid: false,
      normalizedUrl: null,
      replayId: null,
      error: "Enter a Pokémon Showdown replay URL."
    };
  }

  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return {
      valid: false,
      normalizedUrl: null,
      replayId: null,
      error: "Enter a valid Showdown replay URL (https://replay.pokemonshowdown.com/... or https://psim.us/r/...)."
    };
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return {
      valid: false,
      normalizedUrl: null,
      replayId: null,
      error: "Enter a valid Showdown replay URL (https://replay.pokemonshowdown.com/... or https://psim.us/r/...)."
    };
  }

  const hostname = parsed.hostname.toLowerCase();
  const rawPath = parsed.pathname.replace(/^\/+|\/+$/g, "");
  let cleanedPath;

  if (hostname === REPLAY_HOST) {
    cleanedPath = rawPath.replace(/\.(?:json|log)$/i, "");
    if (!cleanedPath || cleanedPath.includes("/") || !REPLAY_ID_PATTERN.test(cleanedPath)) {
      return {
        valid: false,
        normalizedUrl: null,
        replayId: null,
        error: "URL must link to a specific replay (e.g., .../gen9randombattle-123456)."
      };
    }
  } else if (SHORT_REPLAY_HOSTS.has(hostname)) {
    if (!/^r\//i.test(rawPath)) {
      return {
        valid: false,
        normalizedUrl: null,
        replayId: null,
        error: "Short psim.us links must use /r/<replay-id> (e.g., https://psim.us/r/oumonotype-82345404)."
      };
    }
    cleanedPath = rawPath.slice(2).replace(/\.(?:json|log)$/i, "");
    if (!cleanedPath || cleanedPath.includes("/") || !REPLAY_ID_PATTERN.test(cleanedPath)) {
      return {
        valid: false,
        normalizedUrl: null,
        replayId: null,
        error: "Short psim.us links must use /r/<replay-id> (e.g., https://psim.us/r/oumonotype-82345404)."
      };
    }
  } else {
    return {
      valid: false,
      normalizedUrl: null,
      replayId: null,
      error: "URL must be from replay.pokemonshowdown.com or psim.us/r/."
    };
  }

  return {
    valid: true,
    normalizedUrl: `https://${REPLAY_HOST}/${cleanedPath}`,
    replayId: cleanedPath,
    error: null
  };
}

/**
 * validate the selected player identifier.
 * @param {string} player
 * @returns {boolean}
 */
export function validatePlayer(player) {
  return player === "p1" || player === "p2";
}
