const PIVOT_MOVES = new Set([
  "u-turn",
  "volt switch",
  "flip turn",
  "parting shot",
  "baton pass",
  "teleport",
  "chilly reception",
  "shed tail"
]);

/**
 * flatten raw Showdown log string or stepQueue array into individual protocol lines.
 * @param {string | string[]} log
 * @returns {string[]}
 */
function flattenLogLines(log) {
  if (Array.isArray(log)) {
    const lines = [];
    for (const entry of log) {
      if (typeof entry === "string") {
        for (const sub of entry.split(/\r?\n/)) {
          if (sub.trim()) {
            lines.push(sub);
          }
        }
      }
    }
    return lines;
  }
  if (typeof log === "string") {
    return log.split(/\r?\n/).filter((line) => line.trim());
  }
  return [];
}

function getSlotKey(slotField) {
  return String(slotField ?? "").split(":")[0].trim().toLowerCase();
}

function slotBelongsToPlayer(slotField, player) {
  const key = getSlotKey(slotField);
  return key.startsWith(player.toLowerCase());
}

function extractNickname(slotField) {
  const raw = String(slotField ?? "");
  const colonIdx = raw.indexOf(":");
  return (colonIdx >= 0 ? raw.slice(colonIdx + 1) : raw).trim();
}

function extractSpecies(detailsField) {
  return String(detailsField ?? "").split(",")[0].trim();
}

function makeDecisionRecord(turn, decisionNumber, playedAction, kind = "turn") {
  return {
    id: `t${turn}-d${decisionNumber}`,
    turn,
    decisionNumber,
    kind,
    playedAction,
    suggestedAction: "Pending evaluator",
    label: "Unreviewed",
    evidence: [],
    explanation: "<Evaluator feedback>"
  };
}

/**
 * parse a pokemon showdown replay log into turn-by-turn decision records.
 * @param {{ replayId: string, log: string | string[], player?: string, players?: { p1?: string | null, p2?: string | null } | string[] | null, format?: string }} params
 */
export function parseReplayLog({
  replayId = "",
  log,
  player = "p1",
  players = null,
  format = ""
}) {
  const targetPlayer = player === "p2" ? "p2" : "p1";
  const rawLogLines = flattenLogLines(log);

  const playerNames = {
    p1: Array.isArray(players) ? players[0] ?? null : players?.p1 ?? null,
    p2: Array.isArray(players) ? players[1] ?? null : players?.p2 ?? null
  };

  const activeSpecies = new Map();
  const decisions = [];
  let currentTurn = 0;
  let turnDecisions = [];
  let turnEndedPrematurely = false;

  function flushTurn() {
    if (currentTurn < 1) {
      turnDecisions = [];
      return;
    }
    if (turnDecisions.length === 0 && !turnEndedPrematurely) {
      turnDecisions.push(makeDecisionRecord(currentTurn, 1, "No action recorded"));
    }
    for (const item of turnDecisions) {
      decisions.push(item);
    }
    turnDecisions = [];
  }

  for (const line of rawLogLines) {
    if (!line.startsWith("|")) {
      continue;
    }
    const parts = line.split("|");
    const cmd = parts[1];

    if (cmd === "player") {
      const slot = parts[2];
      const name = parts[3]?.trim();
      if ((slot === "p1" || slot === "p2") && name) {
        playerNames[slot] = name;
      }
      continue;
    }

    if (cmd === "tier" && !format && parts[2]) {
      format = parts[2].trim();
      continue;
    }

    if (cmd === "turn") {
      flushTurn();
      const parsedTurn = Number(parts[2]);
      currentTurn = Number.isFinite(parsedTurn) ? parsedTurn : currentTurn + 1;
      turnEndedPrematurely = false;
      continue;
    }

    if (cmd === "switch" || cmd === "drag" || cmd === "replace") {
      const slotField = parts[2];
      const species = extractSpecies(parts[3]);
      if (slotField && species) {
        activeSpecies.set(getSlotKey(slotField), species);
      }

      if (cmd === "switch" && currentTurn >= 1 && slotBelongsToPlayer(slotField, targetPlayer)) {
        const decisionNumber = turnDecisions.length + 1;
        const kind = decisionNumber === 1 ? "turn" : "switch";
        turnDecisions.push(
          makeDecisionRecord(currentTurn, decisionNumber, `Switch to ${species}`, kind)
        );
      }
      continue;
    }

    if (cmd === "detailschange" || cmd === "formechange") {
      const slotField = parts[2];
      const species = extractSpecies(parts[3]);
      if (slotField && species) {
        activeSpecies.set(getSlotKey(slotField), species);
      }
      continue;
    }

    if (cmd === "move" && currentTurn >= 1) {
      if (line.includes("|[from]")) {
        continue;
      }
      const slotField = parts[2];
      if (!slotBelongsToPlayer(slotField, targetPlayer)) {
        continue;
      }
      const moveName = (parts[3] ?? "Move").trim();
      const slotKey = getSlotKey(slotField);
      const monName = activeSpecies.get(slotKey) || extractNickname(slotField) || "Pokémon";
      const decisionNumber = turnDecisions.length + 1;
      const kind = moveName.toLowerCase().replace(/[^a-z0-9]/g, "") === "revivalblessing" ? "revive" : "turn";
      turnDecisions.push(
        makeDecisionRecord(currentTurn, decisionNumber, `${moveName} (${monName})`, kind)
      );
      if (PIVOT_MOVES.has(moveName.toLowerCase())) {
        // Voluntary switch later this turn will be recorded as Decision 2 naturally
      }
      continue;
    }

    if (cmd === "cant" && currentTurn >= 1) {
      const slotField = parts[2];
      if (!slotBelongsToPlayer(slotField, targetPlayer)) {
        continue;
      }
      if (turnDecisions.length === 0) {
        const reason = (parts[3] ?? "immobilized").trim();
        turnDecisions.push(makeDecisionRecord(currentTurn, 1, `Unable to move (${reason})`));
      }
      continue;
    }

    if ((cmd === "win" || cmd === "tie") && currentTurn >= 1 && turnDecisions.length === 0) {
      // Battle ended before this turn produced actions; keep a single turn entry if needed
      turnDecisions.push(makeDecisionRecord(currentTurn, 1, "Battle ended"));
      turnEndedPrematurely = true;
    }
  }

  flushTurn();

  if (decisions.length === 0) {
    decisions.push(makeDecisionRecord(0, 1, "No turn decisions found"));
  }

  return {
    source: "replay",
    replayId: String(replayId),
    player: targetPlayer,
    players: playerNames,
    format,
    rawLogLines,
    status: "loaded",
    warnings: [],
    decisions
  };
}
