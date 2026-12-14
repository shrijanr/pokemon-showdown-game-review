#!/usr/bin/env python3
"""RL feature extraction and PPO action evaluator for Gen 9 Random Battles.

Provides:
  - RandbatsFeatureExtractor: converts a live-form poke-env Battle + gen9_stats.json
    (filtering opponent roles/moves by revealed moves) into a fixed-size float32
    observation vector, plus a 9-action legality mask (4 moves + 5 switches).
  - PPOActionEvaluator: loads a stable-baselines3 PPO checkpoint, masks illegal
    actions over the 9-action space, and returns:
      {
        "state_win_prob": float,
        "best_action": str,
        "action_scores": {action_str: float, ...}
      }
    Includes a deterministic heuristic fallback when no checkpoint is present.

Scope note:
  Uses a 9-action space (4 moves + 5 bench switches). Terastallization timing
  is not scored as separate actions; "<move_id>-tera" played actions are
  normalized to "<move_id>" when matching against action_scores.
"""

from __future__ import annotations

import json
import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from poke_env.battle import Battle, Move, Pokemon
from poke_env.battle.effect import Effect
from poke_env.battle.field import Field
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.status import Status
from poke_env.battle.weather import Weather
from poke_env.data import GenData, to_id_str

logger = logging.getLogger(__name__)

GEN = 9
ACTION_DIM = 9  # 4 moves + 5 bench switches

SRC_DIR = Path(__file__).resolve().parent
SYMBOLIC_DIR = SRC_DIR.parent
DEFAULT_STATS_PATH = SYMBOLIC_DIR / "data" / "gen9_stats.json"
DEFAULT_MODEL_PATH = SYMBOLIC_DIR / "models" / "ppo_randbats.zip"
DEFAULT_CALIBRATION_PATH = SYMBOLIC_DIR / "models" / "ppo_calibration.json"

# Observation indices of legality flags for the 9 actions (4 moves + 5 switches).
LEGAL_OBS_INDICES = (106, 117, 128, 139, 150, 156, 162, 168, 174)

TYPE_NAMES = (
    "NORMAL", "FIRE", "WATER", "ELECTRIC", "GRASS", "ICE", "FIGHTING", "POISON",
    "GROUND", "FLYING", "PSYCHIC", "BUG", "ROCK", "GHOST", "DRAGON", "DARK", "STEEL", "FAIRY",
)
_TYPE_TO_IDX = {t: i for i, t in enumerate(TYPE_NAMES)}

ROLE_NAMES = (
    "AV Pivot", "Bulky Attacker", "Bulky Setup", "Bulky Support", "Fast Attacker",
    "Fast Bulky Setup", "Fast Support", "Setup Sweeper", "Tera Blast user", "Wallbreaker",
)
_ROLE_TO_IDX = {r: i for i, r in enumerate(ROLE_NAMES)}

STATUS_NAMES = ("BRN", "PAR", "SLP", "FRZ", "PSN", "TOX")
_STATUS_TO_IDX = {s: i for i, s in enumerate(STATUS_NAMES)}

BOOST_KEYS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")

_WEATHER_GROUPS = (
    {Weather.SUNNYDAY, Weather.DESOLATELAND},
    {Weather.RAINDANCE, Weather.PRIMORDIALSEA},
    {Weather.SANDSTORM},
    {Weather.SNOW, Weather.SNOWSCAPE, Weather.HAIL},
)

_TERRAIN_FIELDS = (
    Field.ELECTRIC_TERRAIN,
    Field.GRASSY_TERRAIN,
    Field.MISTY_TERRAIN,
    Field.PSYCHIC_TERRAIN,
)

_HAZARD_SCALES = (
    (SideCondition.STEALTH_ROCK, 1.0),
    (SideCondition.SPIKES, 3.0),
    (SideCondition.TOXIC_SPIKES, 2.0),
    (SideCondition.STICKY_WEB, 1.0),
)

_PIVOT_MOVES = {
    "uturn", "voltswitch", "flipturn", "partingshot", "teleport", "chillyreception",
}
_HAZARD_CONDS = {"STEALTH_ROCK", "SPIKES", "TOXIC_SPIKES", "STICKY_WEB"}

_ABSORB_ABILITY_TYPE = {
    "levitate": "GROUND",
    "eartheater": "GROUND",
    "waterabsorb": "WATER",
    "dryskin": "WATER",
    "stormdrain": "WATER",
    "voltabsorb": "ELECTRIC",
    "lightningrod": "ELECTRIC",
    "motordrive": "ELECTRIC",
    "flashfire": "FIRE",
    "wellbakedbody": "FIRE",
    "sapsipper": "GRASS",
}
_ABILITY_IGNORING = {"moldbreaker", "teravolt", "turboblaze"}
_ABSORB_CHECK_SKIP = {"terablast", "thousandarrows"}

_DEX = GenData.from_gen(GEN).pokedex


@lru_cache(maxsize=None)
def _cached_move(move_id: str) -> Optional[Move]:
    try:
        return Move(move_id, gen=GEN)
    except Exception:
        return None


def _move_threat_flags(move_id: str) -> tuple[bool, bool, bool, bool, bool, bool]:
    """Return (priority, recovery, hazard, setup, status, pivot) flags for a move."""
    mv = _cached_move(move_id)
    if mv is None:
        return (False, False, False, False, False, False)
    return (
        (mv.base_power or 0) > 0 and _safe_priority(mv) > 0,
        (mv.heal or 0) > 0,
        mv.side_condition is not None and mv.side_condition.name in _HAZARD_CONDS,
        bool(mv.boosts and any(v > 0 for v in mv.boosts.values())),
        mv.status is not None,
        move_id in _PIVOT_MOVES,
    )


def _safe_priority(move: Optional[Move]) -> int:
    if move is None:
        return 0
    try:
        return int(move.priority)
    except Exception:
        return 0


def _boost_multiplier(stage: int) -> float:
    stage = max(-6, min(6, int(stage)))
    if stage >= 0:
        return (2.0 + stage) / 2.0
    return 2.0 / (2.0 - stage)


def _estimate_stat(mon: Optional[Pokemon], key: str) -> float:
    if mon is None:
        return 100.0
    stats = getattr(mon, "stats", None) or {}
    known = stats.get(key)
    if known:
        return float(known)
    base = (mon.base_stats or {}).get(key, 80)
    lvl = getattr(mon, "level", None) or 80
    point = (2 * base + 31 + 85 // 4) * lvl // 100
    if key == "hp":
        return float(point + lvl + 10)
    return float(point + 5)


def _effective_speed(mon: Optional[Pokemon]) -> float:
    if mon is None:
        return 100.0
    spe = _estimate_stat(mon, "spe")
    boosts = getattr(mon, "boosts", None) or {}
    spe *= _boost_multiplier(boosts.get("spe", 0))
    if getattr(mon, "status", None) == Status.PAR:
        spe *= 0.5
    if to_id_str(getattr(mon, "item", None) or "") == "choicescarf":
        spe *= 1.5
    return spe


def _max_hp(mon: Optional[Pokemon]) -> float:
    if mon is None:
        return 100.0
    mx = getattr(mon, "max_hp", 0) or 0
    if mx > 0:
        return float(mx)
    return _estimate_stat(mon, "hp")


def _ability_immune(attacker: Optional[Pokemon], move: Move, defender: Optional[Pokemon]) -> bool:
    if defender is None or move.type is None or move.id in _ABSORB_CHECK_SKIP:
        return False
    if attacker is not None and to_id_str(getattr(attacker, "ability", None) or "") in _ABILITY_IGNORING:
        return False
    ab = to_id_str(getattr(defender, "ability", None) or "")
    if ab:
        return _ABSORB_ABILITY_TYPE.get(ab) == move.type.name
    poss = [to_id_str(a) for a in (getattr(defender, "possible_abilities", None) or [])]
    if poss and all(_ABSORB_ABILITY_TYPE.get(a) == move.type.name for a in poss):
        return True
    return False


def _estimate_damage_fraction(
    attacker: Optional[Pokemon], move: Optional[Move], defender: Optional[Pokemon]
) -> float:
    """Estimated damage as a fraction of defender max HP, clamped to [0, 1.5]."""
    if attacker is None or defender is None or move is None:
        return 0.0
    try:
        bp = float(move.base_power or 0)
        if bp <= 0:
            return 0.0
        if _ability_immune(attacker, move, defender):
            return 0.0
        type_mult = float(defender.damage_multiplier(move))
        if type_mult <= 0.0:
            return 0.0

        physical = move.category.name == "PHYSICAL"
        atk_key = "atk" if physical else "spa"
        def_key = "def" if physical else "spd"

        atk_boosts = getattr(attacker, "boosts", None) or {}
        def_boosts = getattr(defender, "boosts", None) or {}
        a = _estimate_stat(attacker, atk_key) * _boost_multiplier(atk_boosts.get(atk_key, 0))
        d = _estimate_stat(defender, def_key) * _boost_multiplier(def_boosts.get(def_key, 0))
        if d <= 0:
            return 0.0

        lvl = getattr(attacker, "level", None) or 80
        base = ((2.0 * lvl / 5.0 + 2.0) * bp * a / d) / 50.0 + 2.0
        types = [t for t in (getattr(attacker, "types", None) or ()) if t is not None]
        stab = 1.5 if move.type in types else 1.0
        dmg = base * type_mult * stab * 0.925

        if physical and getattr(attacker, "status", None) == Status.BRN:
            dmg *= 0.5

        maxhp = _max_hp(defender)
        return min(1.5, max(0.0, dmg / maxhp)) if maxhp > 0 else 0.0
    except Exception:
        return 0.0


def _base_species_id(species: str) -> str:
    sid = to_id_str(species or "")
    entry = _DEX.get(sid) or {}
    return to_id_str(entry.get("baseSpecies", sid))


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p / (1.0 - p))


class RandbatsFeatureExtractor:
    """Converts a poke-env Battle + gen9_stats.json into a normalized float32 vector."""

    # Block sizes:
    # global(21) + self_active(39) + opp_active(39) + summary(7)
    # + moves(4*11=44) + switches(5*6=30) + opp_threats(36) = 216
    OBS_DIM = 216

    def __init__(self, stats_path: str | Path | None = DEFAULT_STATS_PATH) -> None:
        self.stats_path = Path(stats_path) if stats_path is not None else DEFAULT_STATS_PATH
        self.species_stats: dict[str, dict[str, Any]] = {}
        self._load_stats()
        self.obs_dim = self.OBS_DIM

    def _load_stats(self) -> None:
        if not self.stats_path.is_file():
            logger.warning("gen9_stats.json not found at %s; opponent priors disabled.", self.stats_path)
            return
        try:
            raw = json.loads(self.stats_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read %s (%s); opponent priors disabled.", self.stats_path, exc)
            return

        for species_name, info in raw.items():
            roles_parsed: list[dict[str, Any]] = []
            for role_name, role_info in (info.get("roles") or {}).items():
                moves = {
                    to_id_str(m): float(p)
                    for m, p in (role_info.get("moves") or {}).items()
                }
                roles_parsed.append({
                    "role": role_name,
                    "weight": float(role_info.get("weight", 1.0)),
                    "moves": moves,
                    "abilities": {to_id_str(a): float(p) for a, p in (role_info.get("abilities") or {}).items()},
                    "items": {to_id_str(it): float(p) for it, p in (role_info.get("items") or {}).items()},
                })
            self.species_stats[to_id_str(species_name)] = {
                "level": int(info.get("level", 80)),
                "roles": roles_parsed,
            }

    def _lookup_species(self, species: str) -> Optional[dict[str, Any]]:
        sid = to_id_str(species or "")
        if sid in self.species_stats:
            return self.species_stats[sid]
        base = _base_species_id(sid)
        return self.species_stats.get(base)

    def filter_opponent_roles(
        self, species: str, revealed_moves: Iterable[str]
    ) -> list[tuple[float, dict[str, Any]]]:
        """Posterior distribution over opponent roles consistent with revealed moves."""
        entry = self._lookup_species(species)
        if not entry or not entry["roles"]:
            return []

        revealed = {to_id_str(m) for m in revealed_moves if m}
        roles = entry["roles"]
        if not revealed:
            total = sum(r["weight"] for r in roles) or 1.0
            return [(r["weight"] / total, r) for r in roles]

        exact = [r for r in roles if revealed <= set(r["moves"].keys())]
        if exact:
            scored = []
            for r in exact:
                like = r["weight"]
                for mid in revealed:
                    like *= max(1e-3, r["moves"].get(mid, 0.0))
                scored.append((like, r))
        else:
            # Graceful fallback: keep roles with maximum overlap with revealed moves.
            max_hits = max(len(revealed & set(r["moves"].keys())) for r in roles)
            cands = [r for r in roles if len(revealed & set(r["moves"].keys())) == max_hits]
            scored = [(r["weight"], r) for r in cands]

        total = sum(w for w, _ in scored)
        if total <= 0:
            u = 1.0 / len(scored)
            return [(u, r) for _, r in scored]
        return [(w / total, r) for w, r in scored]

    def opponent_move_probs(self, opp: Optional[Pokemon]) -> dict[str, float]:
        """Compute P(opp carries move_id | revealed moves) from gen9_stats.json."""
        if opp is None:
            return {}
        revealed = {to_id_str(m) for m in (opp.moves or {}).keys()}
        post_roles = self.filter_opponent_roles(opp.species, revealed)
        if not post_roles:
            return {m: 1.0 for m in revealed}

        probs: dict[str, float] = {}
        for role_p, role_data in post_roles:
            for mid, mp in role_data["moves"].items():
                probs[mid] = probs.get(mid, 0.0) + role_p * mp
        for mid in revealed:
            probs[mid] = 1.0
        return probs

    def _opponent_threat_vector(
        self, opp: Optional[Pokemon], me: Optional[Pokemon]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (36-d threat vector, 18-d coverage probs)."""
        vec = np.zeros(36, dtype=np.float32)
        coverage = np.zeros(18, dtype=np.float32)
        if opp is None:
            return vec, coverage

        revealed = {to_id_str(m) for m in (opp.moves or {}).keys()}
        post_roles = self.filter_opponent_roles(opp.species, revealed)

        # 10-d role distribution
        for role_p, role_data in post_roles:
            r_idx = _ROLE_TO_IDX.get(role_data["role"])
            if r_idx is not None:
                vec[r_idx] += float(role_p)

        # Move probabilities conditioned on revealed moves
        move_probs = self.opponent_move_probs(opp)

        # 6-d threat probabilities: priority, recovery, hazard, setup, status, pivot
        threat_probs = np.zeros(6, dtype=np.float32)
        if post_roles:
            for role_p, role_data in post_roles:
                not_flag = np.ones(6, dtype=np.float64)
                for mid, mp in role_data["moves"].items():
                    p = 1.0 if mid in revealed else min(1.0, max(0.0, mp))
                    for k, flagged in enumerate(_move_threat_flags(mid)):
                        if flagged:
                            not_flag[k] *= (1.0 - p)
                threat_probs += float(role_p) * (1.0 - not_flag).astype(np.float32)
        else:
            for mid in revealed:
                for k, flagged in enumerate(_move_threat_flags(mid)):
                    if flagged:
                        threat_probs[k] = 1.0

        vec[10:16] = np.clip(threat_probs, 0.0, 1.0)

        # 18-d offensive type coverage + max expected incoming damage
        max_incoming = 0.0
        for mid, p in move_probs.items():
            mv = _cached_move(mid)
            if mv is None or (mv.base_power or 0) <= 0:
                continue
            if mv.type is not None and mv.type.name in _TYPE_TO_IDX:
                t_idx = _TYPE_TO_IDX[mv.type.name]
                # Combine probabilistically: 1 - prod(1 - p)
                coverage[t_idx] = 1.0 - (1.0 - coverage[t_idx]) * (1.0 - min(1.0, max(0.0, p)))
            if me is not None:
                dmg = _estimate_damage_fraction(opp, mv, me)
                max_incoming = max(max_incoming, float(p) * dmg)

        vec[16:34] = np.clip(coverage, 0.0, 1.0)
        vec[34] = float(min(1.5, max_incoming))
        vec[35] = float(min(1.0, len(revealed) / 4.0))
        return vec, coverage

    # --- 9-action space mapping -----------------------------------------------------------

    @staticmethod
    def get_move_slots(battle: Battle) -> list[Move]:
        """Return up to 4 move slots for active_pokemon matching SinglesEnv ordering."""
        me = battle.active_pokemon
        avail = list(battle.available_moves or [])
        if me is None:
            return avail[:4]
        known = list((me.moves or {}).values())[:4]
        known_ids = {m.id for m in known}
        if len(avail) == 1 and avail[0].id not in known_ids:
            # Struggle / locked pseudo-move
            return avail[:4]
        if known:
            return known
        return avail[:4]

    @staticmethod
    def get_switch_slots(battle: Battle) -> list[Pokemon]:
        """Return up to 5 non-active team Pokemon in team order."""
        slots = [m for m in battle.team.values() if not m.active]
        if len(slots) > 5:
            slots = [m for m in slots if not m.fainted] or slots
        return slots[:5]

    @classmethod
    def get_action_mask_and_labels(
        cls, battle: Battle
    ) -> tuple[np.ndarray, list[Optional[str]], list[Any]]:
        """Return (mask[9], labels[9], targets[9]) over the fixed 9-action space."""
        mask = np.zeros(ACTION_DIM, dtype=bool)
        labels: list[Optional[str]] = [None] * ACTION_DIM
        targets: list[Any] = [None] * ACTION_DIM

        me = battle.active_pokemon
        active_fainted = bool(me is not None and me.fainted)
        avail_move_ids = {m.id for m in (battle.available_moves or [])}
        if not battle.force_switch and not active_fainted and avail_move_ids:
            move_slots = cls.get_move_slots(battle)
            for i, mv in enumerate(move_slots[:4]):
                if mv.id in avail_move_ids:
                    mask[i] = True
                    labels[i] = mv.id
                    targets[i] = mv

        avail_switches = list(battle.available_switches or [])
        avail_switch_ids = {id(m) for m in avail_switches}
        avail_switch_species = {to_id_str(m.species) for m in avail_switches}
        if avail_switches:
            switch_slots = cls.get_switch_slots(battle)
            for j, mon in enumerate(switch_slots[:5]):
                sp_id = to_id_str(mon.species)
                if id(mon) in avail_switch_ids or (not mon.fainted and sp_id in avail_switch_species):
                    idx = 4 + j
                    mask[idx] = True
                    labels[idx] = f"switch {sp_id}"
                    targets[idx] = mon

        return mask, labels, targets

    # --- feature extraction ---------------------------------------------------------------

    @staticmethod
    def _encode_pokemon(mon: Optional[Pokemon]) -> np.ndarray:
        """39-d feature block for an active Pokemon."""
        out = np.zeros(39, dtype=np.float32)
        if mon is None:
            out[1] = 1.0  # fainted/missing
            return out

        out[0] = float(max(0.0, min(1.0, mon.current_hp_fraction or 0.0)))
        out[1] = 1.0 if mon.fainted else 0.0

        boosts = getattr(mon, "boosts", None) or {}
        for i, key in enumerate(BOOST_KEYS):
            out[2 + i] = float(max(-1.0, min(1.0, boosts.get(key, 0) / 6.0)))

        st = getattr(mon, "status", None)
        if st is not None and st.name in _STATUS_TO_IDX:
            out[9 + _STATUS_TO_IDX[st.name]] = 1.0

        for t in (getattr(mon, "types", None) or ()):
            if t is not None and t.name in _TYPE_TO_IDX:
                out[15 + _TYPE_TO_IDX[t.name]] = 1.0

        out[33] = 1.0 if getattr(mon, "is_terastallized", False) else 0.0

        for i, key in enumerate(("atk", "def", "spa", "spd", "spe")):
            out[34 + i] = float(min(1.5, _estimate_stat(mon, key) / 500.0))

        return out

    def extract(self, battle: Battle) -> np.ndarray:
        """Convert Battle into a normalized float32 vector of shape (OBS_DIM,)."""
        obs = np.zeros(self.OBS_DIM, dtype=np.float32)
        me = battle.active_pokemon
        opp = battle.opponent_active_pokemon

        # 1. Global & side fields (21 dims: [0:21])
        obs[0] = float(min(1.0, (battle.turn or 0) / 50.0))
        obs[1] = 1.0 if battle.force_switch else 0.0
        obs[2] = 1.0 if battle.trapped else 0.0
        obs[3] = 1.0 if battle.can_tera else 0.0

        weathers = set((battle.weather or {}).keys())
        for i, grp in enumerate(_WEATHER_GROUPS):
            if weathers & grp:
                obs[4 + i] = 1.0

        fields = set((battle.fields or {}).keys())
        for i, tf in enumerate(_TERRAIN_FIELDS):
            if tf in fields:
                obs[8 + i] = 1.0
        obs[12] = 1.0 if Field.TRICK_ROOM in fields else 0.0

        for i, (sc, scale) in enumerate(_HAZARD_SCALES):
            obs[13 + i] = float(min(1.0, (battle.side_conditions or {}).get(sc, 0) / scale))
            obs[17 + i] = float(min(1.0, (battle.opponent_side_conditions or {}).get(sc, 0) / scale))

        # 2. Active Pokemon blocks (39 + 39 dims: [21:99])
        obs[21:60] = self._encode_pokemon(me)
        obs[60:99] = self._encode_pokemon(opp)

        # 3. Team & matchup summary (7 dims: [99:106])
        our_team = list((battle.team or {}).values())
        our_alive = sum(1 for m in our_team if not m.fainted)
        our_hp = sum(float(m.current_hp_fraction or 0.0) for m in our_team if not m.fainted)

        opp_team = list((battle.opponent_team or {}).values())
        unseen_opp = max(0, 6 - len(opp_team))
        opp_alive = sum(1 for m in opp_team if not m.fainted) + unseen_opp
        opp_hp = sum(float(m.current_hp_fraction or 0.0) for m in opp_team if not m.fainted) + float(unseen_opp)

        obs[99] = float(our_alive / 6.0)
        obs[100] = float(our_hp / 6.0)
        obs[101] = float(unseen_opp / 6.0)
        obs[102] = float(opp_alive / 6.0)
        obs[103] = float(opp_hp / 6.0)

        my_spe = _effective_speed(me)
        opp_spe = _effective_speed(opp)
        obs[104] = float(math.tanh((my_spe - opp_spe) / 100.0))

        # 4. Opponent threats & set predictions (36 dims: [180:216]) - compute first for switch matchup
        threat_vec, opp_coverage = self._opponent_threat_vector(opp, me)
        obs[180:216] = threat_vec

        # 5. Available / slot move features (4 x 11 = 44 dims: [106:150])
        avail_move_ids = {m.id for m in (battle.available_moves or [])}
        move_slots = self.get_move_slots(battle)
        best_eff = 0.0
        me_types = [t for t in (getattr(me, "types", None) or ()) if t is not None] if me else []

        active_fainted = bool(me is not None and me.fainted)
        for i, mv in enumerate(move_slots[:4]):
            base = 106 + i * 11
            is_legal = (not battle.force_switch) and (not active_fainted) and (mv.id in avail_move_ids)
            bp = float(mv.base_power or 0)
            cat_name = mv.category.name if mv.category is not None else "STATUS"

            type_mult = 0.0
            immune = False
            if bp > 0 and opp is not None:
                type_mult = float(opp.damage_multiplier(mv))
                immune = (type_mult == 0.0) or _ability_immune(me, mv, opp)
                if is_legal and not immune:
                    best_eff = max(best_eff, type_mult / 4.0)

            est_dmg = _estimate_damage_fraction(me, mv, opp) if (me and opp) else 0.0
            is_stab = 1.0 if (bp > 0 and mv.type in me_types) else 0.0
            is_heal_setup = 1.0 if ((mv.heal or 0) > 0 or (mv.boosts and any(v > 0 for v in mv.boosts.values()))) else 0.0

            obs[base + 0] = 1.0 if is_legal else 0.0
            obs[base + 1] = float(min(1.5, bp / 150.0))
            obs[base + 2] = float(min(1.0, type_mult / 4.0))
            obs[base + 3] = 1.0 if immune else 0.0
            obs[base + 4] = is_stab
            obs[base + 5] = float(min(1.5, est_dmg))
            obs[base + 6] = 1.0 if cat_name == "PHYSICAL" else 0.0
            obs[base + 7] = 1.0 if cat_name == "SPECIAL" else 0.0
            obs[base + 8] = 1.0 if cat_name == "STATUS" else 0.0
            obs[base + 9] = 1.0 if _safe_priority(mv) > 0 else 0.0
            obs[base + 10] = is_heal_setup

        obs[105] = float(min(1.0, best_eff))

        # 6. Switch slot features (5 x 6 = 30 dims: [150:180])
        avail_switches = list(battle.available_switches or [])
        avail_switch_ids = {id(m) for m in avail_switches}
        avail_switch_species = {to_id_str(m.species) for m in avail_switches}
        switch_slots = self.get_switch_slots(battle)

        for j, mon in enumerate(switch_slots[:5]):
            base = 150 + j * 6
            sp_id = to_id_str(mon.species)
            is_legal = id(mon) in avail_switch_ids or (not mon.fainted and sp_id in avail_switch_species)
            hp_frac = float(max(0.0, min(1.0, mon.current_hp_fraction or 0.0))) if not mon.fainted else 0.0

            off_mult = 0.0
            if opp is not None and not mon.fainted:
                for mv in (mon.moves or {}).values():
                    if (mv.base_power or 0) > 0 and not _ability_immune(mon, mv, opp):
                        off_mult = max(off_mult, float(opp.damage_multiplier(mv)) / 4.0)

            def_threat = 0.0
            if opp is not None and not mon.fainted:
                # Expected worst incoming type multiplier from predicted coverage + opp STABs
                opp_types = [t.name for t in (getattr(opp, "types", None) or ()) if t is not None]
                for idx_t, t_name in enumerate(TYPE_NAMES):
                    p_cov = float(opp_coverage[idx_t])
                    if t_name in opp_types:
                        p_cov = max(p_cov, 0.75)
                    if p_cov <= 0.0:
                        continue
                    try:
                        # Use a proxy move of type t_name via mon.damage_multiplier on a cached type move
                        mult = _type_multiplier_against(mon, t_name)
                        def_threat = max(def_threat, p_cov * (mult / 4.0))
                    except Exception:
                        pass

            obs[base + 0] = 1.0 if is_legal else 0.0
            obs[base + 1] = hp_frac
            obs[base + 2] = 1.0 if (mon.status is not None and not mon.fainted) else 0.0
            obs[base + 3] = float(min(1.0, off_mult))
            obs[base + 4] = float(min(1.0, def_threat))
            obs[base + 5] = 1.0 if (_effective_speed(mon) > opp_spe and not mon.fainted) else 0.0

        return np.nan_to_num(obs, nan=0.0, posinf=1.5, neginf=-1.5).astype(np.float32)

    def extract_opponent_threats(self, battle: Battle, top_k: int = 4) -> dict[str, Any]:
        """Return structured opponent threat probabilities filtered by revealed moves."""
        opp = battle.opponent_active_pokemon
        me = battle.active_pokemon
        if opp is None:
            return {
                "opponent_species": None,
                "likely_roles": {},
                "threat_flags": {
                    "priority": 0.0,
                    "recovery": 0.0,
                    "hazard": 0.0,
                    "setup": 0.0,
                    "status": 0.0,
                    "pivot": 0.0,
                },
                "likely_moves": [],
                "super_effective_threats": [],
            }

        revealed = {to_id_str(m) for m in (opp.moves or {}).keys()}
        post_roles = self.filter_opponent_roles(opp.species, revealed)
        likely_roles = {
            role_data["role"]: round(float(role_p), 4)
            for role_p, role_data in sorted(post_roles, key=lambda kv: -kv[0])
            if role_p >= 0.05
        }

        threat_vec, _ = self._opponent_threat_vector(opp, me)
        threat_names = ("priority", "recovery", "hazard", "setup", "status", "pivot")
        threat_flags = {
            name: round(float(threat_vec[10 + idx]), 4)
            for idx, name in enumerate(threat_names)
        }

        move_probs = self.opponent_move_probs(opp)
        move_entries: list[dict[str, Any]] = []
        for mid, prob in move_probs.items():
            mv = _cached_move(mid)
            if mv is None:
                continue
            bp = int(mv.base_power or 0)
            type_name = mv.type.name if mv.type is not None else None
            type_mult = 1.0
            est_dmg = 0.0
            if bp > 0 and me is not None:
                if _ability_immune(opp, mv, me):
                    type_mult = 0.0
                    est_dmg = 0.0
                else:
                    type_mult = float(me.damage_multiplier(mv))
                    est_dmg = _estimate_damage_fraction(opp, mv, me)
            move_entries.append({
                "move": mid,
                "prob": round(float(prob), 4),
                "revealed": mid in revealed,
                "type": type_name,
                "base_power": bp,
                "type_mult": round(type_mult, 2),
                "est_damage_frac": round(float(est_dmg), 4),
                "super_effective": bool(bp > 0 and type_mult >= 2.0),
            })

        move_entries.sort(
            key=lambda m: (
                -(m["prob"] * max(m["est_damage_frac"], 0.25 if m["base_power"] > 0 else 0.1)),
                -m["prob"],
                m["move"],
            )
        )
        top_moves = move_entries[:top_k]
        se_threats = [m for m in move_entries if m["super_effective"] and m["prob"] >= 0.25]
        return {
            "opponent_species": to_id_str(opp.species),
            "likely_roles": likely_roles,
            "threat_flags": threat_flags,
            "likely_moves": top_moves,
            "super_effective_threats": se_threats,
        }

    def extract_with_mask(
        self, battle: Battle
    ) -> tuple[np.ndarray, np.ndarray, list[Optional[str]], list[Any]]:
        obs = self.extract(battle)
        mask, labels, targets = self.get_action_mask_and_labels(battle)
        return obs, mask, labels, targets


_TYPE_SAMPLE_MOVE = {
    "NORMAL": "bodyslam",
    "FIRE": "flamethrower",
    "WATER": "surf",
    "ELECTRIC": "thunderbolt",
    "GRASS": "energyball",
    "ICE": "icebeam",
    "FIGHTING": "closecombat",
    "POISON": "sludgebomb",
    "GROUND": "earthquake",
    "FLYING": "airslash",
    "PSYCHIC": "psychic",
    "BUG": "bugbuzz",
    "ROCK": "stoneedge",
    "GHOST": "shadowball",
    "DRAGON": "dragonpulse",
    "DARK": "darkpulse",
    "STEEL": "flashcannon",
    "FAIRY": "moonblast",
}


def _type_multiplier_against(defender: Pokemon, type_name: str) -> float:
    mid = _TYPE_SAMPLE_MOVE.get(type_name)
    mv = _cached_move(mid) if mid else None
    if mv is None:
        return 1.0
    return float(defender.damage_multiplier(mv))


try:
    import torch as _th
    from torch.distributions import Categorical as _TorchCategorical
    from stable_baselines3.common.policies import ActorCriticPolicy as _SB3ActorCriticPolicy

    class MaskedActorCriticPolicy(_SB3ActorCriticPolicy):
        """SB3 ActorCriticPolicy that masks illegal actions using obs legality flags."""

        def _masked_dist(self, obs: _th.Tensor, latent_pi: _th.Tensor):
            dist = self._get_action_dist_from_latent(latent_pi)
            obs_f = obs.float()
            mask = obs_f[:, LEGAL_OBS_INDICES] > 0.5
            no_legal = ~mask.any(dim=-1, keepdim=True)
            mask = mask | no_legal
            masked_logits = dist.distribution.logits.masked_fill(~mask, -1e9)
            dist.distribution = _TorchCategorical(logits=masked_logits)
            return dist

        def forward(self, obs: _th.Tensor, deterministic: bool = False):
            features = self.extract_features(obs)
            if self.share_features_extractor:
                latent_pi, latent_vf = self.mlp_extractor(features)
            else:
                pi_features, vf_features = features
                latent_pi = self.mlp_extractor.forward_actor(pi_features)
                latent_vf = self.mlp_extractor.forward_critic(vf_features)
            values = self.value_net(latent_vf)
            distribution = self._masked_dist(obs, latent_pi)
            actions = distribution.get_actions(deterministic=deterministic)
            log_prob = distribution.log_prob(actions)
            actions = actions.reshape((-1, *self.action_space.shape))
            return actions, values, log_prob

        def evaluate_actions(self, obs, actions):
            features = self.extract_features(obs)
            if self.share_features_extractor:
                latent_pi, latent_vf = self.mlp_extractor(features)
            else:
                pi_features, vf_features = features
                latent_pi = self.mlp_extractor.forward_actor(pi_features)
                latent_vf = self.mlp_extractor.forward_critic(vf_features)
            distribution = self._masked_dist(obs, latent_pi)
            log_prob = distribution.log_prob(actions)
            values = self.value_net(latent_vf)
            entropy = distribution.entropy()
            return values, log_prob, entropy

        def get_distribution(self, obs):
            features = super().extract_features(obs, self.pi_features_extractor)
            latent_pi = self.mlp_extractor.forward_actor(features)
            return self._masked_dist(obs, latent_pi)
except ImportError:
    MaskedActorCriticPolicy = None  # type: ignore[assignment,misc]


class PPOActionEvaluator:
    """Evaluates legal actions in a poke-env Battle using a trained SB3 PPO policy."""

    def __init__(
        self,
        model_path: str | Path | None = DEFAULT_MODEL_PATH,
        stats_path: str | Path | None = DEFAULT_STATS_PATH,
        calibration_path: str | Path | None = None,
        value_scale: Optional[float] = None,
        value_bias: Optional[float] = None,
        advantage_scale: Optional[float] = None,
        device: str = "cpu",
    ) -> None:
        self.extractor = RandbatsFeatureExtractor(stats_path=stats_path)
        self.model_path = Path(model_path) if model_path is not None else None
        self.model = None
        self._torch = None

        # Default calibration parameters (overridden by calibration JSON or explicit args)
        self.value_scale = 2.0
        self.value_bias = 0.0
        self.advantage_scale = 0.5

        cal_path = (
            Path(calibration_path)
            if calibration_path is not None
            else (
                self.model_path.with_name("ppo_calibration.json")
                if self.model_path is not None
                else DEFAULT_CALIBRATION_PATH
            )
        )
        if cal_path.is_file():
            try:
                cal = json.loads(cal_path.read_text(encoding="utf-8"))
                self.value_scale = float(cal.get("value_scale", self.value_scale))
                self.value_bias = float(cal.get("value_bias", self.value_bias))
                self.advantage_scale = float(cal.get("advantage_scale", self.advantage_scale))
            except Exception as exc:
                logger.warning("Failed to load calibration %s (%s); using defaults.", cal_path, exc)

        if value_scale is not None:
            self.value_scale = float(value_scale)
        if value_bias is not None:
            self.value_bias = float(value_bias)
        if advantage_scale is not None:
            self.advantage_scale = float(advantage_scale)

        if self.model_path is not None and self.model_path.is_file():
            try:
                import torch
                from stable_baselines3 import PPO

                loaded = PPO.load(str(self.model_path), device=device)
                obs_shape = getattr(loaded.observation_space, "shape", None)
                act_n = getattr(loaded.action_space, "n", None)
                if obs_shape != (self.extractor.obs_dim,) or act_n != ACTION_DIM:
                    logger.warning(
                        "PPO checkpoint shape mismatch (obs=%s, act=%s vs expected (%d,), %d); "
                        "using heuristic fallback.",
                        obs_shape, act_n, self.extractor.obs_dim, ACTION_DIM,
                    )
                else:
                    self.model = loaded
                    self._torch = torch
            except Exception as exc:
                logger.warning("Failed to load PPO checkpoint %s (%s); using heuristic fallback.", self.model_path, exc)
        else:
            logger.info("No PPO checkpoint at %s; using heuristic fallback.", self.model_path)

    @property
    def is_trained(self) -> bool:
        return self.model is not None

    def _heuristic_evaluate(
        self,
        battle: Battle,
        obs: np.ndarray,
        mask: np.ndarray,
        labels: list[Optional[str]],
    ) -> dict[str, Any]:
        """Deterministic fallback evaluator using extracted features & matchup heuristics."""
        legal_indices = [i for i in range(ACTION_DIM) if mask[i] and labels[i] is not None]
        if not legal_indices:
            return {"state_win_prob": 0.5, "best_action": "", "action_scores": {}}

        # State win probability from team HP / alive balance + active HP advantage
        our_hp = float(obs[100])
        opp_hp = float(obs[103])
        our_alive = float(obs[99])
        opp_alive = float(obs[102])
        win_logit = 3.0 * (our_hp - opp_hp) + 1.5 * (our_alive - opp_alive)
        state_win_prob = _sigmoid(win_logit)

        raw_scores: dict[int, float] = {}
        me_hp = float(obs[21])
        opp_hp_active = float(obs[60])
        expected_incoming = float(obs[214])  # expected_max_incoming_dmg

        for idx in legal_indices:
            if idx < 4:
                base = 106 + idx * 11
                est_dmg = float(obs[base + 5])
                is_immune = obs[base + 3] > 0.5
                is_status_cat = obs[base + 8] > 0.5
                is_prio = obs[base + 9] > 0.5
                is_heal_setup = obs[base + 10] > 0.5

                if is_immune:
                    score = -2.0
                elif not is_status_cat:
                    ko_bonus = 0.8 if (opp_hp_active > 0 and est_dmg >= opp_hp_active) else 0.0
                    prio_bonus = 0.25 if (is_prio and opp_hp_active <= 0.35) else 0.0
                    score = 2.0 * min(est_dmg, max(opp_hp_active, 0.2)) + ko_bonus + prio_bonus
                else:
                    # Setup/heal when relatively safe; status moves moderate priority
                    if is_heal_setup:
                        score = 0.65 if (me_hp < 0.65 or expected_incoming < 0.35) else -0.3
                    else:
                        score = 0.45 if expected_incoming < 0.45 else -0.2
            else:
                sw_idx = idx - 4
                base = 150 + sw_idx * 6
                sw_hp = float(obs[base + 1])
                off_mult = float(obs[base + 3])
                def_threat = float(obs[base + 4])
                faster = float(obs[base + 5])
                if battle.force_switch:
                    score = 1.2 * off_mult - 0.9 * def_threat + 0.5 * sw_hp + 0.2 * faster
                else:
                    # Only prefer voluntary switching when current matchup is unfavorable
                    switch_penalty = -0.35 if expected_incoming < 0.45 else 0.15
                    score = switch_penalty + 0.9 * off_mult - 0.8 * def_threat + 0.3 * sw_hp

            raw_scores[idx] = score

        max_raw = max(raw_scores.values())
        base_logit = _logit(state_win_prob)
        action_scores = {
            labels[idx]: round(_sigmoid(base_logit + (raw_scores[idx] - max_raw)), 4)
            for idx in legal_indices
            if labels[idx] is not None
        }
        best_action = max(action_scores, key=action_scores.get)
        return {
            "state_win_prob": round(state_win_prob, 4),
            "best_action": best_action,
            "action_scores": action_scores,
        }

    def evaluate(self, battle: Battle, include_threats: bool = False) -> dict[str, Any]:
        """Evaluate a live-form Battle and return state_win_prob, best_action, action_scores."""
        obs, mask, labels, _ = self.extractor.extract_with_mask(battle)
        legal_indices = [i for i in range(ACTION_DIM) if mask[i] and labels[i] is not None]

        if not legal_indices:
            out: dict[str, Any] = {"state_win_prob": 0.5, "best_action": "", "action_scores": {}}
            if include_threats:
                out["threats"] = self.extractor.extract_opponent_threats(battle)
            return out

        if self.model is None or self._torch is None:
            out = self._heuristic_evaluate(battle, obs, mask, labels)
            if include_threats:
                out["threats"] = self.extractor.extract_opponent_threats(battle)
            return out

        torch = self._torch
        obs_t, _ = self.model.policy.obs_to_tensor(obs)
        with torch.no_grad():
            dist = self.model.policy.get_distribution(obs_t)
            logits = dist.distribution.logits.squeeze(0).cpu().numpy()
            value = float(self.model.policy.predict_values(obs_t).squeeze().cpu().item())

        # Calibrated critic win probability and action-value gap scaling.
        state_win_prob = _sigmoid(self.value_scale * value + self.value_bias)
        base_logit = _logit(state_win_prob)

        legal_logits = {idx: float(logits[idx]) for idx in legal_indices}
        max_logit = max(legal_logits.values())

        action_scores = {
            labels[idx]: round(
                _sigmoid(base_logit + self.advantage_scale * (legal_logits[idx] - max_logit)),
                4,
            )
            for idx in legal_indices
            if labels[idx] is not None
        }
        best_action = max(action_scores, key=action_scores.get)
        out: dict[str, Any] = {
            "state_win_prob": round(state_win_prob, 4),
            "best_action": best_action,
            "action_scores": action_scores,
        }
        if include_threats:
            out["threats"] = self.extractor.extract_opponent_threats(battle)
        return out


def normalize_action_name(action: str) -> str:
    """Strip Showdown/decisions -tera suffix so Tera moves match 9-action keys."""
    text = str(action or "").strip()
    if text.endswith("-tera"):
        return text[:-5]
    return text


def evaluate_battle(
    battle: Battle,
    evaluator: Optional[PPOActionEvaluator] = None,
    include_threats: bool = False,
) -> dict[str, Any]:
    """Convenience entrypoint: evaluate a single live-form poke-env Battle."""
    ev = evaluator if evaluator is not None else PPOActionEvaluator()
    return ev.evaluate(battle, include_threats=include_threats)
