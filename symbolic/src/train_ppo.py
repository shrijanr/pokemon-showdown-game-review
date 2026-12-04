#!/usr/bin/env python3
"""Train and calibrate a stable-baselines3 PPO agent for Gen 9 Random Battles.

Uses the exact same RandbatsFeatureExtractor (216-d normalized float32 vector),
MaskedActorCriticPolicy (illegal action masking inside the policy), and
9-action space (4 moves + 5 bench switches) as PPOActionEvaluator.

Supports:
  - Live Showdown server mode (--mode live, or auto when localhost:8000 is up):
    Uses poke-env's SinglesEnv + SingleAgentWrapper against RandomPlayer /
    MaxBasePowerPlayer / SimpleHeuristicsPlayer.
  - Offline simulator mode (--mode offline, or auto fallback when no server is
    running): Simulates full 6v6 Gen 9 Random Battles using poke-env Battle
    objects stepped via poke-engine against RandomPlayer / MaxBasePowerPlayer /
    SimpleHeuristicsPlayer.
  - Curriculum training (--opponent curriculum): progresses from RandomPlayer ->
    MaxBasePowerPlayer -> SimpleHeuristicsPlayer mix, then calibrates
    state_win_prob and action_scores to symbolic/models/ppo_calibration.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import socket
import sys
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces
from poke_env.battle import Battle, Move, Pokemon
from poke_env.battle.field import Field
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.status import Status
from poke_env.battle.weather import Weather
from poke_env.data import GenData, to_id_str
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import (
    MaxBasePowerPlayer,
    Player,
    RandomPlayer,
    SimpleHeuristicsPlayer,
)
from poke_env.stats import compute_raw_stats
from poke_env.teambuilder import TeambuilderPokemon
from poke_engine import (
    Move as PEMove,
    Pokemon as PEPokemon,
    PokemonIndex,
    Side as PESide,
    SideConditions as PESideConditions,
    State as PEState,
    Terrain as PETerrain,
    Weather as PEWeather,
    generate_instructions,
    monte_carlo_tree_search,
)
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rl_evaluator import (
    ACTION_DIM,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_STATS_PATH,
    GEN,
    MaskedActorCriticPolicy,
    PPOActionEvaluator,
    RandbatsFeatureExtractor,
    _logit,
    _sigmoid,
)

logger = logging.getLogger(__name__)

SRC_DIR = Path(__file__).resolve().parent
SYMBOLIC_DIR = SRC_DIR.parent
DEFAULT_SETS_PATH = SYMBOLIC_DIR / "data" / "gen9_sets.json"
DEFAULT_METRICS_PATH = SYMBOLIC_DIR / "models" / "training_metrics.json"

_DATA = GenData.from_gen(GEN)
_POKEDEX = _DATA.pokedex

_PE_STATUS_TO_PENV = {
    "burn": Status.BRN,
    "poison": Status.PSN,
    "toxic": Status.TOX,
    "paralyze": Status.PAR,
    "sleep": Status.SLP,
    "freeze": Status.FRZ,
}
_PE_WEATHER_TO_PENV = {
    "sun": Weather.SUNNYDAY,
    "harshsun": Weather.DESOLATELAND,
    "rain": Weather.RAINDANCE,
    "heavyrain": Weather.PRIMORDIALSEA,
    "sand": Weather.SANDSTORM,
    "snow": Weather.SNOWSCAPE,
    "hail": Weather.HAIL,
}
_PE_TERRAIN_TO_PENV = {
    "electricterrain": Field.ELECTRIC_TERRAIN,
    "grassyterrain": Field.GRASSY_TERRAIN,
    "mistyterrain": Field.MISTY_TERRAIN,
    "psychicterrain": Field.PSYCHIC_TERRAIN,
}


def _showdown_server_reachable(host: str = "127.0.0.1", port: int = 8000, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Live poke-env SinglesEnv + SingleAgentWrapper (for local Showdown server)
# ---------------------------------------------------------------------------

class _RandbatsSinglesEnv(SinglesEnv):
    """poke-env SinglesEnv using RandbatsFeatureExtractor as observation."""

    def __init__(self, extractor: RandbatsFeatureExtractor, **kwargs: Any) -> None:
        self.extractor = extractor
        super().__init__(battle_format="gen9randombattle", **kwargs)
        self.observation_spaces = {
            agent: spaces.Box(
                low=-1.5, high=1.5, shape=(extractor.obs_dim,), dtype=np.float32
            )
            for agent in self.possible_agents
        }

    def embed_battle(self, battle: Battle) -> np.ndarray:
        return self.extractor.extract(battle)

    def calc_reward(self, battle: Battle) -> float:
        return float(
            self.reward_computing_helper(
                battle, fainted_value=0.05, hp_value=0.05, victory_value=1.0
            )
        )


class PokeEnvRandbatsWrapper(gym.Env):
    """Gymnasium wrapper mapping the 9-action space onto poke-env's SingleAgentWrapper."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        opponent_kind: str = "mixed",
        stats_path: str | Path = DEFAULT_STATS_PATH,
    ) -> None:
        super().__init__()
        self.extractor = RandbatsFeatureExtractor(stats_path=stats_path)
        self.opponent_kind = opponent_kind
        self.observation_space = spaces.Box(
            low=-1.5, high=1.5, shape=(self.extractor.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(ACTION_DIM)

        self._singles = _RandbatsSinglesEnv(extractor=self.extractor, strict=False)
        self._random_opp = RandomPlayer(battle_format="gen9randombattle", start_listening=False)
        self._maxbp_opp = MaxBasePowerPlayer(battle_format="gen9randombattle", start_listening=False)
        self._heur_opp = SimpleHeuristicsPlayer(battle_format="gen9randombattle", start_listening=False)
        self._current_opp: Player = self._maxbp_opp
        self._wrapped = SingleAgentWrapper(self._singles, self._current_opp)

    def set_opponent_kind(self, kind: str) -> None:
        self.opponent_kind = kind

    def _pick_opponent(self) -> Player:
        if self.opponent_kind == "random":
            return self._random_opp
        if self.opponent_kind == "max_power":
            return self._maxbp_opp
        if self.opponent_kind == "simple_heuristics":
            return self._heur_opp
        r = random.random()
        if r < 0.2:
            return self._random_opp
        if r < 0.65:
            return self._maxbp_opp
        return self._heur_opp

    def action_masks(self) -> np.ndarray:
        battle = self._singles.battle1
        if battle is None:
            return np.ones(ACTION_DIM, dtype=bool)
        mask, _, _ = self.extractor.get_action_mask_and_labels(battle)
        if not mask.any():
            mask[0] = True
        return mask

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        self._current_opp = self._pick_opponent()
        self._wrapped.opponent = self._current_opp
        obs, info = self._wrapped.reset(seed=seed, options=options)
        return np.asarray(obs, dtype=np.float32), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        battle = self._singles.battle1
        assert battle is not None
        mask, _, targets = self.extractor.get_action_mask_and_labels(battle)
        legal = [i for i in range(ACTION_DIM) if mask[i]]

        penalty = 0.0
        chosen_idx = int(action)
        if chosen_idx not in legal:
            penalty = -0.02
            chosen_idx = random.choice(legal) if legal else 0

        if legal and targets[chosen_idx] is not None:
            order = Player.create_order(targets[chosen_idx])
            singles_act = self._singles.order_to_action(order, battle, strict=False)
        else:
            singles_act = np.int64(-2)

        obs, reward, term, trunc, info = self._wrapped.step(singles_act)
        return np.asarray(obs, dtype=np.float32), float(reward) + penalty, bool(term), bool(trunc), info

    def close(self) -> None:
        self._wrapped.close()


# ---------------------------------------------------------------------------
# Offline poke-env Battle + poke-engine Simulator Environment
# ---------------------------------------------------------------------------

class _OfflineTeamSampler:
    """Samples valid 6-Pokemon Gen 9 Randbats teams from gen9_sets.json + gen9_stats.json."""

    def __init__(
        self,
        sets_path: Path = DEFAULT_SETS_PATH,
        stats_path: Path = DEFAULT_STATS_PATH,
    ) -> None:
        self.sets_by_species: dict[str, dict[str, Any]] = {}
        self.stats_by_species: dict[str, dict[str, Any]] = {}

        if sets_path.is_file():
            raw_sets = json.loads(sets_path.read_text(encoding="utf-8"))
            for sp, info in raw_sets.items():
                sid = to_id_str(sp)
                entry = _POKEDEX.get(sid) or {}
                types = [t.lower() for t in entry.get("types", [])] or ["normal"]
                if not info.get("sets") or sid not in _POKEDEX:
                    continue
                self.sets_by_species[sid] = {
                    "species": sid,
                    "level": int(info.get("level", 80)),
                    "types": types,
                    "sets": info["sets"],
                }

        if stats_path.is_file():
            raw_stats = json.loads(stats_path.read_text(encoding="utf-8"))
            for sp, info in raw_stats.items():
                self.stats_by_species[to_id_str(sp)] = info

        self.species_pool = sorted(self.sets_by_species.keys())

    @staticmethod
    def _weighted_pick(dist: dict[str, float], default: str) -> str:
        if not dist:
            return default
        keys = list(dist.keys())
        weights = [max(0.0, float(dist[k])) for k in keys]
        if sum(weights) <= 0:
            return random.choice(keys)
        return random.choices(keys, weights=weights, k=1)[0]

    def sample_mon(self, species_id: str) -> dict[str, Any]:
        info = self.sets_by_species[species_id]
        level = info["level"]
        chosen_set = random.choice(info["sets"])
        pool = [to_id_str(m) for m in chosen_set.get("movepool", [])]
        valid_pool: list[str] = []
        for mid in pool:
            try:
                Move(mid, gen=GEN)
                valid_pool.append(mid)
            except Exception:
                pass
        if len(valid_pool) > 4:
            moves = random.sample(valid_pool, 4)
        else:
            moves = valid_pool or ["tackle"]

        abilities = [to_id_str(a) for a in chosen_set.get("abilities", [])]
        ability = random.choice(abilities) if abilities else "pressure"
        tera_types = [t.lower() for t in chosen_set.get("teraTypes", [])]
        tera = random.choice(tera_types) if tera_types else info["types"][0]

        st_info = self.stats_by_species.get(species_id, {})
        role_info = (st_info.get("roles") or {}).get(chosen_set.get("role", ""), {})
        item_dist = role_info.get("items") or st_info.get("items") or {"Leftovers": 1.0}
        item = to_id_str(self._weighted_pick(item_dist, "leftovers"))

        evs = [85, 85, 85, 85, 85, 85]
        ivs = [31, 31, 31, 31, 31, 31]
        raw_stats = compute_raw_stats(species_id, evs, ivs, level, "serious", _DATA)
        stats_dict = dict(zip(("hp", "atk", "def", "spa", "spd", "spe"), raw_stats))

        types = list(info["types"])
        t1 = types[0]
        t2 = types[1] if len(types) > 1 else "typeless"

        return {
            "species": species_id,
            "level": level,
            "ability": ability,
            "item": item,
            "tera_type": tera,
            "moves": moves,
            "stats": stats_dict,
            "types": (t1, t2),
            "evs": evs,
            "ivs": ivs,
        }

    def sample_team(self, size: int = 6) -> list[dict[str, Any]]:
        chosen = random.sample(self.species_pool, min(size, len(self.species_pool)))
        return [self.sample_mon(sp) for sp in chosen]


def _make_pe_pokemon(mon_spec: dict[str, Any]) -> PEPokemon:
    st = mon_spec["stats"]
    pe_moves = []
    for mid in mon_spec["moves"][:4]:
        try:
            pp = int(Move(mid, gen=GEN).max_pp)
        except Exception:
            pp = 16
        pe_moves.append(PEMove(id=mid, pp=pp, disabled=False))
    while len(pe_moves) < 4:
        pe_moves.append(PEMove(id="none", pp=0, disabled=True))

    entry = _POKEDEX.get(mon_spec["species"]) or {}
    weight = float(entry.get("weightkg", 50.0) or 50.0)
    return PEPokemon(
        id=mon_spec["species"],
        level=mon_spec["level"],
        types=mon_spec["types"],
        hp=int(st["hp"]),
        maxhp=int(st["hp"]),
        ability=mon_spec["ability"],
        item=mon_spec["item"],
        attack=int(st["atk"]),
        defense=int(st["def"]),
        special_attack=int(st["spa"]),
        special_defense=int(st["spd"]),
        speed=int(st["spe"]),
        status="none",
        moves=pe_moves,
        tera_type=mon_spec["tera_type"],
        weight_kg=weight,
    )


def _make_penv_pokemon(mon_spec: dict[str, Any]) -> Pokemon:
    tb = TeambuilderPokemon(
        species=mon_spec["species"],
        item=mon_spec["item"],
        ability=mon_spec["ability"],
        moves=list(mon_spec["moves"]),
        evs=list(mon_spec["evs"]),
        ivs=list(mon_spec["ivs"]),
        level=mon_spec["level"],
        tera_type=mon_spec["tera_type"],
        nature="Serious",
    )
    mon = Pokemon(gen=GEN, teambuilder=tb)
    mon._stats = dict(mon_spec["stats"])
    mon._max_hp = int(mon_spec["stats"]["hp"])
    mon._current_hp = int(mon_spec["stats"]["hp"])
    return mon


class OfflineRandbatsEnv(gym.Env):
    """Offline Gymnasium env pairing poke-env Battle views with poke-engine transitions."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        opponent_kind: str = "mixed",
        max_turns: int = 80,
        sets_path: Path = DEFAULT_SETS_PATH,
        stats_path: Path = DEFAULT_STATS_PATH,
    ) -> None:
        super().__init__()
        self.extractor = RandbatsFeatureExtractor(stats_path=stats_path)
        self.sampler = _OfflineTeamSampler(sets_path=sets_path, stats_path=stats_path)
        self.opponent_kind = opponent_kind
        self.max_turns = max_turns

        self.observation_space = spaces.Box(
            low=-1.5, high=1.5, shape=(self.extractor.obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(ACTION_DIM)

        self._random_opp = RandomPlayer(battle_format="gen9randombattle", start_listening=False)
        self._maxbp_opp = MaxBasePowerPlayer(battle_format="gen9randombattle", start_listening=False)
        self._heur_opp = SimpleHeuristicsPlayer(battle_format="gen9randombattle", start_listening=False)
        self._current_opp: Player = self._maxbp_opp

        self.state: Optional[PEState] = None
        self.battle1: Optional[Battle] = None
        self.battle2: Optional[Battle] = None
        self._seen_by_p1: set[int] = set()
        self._seen_by_p2: set[int] = set()
        self._revealed_moves_p1: dict[int, set[str]] = {}
        self._revealed_moves_p2: dict[int, set[str]] = {}
        self._turn = 1

    def set_opponent_kind(self, kind: str) -> None:
        self.opponent_kind = kind

    def _pick_opponent(self) -> Player:
        if self.opponent_kind == "random":
            return self._random_opp
        if self.opponent_kind == "max_power":
            return self._maxbp_opp
        if self.opponent_kind == "simple_heuristics":
            return self._heur_opp
        if self.opponent_kind == "stage2":
            return self._maxbp_opp if random.random() < 0.8 else self._random_opp
        if self.opponent_kind == "stage3":
            r = random.random()
            if r < 0.55:
                return self._heur_opp
            if r < 0.85:
                return self._maxbp_opp
            return self._random_opp
        # mixed
        r = random.random()
        if r < 0.25:
            return self._random_opp
        if r < 0.65:
            return self._maxbp_opp
        return self._heur_opp

    def action_masks(self) -> np.ndarray:
        if self.battle1 is None:
            return np.ones(ACTION_DIM, dtype=bool)
        mask, _, _ = self.extractor.get_action_mask_and_labels(self.battle1)
        if not mask.any():
            mask[0] = True
        return mask

    def _build_battles(self, team1: list[dict[str, Any]], team2: list[dict[str, Any]]) -> None:
        self.battle1 = Battle("offline-1", "rl_agent", logger, gen=GEN, save_replays=False)
        self.battle1._player_role = "p1"
        for i, spec in enumerate(team1):
            mon = _make_penv_pokemon(spec)
            self.battle1._team[f"p1: {i}_{spec['species']}"] = mon

        self.battle2 = Battle("offline-1", "bot_opp", logger, gen=GEN, save_replays=False)
        self.battle2._player_role = "p2"
        for i, spec in enumerate(team2):
            mon = _make_penv_pokemon(spec)
            self.battle2._team[f"p2: {i}_{spec['species']}"] = mon

        self._seen_by_p1 = {0}
        self._seen_by_p2 = {0}
        self._revealed_moves_p1 = {i: set() for i in range(6)}
        self._revealed_moves_p2 = {i: set() for i in range(6)}

    @staticmethod
    def _sync_own_side(battle: Battle, pe_side: PESide) -> None:
        active_idx = int(pe_side.active_index)
        own_mons = list(battle.team.values())
        for i, (mon, pe_mon) in enumerate(zip(own_mons, pe_side.pokemon)):
            mon._active = (i == active_idx)
            mon._current_hp = max(0, int(pe_mon.hp))
            mon._max_hp = max(1, int(pe_mon.maxhp))
            mon._status = _PE_STATUS_TO_PENV.get(str(pe_mon.status).lower())
            if pe_mon.hp <= 0:
                mon._status = Status.FNT
            for pmv in pe_mon.moves:
                mid = to_id_str(pmv.id)
                if mid in mon.moves:
                    mon.moves[mid]._current_pp = int(pmv.pp)
            if mon._active:
                mon._boosts = {
                    "atk": int(pe_side.attack_boost),
                    "def": int(pe_side.defense_boost),
                    "spa": int(pe_side.special_attack_boost),
                    "spd": int(pe_side.special_defense_boost),
                    "spe": int(pe_side.speed_boost),
                    "accuracy": int(pe_side.accuracy_boost),
                    "evasion": int(pe_side.evasion_boost),
                }
            else:
                mon._boosts = {k: 0 for k in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")}

        active_mon = own_mons[active_idx] if active_idx < len(own_mons) else None
        active_pe = pe_side.pokemon[active_idx] if active_idx < len(pe_side.pokemon) else None

        must_switch = bool(pe_side.force_switch) or (active_pe is not None and active_pe.hp <= 0)
        battle._force_switch = must_switch
        battle._trapped = bool(pe_side.force_trapped) and not must_switch
        battle._can_tera = False

        if must_switch or active_mon is None or active_pe is None or active_pe.hp <= 0:
            battle._available_moves = []
        else:
            avail = []
            for pmv in active_pe.moves:
                mid = to_id_str(pmv.id)
                if mid != "none" and not pmv.disabled and pmv.pp > 0 and mid in active_mon.moves:
                    avail.append(active_mon.moves[mid])
            battle._available_moves = avail or [Move("struggle", gen=GEN)]

        if battle._trapped:
            battle._available_switches = []
        else:
            battle._available_switches = [
                m for i, m in enumerate(own_mons) if i != active_idx and not m.fainted
            ]

    @staticmethod
    def _sync_opp_side(
        battle: Battle,
        opp_pe_side: PESide,
        seen_indices: set[int],
        revealed_moves: dict[int, set[str]],
        opp_role: str,
    ) -> None:
        opp_active_idx = int(opp_pe_side.active_index)
        seen_indices.add(opp_active_idx)
        opp_dict: dict[str, Pokemon] = {}
        for idx in sorted(seen_indices):
            pe_mon = opp_pe_side.pokemon[idx]
            sp_id = to_id_str(pe_mon.id)
            key = f"{opp_role}: {idx}_{sp_id}"
            existing = battle._opponent_team.get(key)
            if existing is None:
                existing = Pokemon(gen=GEN, species=sp_id)
                existing._level = int(pe_mon.level)
            existing._active = (idx == opp_active_idx)
            existing._current_hp = max(0, int(pe_mon.hp))
            existing._max_hp = max(1, int(pe_mon.maxhp))
            existing._status = _PE_STATUS_TO_PENV.get(str(pe_mon.status).lower())
            if pe_mon.hp <= 0:
                existing._status = Status.FNT
            for mid in revealed_moves.get(idx, ()):
                if mid not in existing.moves:
                    try:
                        existing._moves[mid] = Move(mid, gen=GEN)
                    except Exception:
                        pass
            if existing._active:
                existing._boosts = {
                    "atk": int(opp_pe_side.attack_boost),
                    "def": int(opp_pe_side.defense_boost),
                    "spa": int(opp_pe_side.special_attack_boost),
                    "spd": int(opp_pe_side.special_defense_boost),
                    "spe": int(opp_pe_side.speed_boost),
                    "accuracy": int(opp_pe_side.accuracy_boost),
                    "evasion": int(opp_pe_side.evasion_boost),
                }
            else:
                existing._boosts = {k: 0 for k in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")}
            opp_dict[key] = existing
        battle._opponent_team = opp_dict

    @staticmethod
    def _sync_fields(battle: Battle, state: PEState, own_sc, opp_sc, turn: int) -> None:
        battle._turn = turn
        battle._weather = {}
        w = _PE_WEATHER_TO_PENV.get(str(state.weather).lower())
        if w is not None:
            battle._weather[w] = max(1, int(state.weather_turns_remaining or 1))

        battle._fields = {}
        t = _PE_TERRAIN_TO_PENV.get(str(state.terrain).lower())
        if t is not None:
            battle._fields[t] = max(1, int(state.terrain_turns_remaining or 1))
        if state.trick_room:
            battle._fields[Field.TRICK_ROOM] = max(1, int(state.trick_room_turns_remaining or 1))

        def _sc_dict(sc: PESideConditions) -> dict[SideCondition, int]:
            out: dict[SideCondition, int] = {}
            if sc.stealth_rock:
                out[SideCondition.STEALTH_ROCK] = 1
            if sc.spikes:
                out[SideCondition.SPIKES] = int(sc.spikes)
            if sc.toxic_spikes:
                out[SideCondition.TOXIC_SPIKES] = int(sc.toxic_spikes)
            if sc.sticky_web:
                out[SideCondition.STICKY_WEB] = 1
            return out

        battle._side_conditions = _sc_dict(own_sc)
        battle._opponent_side_conditions = _sc_dict(opp_sc)

    def _sync_all(self) -> None:
        assert self.state is not None and self.battle1 is not None and self.battle2 is not None
        self._sync_own_side(self.battle1, self.state.side_one)
        self._sync_opp_side(
            self.battle1, self.state.side_two, self._seen_by_p1, self._revealed_moves_p2, "p2"
        )
        self._sync_fields(
            self.battle1, self.state, self.state.side_one.side_conditions, self.state.side_two.side_conditions, self._turn
        )

        self._sync_own_side(self.battle2, self.state.side_two)
        self._sync_opp_side(
            self.battle2, self.state.side_one, self._seen_by_p2, self._revealed_moves_p1, "p1"
        )
        self._sync_fields(
            self.battle2, self.state, self.state.side_two.side_conditions, self.state.side_one.side_conditions, self._turn
        )

    @staticmethod
    def _side_hp_fraction(pe_side: PESide) -> float:
        total = sum(max(0, p.hp) / max(1, p.maxhp) for p in pe_side.pokemon)
        return total / max(1, len(pe_side.pokemon))

    @staticmethod
    def _alive_count(pe_side: PESide) -> int:
        return sum(1 for p in pe_side.pokemon if p.hp > 0)

    def _bot_choice(self) -> str:
        assert self.state is not None and self.battle2 is not None
        if self.battle1 is not None and self.battle1.force_switch and not self.battle2.force_switch:
            return "none"
        order = self._current_opp.choose_move(self.battle2)
        obj = getattr(order, "order", None)
        if isinstance(obj, Pokemon):
            return to_id_str(obj.species)
        if isinstance(obj, Move):
            return to_id_str(obj.id)
        s2_active = self.state.side_two.pokemon[int(self.state.side_two.active_index)]
        for mv in s2_active.moves:
            mid = to_id_str(mv.id)
            if mid != "none" and not mv.disabled and mv.pp > 0:
                return mid
        for p in self.state.side_two.pokemon:
            pid = to_id_str(p.id)
            if p.hp > 0 and pid != to_id_str(s2_active.id):
                return pid
        return "none"

    def _apply_pe_turn(self, c1: str, c2: str) -> None:
        assert self.state is not None
        s1_idx = int(self.state.side_one.active_index)
        s2_idx = int(self.state.side_two.active_index)

        try:
            outcomes = generate_instructions(self.state, c1, c2)
        except Exception:
            res = monte_carlo_tree_search(self.state, duration_ms=5)
            valid1 = [x.move_choice for x in res.side_one]
            valid2 = [x.move_choice for x in res.side_two]
            c1_fix = valid1[0].replace("switch ", "") if valid1 else "none"
            c2_fix = valid2[0].replace("switch ", "") if valid2 else "none"
            if c2_fix == "No Move":
                c2_fix = "none"
            if c1_fix == "No Move":
                c1_fix = "none"
            outcomes = generate_instructions(self.state, c1_fix, c2_fix)
            c1, c2 = c1_fix, c2_fix

        s1_moves = {to_id_str(m.id) for m in self.state.side_one.pokemon[s1_idx].moves}
        s2_moves = {to_id_str(m.id) for m in self.state.side_two.pokemon[s2_idx].moves}
        if c1 != "none" and c1 in s1_moves:
            self._revealed_moves_p1[s1_idx].add(c1)
        if c2 != "none" and c2 in s2_moves:
            self._revealed_moves_p2[s2_idx].add(c2)

        weights = [max(0.0, float(o.percentage)) for o in outcomes]
        chosen = random.choices(outcomes, weights=weights, k=1)[0] if sum(weights) > 0 else outcomes[0]
        self.state = self.state.apply_instructions(chosen)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)

        self._current_opp = self._pick_opponent()

        team1 = self.sampler.sample_team(6)
        team2 = self.sampler.sample_team(6)
        pe_s1 = PESide(pokemon=[_make_pe_pokemon(m) for m in team1], active_index=PokemonIndex.P0)
        pe_s2 = PESide(pokemon=[_make_pe_pokemon(m) for m in team2], active_index=PokemonIndex.P0)
        self.state = PEState(side_one=pe_s1, side_two=pe_s2, weather=PEWeather.NONE, terrain=PETerrain.NONE)
        self._turn = 1
        self._build_battles(team1, team2)
        self._sync_all()
        assert self.battle1 is not None
        return self.extractor.extract(self.battle1), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.state is not None and self.battle1 is not None and self.battle2 is not None

        prev_hp_diff = (
            self._side_hp_fraction(self.state.side_one) - self._side_hp_fraction(self.state.side_two)
        )
        prev_alive_diff = (
            self._alive_count(self.state.side_one) - self._alive_count(self.state.side_two)
        ) / 6.0

        mask, labels, _ = self.extractor.get_action_mask_and_labels(self.battle1)
        legal = [i for i in range(ACTION_DIM) if mask[i] and labels[i] is not None]
        penalty = 0.0
        idx = int(action)
        if idx not in legal:
            penalty = -0.02
            idx = random.choice(legal) if legal else 0

        if legal and labels[idx] is not None:
            lbl = labels[idx]
            c1 = lbl[7:] if lbl.startswith("switch ") else lbl
        else:
            c1 = "none"

        was_force_switch = bool(self.battle1.force_switch)
        c2 = self._bot_choice()
        self._apply_pe_turn(c1, c2)
        if not was_force_switch:
            self._turn += 1
        self._sync_all()

        guard = 0
        while (
            self._alive_count(self.state.side_one) > 0
            and self._alive_count(self.state.side_two) > 0
            and self.battle2.force_switch
            and not self.battle1.force_switch
            and guard < 6
        ):
            guard += 1
            c2_sw = self._bot_choice()
            self._apply_pe_turn("none", c2_sw)
            self._sync_all()

        s1_alive = self._alive_count(self.state.side_one)
        s2_alive = self._alive_count(self.state.side_two)
        terminated = (s1_alive == 0) or (s2_alive == 0)
        truncated = (not terminated) and (self._turn > self.max_turns)

        new_hp_diff = (
            self._side_hp_fraction(self.state.side_one) - self._side_hp_fraction(self.state.side_two)
        )
        new_alive_diff = (s1_alive - s2_alive) / 6.0
        shaping = 0.35 * (new_hp_diff - prev_hp_diff) + 0.15 * (new_alive_diff - prev_alive_diff)

        if terminated:
            if s2_alive == 0 and s1_alive > 0:
                reward = 1.0 + shaping
            elif s1_alive == 0 and s2_alive > 0:
                reward = -1.0 + shaping
            else:
                reward = 0.0
        elif truncated:
            reward = float(np.clip(new_hp_diff, -0.5, 0.5))
        else:
            reward = shaping

        obs = self.extractor.extract(self.battle1)
        info = {"turn": self._turn, "s1_alive": s1_alive, "s2_alive": s2_alive}
        return obs, float(reward + penalty), terminated, truncated, info


# ---------------------------------------------------------------------------
# Vectorized environment helpers, evaluation & calibration
# ---------------------------------------------------------------------------

def _make_offline_thunk(opponent: str, stats_path: Path, sets_path: Path, seed: int, rank: int):
    def _init() -> gym.Env:
        random.seed(seed + rank)
        env = OfflineRandbatsEnv(opponent_kind=opponent, sets_path=sets_path, stats_path=stats_path)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _init


def make_vec_env(
    mode: str, opponent: str, stats_path: Path, sets_path: Path, n_envs: int, seed: int
):
    resolved = mode
    if mode == "auto":
        resolved = "live" if _showdown_server_reachable() else "offline"

    if resolved == "live":
        logger.info("Using live poke-env SinglesEnv against %s opponent.", opponent)
        return DummyVecEnv([lambda: Monitor(PokeEnvRandbatsWrapper(opponent_kind=opponent, stats_path=stats_path))])

    logger.info("Using offline poke-env + poke-engine RandbatsEnv (n_envs=%d, opponent=%s).", n_envs, opponent)
    thunks = [_make_offline_thunk(opponent, stats_path, sets_path, seed, i) for i in range(n_envs)]
    if n_envs > 1:
        return SubprocVecEnv(thunks, start_method="spawn")
    return DummyVecEnv(thunks)


def evaluate_policy(
    model: PPO,
    opponent_kind: str,
    sets_path: Path,
    stats_path: Path,
    episodes: int = 30,
    seed_offset: int = 1000,
) -> dict[str, float]:
    """Run deterministic masked evaluation episodes against a specified bot."""
    env = OfflineRandbatsEnv(opponent_kind=opponent_kind, sets_path=sets_path, stats_path=stats_path)
    wins = 0
    losses = 0
    draws = 0
    total_rew = 0.0
    total_len = 0

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        done = False
        ep_rew = 0.0
        steps = 0
        last_info: dict[str, Any] = {}
        while not done:
            obs_t, _ = model.policy.obs_to_tensor(obs)
            with torch.no_grad():
                logits = model.policy.get_distribution(obs_t).distribution.logits.squeeze(0).cpu().numpy()
            mask = env.action_masks()
            logits = np.where(mask, logits, -1e9)
            action = int(np.argmax(logits))
            obs, rew, term, trunc, info = env.step(action)
            ep_rew += float(rew)
            steps += 1
            last_info = info
            done = term or trunc

        total_rew += ep_rew
        total_len += steps
        s1_a = last_info.get("s1_alive", 0)
        s2_a = last_info.get("s2_alive", 0)
        if s2_a == 0 and s1_a > 0:
            wins += 1
        elif s1_a == 0 and s2_a > 0:
            losses += 1
        else:
            # Truncated or double-KO tiebreaker by alive count / reward
            if ep_rew > 0.25:
                wins += 1
            elif ep_rew < -0.25:
                losses += 1
            else:
                draws += 1

    env.close()
    return {
        "episodes": episodes,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": round(wins / max(1, episodes), 4),
        "mean_reward": round(total_rew / max(1, episodes), 4),
        "mean_length": round(total_len / max(1, episodes), 2),
    }


def calibrate_model(
    model: PPO,
    model_path: Path,
    sets_path: Path,
    stats_path: Path,
    cal_path: Path,
    episodes: int = 45,
) -> dict[str, Any]:
    """Fit logistic calibration on critic V(s) -> win_prob and tune advantage_scale vs MCTS."""
    values: list[float] = []
    outcomes: list[float] = []

    for opp_kind, n_ep, seed_base in (
        ("random", episodes // 3, 5000),
        ("max_power", episodes // 3, 6000),
        ("simple_heuristics", episodes - 2 * (episodes // 3), 7000),
    ):
        env = OfflineRandbatsEnv(opponent_kind=opp_kind, sets_path=sets_path, stats_path=stats_path)
        for ep in range(n_ep):
            obs, _ = env.reset(seed=seed_base + ep)
            ep_vals: list[float] = []
            done = False
            last_info: dict[str, Any] = {}
            while not done:
                obs_t, _ = model.policy.obs_to_tensor(obs)
                with torch.no_grad():
                    dist = model.policy.get_distribution(obs_t)
                    logits = dist.distribution.logits.squeeze(0).cpu().numpy()
                    val = float(model.policy.predict_values(obs_t).squeeze().cpu().item())
                ep_vals.append(val)
                mask = env.action_masks()
                action = int(np.argmax(np.where(mask, logits, -1e9)))
                obs, _, term, trunc, info = env.step(action)
                last_info = info
                done = term or trunc

            s1_a = last_info.get("s1_alive", 0)
            s2_a = last_info.get("s2_alive", 0)
            if s2_a == 0 and s1_a > 0:
                y = 1.0
            elif s1_a == 0 and s2_a > 0:
                y = 0.0
            else:
                y = 0.5
            if y in (0.0, 1.0):
                values.extend(ep_vals)
                outcomes.extend([y] * len(ep_vals))
        env.close()

    # Fit value_scale * V(s) + value_bias via BCEWithLogitsLoss
    v_t = torch.tensor(values, dtype=torch.float32)
    y_t = torch.tensor(outcomes, dtype=torch.float32)

    with torch.no_grad():
        raw_probs = torch.sigmoid(2.0 * v_t)
        brier_before = float(torch.mean((raw_probs - y_t) ** 2).item())

    # Fit symmetric value_scale (value_bias=0.0 so even positions stay ~0.50)
    scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
    opt = torch.optim.Adam([scale], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(scale * v_t, y_t)
        loss.backward()
        opt.step()

    val_scale = float(max(1.2, min(3.0, scale.item())))
    val_bias = 0.0
    with torch.no_grad():
        cal_probs = torch.sigmoid(val_scale * v_t + val_bias)
        brier_after = float(torch.mean((cal_probs - y_t) ** 2).item())

    # Tune advantage_scale so PPO action win-prob gaps align with MCTS value gaps on game1
    adv_scale = 0.5
    mcts_gap_mse = None
    game1_html = SYMBOLIC_DIR / "examples" / "game1.html"
    game1_team = SYMBOLIC_DIR / "examples" / "game1_p1_team.txt"
    if game1_html.is_file() and game1_team.is_file():
        try:
            from decisions import iter_decisions
            from evaluate import evaluate as mcts_evaluate
            from laplace.agent.poke_engine_adapter import build_state
            from loader import load_battle

            r = load_battle(str(game1_html), str(game1_team))
            ev = PPOActionEvaluator(
                model_path=model_path,
                stats_path=stats_path,
                value_scale=val_scale,
                value_bias=val_bias,
                advantage_scale=1.0,
            )
            samples: list[tuple[float, float, float]] = []  # (base_logit, logit_gap, mcts_gap)
            for d in iter_decisions(r.battle, r.lines, r.player, kinds=("turn",)):
                if d.engine_action is None:
                    continue
                # Compare PPO legal logit gaps vs MCTS value gaps (fast 80ms x 2 worlds)
                states = [build_state(d.battle, **d.build_kwargs) for _ in range(2)]
                m_scores = mcts_evaluate(states, ms=80)
                m_best = max(v["value"] for v in m_scores.values()) if m_scores else 0.5

                obs, mask, labels, _ = ev.extractor.extract_with_mask(d.battle)
                legal_idx = [i for i in range(ACTION_DIM) if mask[i] and labels[i] is not None]
                if not legal_idx:
                    continue
                obs_t, _ = model.policy.obs_to_tensor(obs)
                with torch.no_grad():
                    logits = model.policy.get_distribution(obs_t).distribution.logits.squeeze(0).cpu().numpy()
                    val = float(model.policy.predict_values(obs_t).squeeze().cpu().item())
                win_p = _sigmoid(val_scale * val + val_bias)
                base_l = _logit(win_p)
                max_l = max(float(logits[i]) for i in legal_idx)
                for i in legal_idx:
                    lbl = labels[i]
                    if lbl in m_scores:
                        m_gap = max(0.0, m_best - float(m_scores[lbl]["value"]))
                        l_gap = float(logits[i]) - max_l
                        samples.append((base_l, l_gap, m_gap))

            if samples:
                best_alpha = 0.5
                best_mse = float("inf")
                for cand in np.linspace(0.15, 1.0, 35):
                    errs = []
                    for base_l, l_gap, m_gap in samples:
                        p_best = _sigmoid(base_l)
                        p_act = _sigmoid(base_l + float(cand) * l_gap)
                        p_gap = max(0.0, p_best - p_act)
                        errs.append((p_gap - m_gap) ** 2)
                    mse = float(np.mean(errs))
                    if mse < best_mse:
                        best_mse = mse
                        best_alpha = float(cand)
                adv_scale = round(best_alpha, 4)
                mcts_gap_mse = round(best_mse, 5)
        except Exception as exc:
            logger.warning("Skipping MCTS advantage calibration (%s)", exc)

    cal_data = {
        "value_scale": round(val_scale, 4),
        "value_bias": round(val_bias, 4),
        "advantage_scale": round(adv_scale, 4),
        "brier_before": round(brier_before, 4),
        "brier_after": round(brier_after, 4),
        "mcts_gap_mse": mcts_gap_mse,
        "calibration_samples": len(values),
    }
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    cal_path.write_text(json.dumps(cal_data, indent=2) + "\n", encoding="utf-8")
    return cal_data


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PPO action evaluator for Gen 9 Random Battles.")
    ap.add_argument("--mode", choices=["auto", "live", "offline"], default="auto")
    ap.add_argument(
        "--opponent",
        choices=["curriculum", "random", "max_power", "simple_heuristics", "mixed"],
        default="curriculum",
    )
    ap.add_argument("--timesteps", type=int, default=200000, help="total PPO training timesteps")
    ap.add_argument("--n-envs", type=int, default=4, help="parallel rollout environments (offline mode)")
    ap.add_argument("--n-steps", type=int, default=1024, help="PPO rollout steps per env")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-episodes", type=int, default=30)
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--output", default=str(DEFAULT_MODEL_PATH), help="output .zip checkpoint path")
    ap.add_argument("--calibration-out", default=str(DEFAULT_CALIBRATION_PATH))
    ap.add_argument("--metrics-out", default=str(DEFAULT_METRICS_PATH))
    ap.add_argument("--stats", default=str(DEFAULT_STATS_PATH))
    ap.add_argument("--sets", default=str(DEFAULT_SETS_PATH))
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path = Path(args.stats)
    sets_path = Path(args.sets)

    resolved_mode = (
        "live" if (args.mode == "live" or (args.mode == "auto" and _showdown_server_reachable())) else "offline"
    )
    n_envs = 1 if resolved_mode == "live" else max(1, args.n_envs)

    if args.opponent == "curriculum" and resolved_mode == "offline":
        s1 = max(1024, int(round(args.timesteps * 0.25)))
        s2 = max(1024, int(round(args.timesteps * 0.40)))
        s3 = max(1024, args.timesteps - s1 - s2)
        stages = [("random", s1), ("stage2", s2), ("stage3", s3)]
    else:
        opp_kind = "mixed" if args.opponent == "curriculum" else args.opponent
        stages = [(opp_kind, args.timesteps)]

    vec_env = make_vec_env(resolved_mode, stages[0][0], stats_path, sets_path, n_envs, args.seed)
    model: Optional[PPO] = None
    try:
        n_steps = min(args.n_steps, max(64, stages[0][1] // n_envs))
        batch_size = min(args.batch_size, n_steps * n_envs)
        policy_cls = MaskedActorCriticPolicy if MaskedActorCriticPolicy is not None else "MlpPolicy"
        model = PPO(
            policy_cls,
            vec_env,
            learning_rate=args.lr,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            ent_coef=0.01,
            vf_coef=0.5,
            policy_kwargs={"net_arch": dict(pi=[256, 256], vf=[256, 256])},
            seed=args.seed,
            device="cpu",
            verbose=1,
        )

        for idx_stage, (stage_opp, stage_steps) in enumerate(stages):
            logger.info(
                "Curriculum stage %d/%d: opponent=%s, timesteps=%d",
                idx_stage + 1, len(stages), stage_opp, stage_steps,
            )
            vec_env.env_method("set_opponent_kind", stage_opp)
            model.learn(total_timesteps=stage_steps, reset_num_timesteps=(idx_stage == 0))

        model.save(str(out_path))
        logger.info("Saved PPO checkpoint to %s", out_path)
    finally:
        vec_env.close()

    assert model is not None
    metrics: dict[str, Any] = {
        "total_timesteps": sum(s for _, s in stages),
        "stages": [{"opponent": o, "timesteps": s} for o, s in stages],
        "evaluations": {},
    }

    if args.eval_episodes > 0:
        for bot in ("random", "max_power", "simple_heuristics"):
            res = evaluate_policy(model, bot, sets_path, stats_path, episodes=args.eval_episodes)
            metrics["evaluations"][bot] = res
            logger.info(
                "Eval vs %-18s (%d eps): win_rate=%.1f%% (%dW-%dL-%dD), mean_reward=%.3f",
                bot, args.eval_episodes, 100.0 * res["win_rate"],
                res["wins"], res["losses"], res["draws"], res["mean_reward"],
            )

    if args.calibrate:
        cal_data = calibrate_model(
            model, out_path, sets_path, stats_path, Path(args.calibration_out)
        )
        metrics["calibration"] = cal_data
        logger.info("Saved calibration to %s: %s", args.calibration_out, cal_data)

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved training metrics to %s", metrics_path)


if __name__ == "__main__":
    main()
