#!/usr/bin/env python3
"""Offline Gen 9 Random Battles Gymnasium environment.

Used by train_ppo.py when no local Pokemon Showdown server is running on
localhost:8000. Samples valid 6-Pokemon teams from gen9_sets.json and
gen9_stats.json, steps turns through poke-engine, and keeps poke-env Battle
views synchronized for both the RL agent and poke-env baseline bots
(RandomPlayer, MaxBasePowerPlayer, SimpleHeuristicsPlayer).
"""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from poke_env.battle import Battle, Move, Pokemon
from poke_env.battle.field import Field
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.status import Status
from poke_env.battle.weather import Weather
from poke_env.data import GenData, to_id_str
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

from rl_evaluator import (
    ACTION_DIM,
    DEFAULT_STATS_PATH,
    GEN,
    RandbatsFeatureExtractor,
)

logger = logging.getLogger(__name__)

SYMBOLIC_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SETS_PATH = SYMBOLIC_DIR / "data" / "gen9_sets.json"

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


class _OfflineTeamSampler:
    """Samples 6-Pokemon Gen 9 Randbats teams from gen9_sets.json + gen9_stats.json."""

    def __init__(
        self,
        sets_path: Path = DEFAULT_SETS_PATH,
        stats_path: Path = DEFAULT_STATS_PATH,
    ) -> None:
        self.sets_by_species: dict[str, dict[str, Any]] = {}
        self.stats_by_species: dict[str, dict[str, Any]] = {}

        if sets_path.is_file():
            for sp, info in json.loads(sets_path.read_text(encoding="utf-8")).items():
                sid = to_id_str(sp)
                entry = _POKEDEX.get(sid) or {}
                if info.get("sets") and sid in _POKEDEX:
                    self.sets_by_species[sid] = {
                        "species": sid,
                        "level": int(info.get("level", 80)),
                        "types": [t.lower() for t in entry.get("types", [])] or ["normal"],
                        "sets": info["sets"],
                    }

        if stats_path.is_file():
            for sp, info in json.loads(stats_path.read_text(encoding="utf-8")).items():
                self.stats_by_species[to_id_str(sp)] = info

        self.species_pool = sorted(self.sets_by_species.keys())

    @staticmethod
    def _weighted_pick(dist: dict[str, float], default: str) -> str:
        if not dist:
            return default
        keys = list(dist.keys())
        weights = [max(0.0, float(dist[k])) for k in keys]
        return random.choices(keys, weights=weights, k=1)[0] if sum(weights) > 0 else random.choice(keys)

    def sample_mon(self, species_id: str) -> dict[str, Any]:
        info = self.sets_by_species[species_id]
        level = info["level"]
        chosen_set = random.choice(info["sets"])

        valid_pool = []
        for raw_m in chosen_set.get("movepool", []):
            mid = to_id_str(raw_m)
            try:
                Move(mid, gen=GEN)
                valid_pool.append(mid)
            except Exception:
                pass
        moves = random.sample(valid_pool, 4) if len(valid_pool) > 4 else (valid_pool or ["tackle"])

        abilities = [to_id_str(a) for a in chosen_set.get("abilities", [])]
        ability = random.choice(abilities) if abilities else "pressure"
        tera_types = [t.lower() for t in chosen_set.get("teraTypes", [])]
        tera = random.choice(tera_types) if tera_types else info["types"][0]

        st_info = self.stats_by_species.get(species_id, {})
        role_info = (st_info.get("roles") or {}).get(chosen_set.get("role", ""), {})
        item_dist = role_info.get("items") or st_info.get("items") or {"Leftovers": 1.0}
        item = to_id_str(self._weighted_pick(item_dist, "leftovers"))

        evs = [85] * 6
        ivs = [31] * 6
        raw_stats = compute_raw_stats(species_id, evs, ivs, level, "serious", _DATA)
        stats_dict = dict(zip(("hp", "atk", "def", "spa", "spd", "spe"), raw_stats))
        types = info["types"]
        return {
            "species": species_id,
            "level": level,
            "ability": ability,
            "item": item,
            "tera_type": tera,
            "moves": moves,
            "stats": stats_dict,
            "types": (types[0], types[1] if len(types) > 1 else "typeless"),
            "evs": evs,
            "ivs": ivs,
        }

    def sample_team(self, size: int = 6) -> list[dict[str, Any]]:
        chosen = random.sample(self.species_pool, min(size, len(self.species_pool)))
        return [self.sample_mon(sp) for sp in chosen]


def _make_pe_pokemon(spec: dict[str, Any]) -> PEPokemon:
    st = spec["stats"]
    pe_moves = []
    for mid in spec["moves"][:4]:
        try:
            pp = int(Move(mid, gen=GEN).max_pp)
        except Exception:
            pp = 16
        pe_moves.append(PEMove(id=mid, pp=pp, disabled=False))
    while len(pe_moves) < 4:
        pe_moves.append(PEMove(id="none", pp=0, disabled=True))

    weight = float((_POKEDEX.get(spec["species"]) or {}).get("weightkg", 50.0) or 50.0)
    return PEPokemon(
        id=spec["species"],
        level=spec["level"],
        types=spec["types"],
        hp=int(st["hp"]),
        maxhp=int(st["hp"]),
        ability=spec["ability"],
        item=spec["item"],
        attack=int(st["atk"]),
        defense=int(st["def"]),
        special_attack=int(st["spa"]),
        special_defense=int(st["spd"]),
        speed=int(st["spe"]),
        status="none",
        moves=pe_moves,
        tera_type=spec["tera_type"],
        weight_kg=weight,
    )


def _make_penv_pokemon(spec: dict[str, Any]) -> Pokemon:
    tb = TeambuilderPokemon(
        species=spec["species"],
        item=spec["item"],
        ability=spec["ability"],
        moves=list(spec["moves"]),
        evs=list(spec["evs"]),
        ivs=list(spec["ivs"]),
        level=spec["level"],
        tera_type=spec["tera_type"],
        nature="Serious",
    )
    mon = Pokemon(gen=GEN, teambuilder=tb)
    mon._stats = dict(spec["stats"])
    mon._max_hp = int(spec["stats"]["hp"])
    mon._current_hp = int(spec["stats"]["hp"])
    return mon


def _boosts_dict(pe_side: Optional[PESide]) -> dict[str, int]:
    if pe_side is None:
        return {k: 0 for k in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")}
    return {
        "atk": int(pe_side.attack_boost),
        "def": int(pe_side.defense_boost),
        "spa": int(pe_side.special_attack_boost),
        "spd": int(pe_side.special_defense_boost),
        "spe": int(pe_side.speed_boost),
        "accuracy": int(pe_side.accuracy_boost),
        "evasion": int(pe_side.evasion_boost),
    }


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
        r = random.random()
        if self.opponent_kind == "stage3":
            if r < 0.55:
                return self._heur_opp
            return self._maxbp_opp if r < 0.85 else self._random_opp
        if r < 0.25:
            return self._random_opp
        return self._maxbp_opp if r < 0.65 else self._heur_opp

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
            self.battle1._team[f"p1: {i}_{spec['species']}"] = _make_penv_pokemon(spec)

        self.battle2 = Battle("offline-1", "bot_opp", logger, gen=GEN, save_replays=False)
        self.battle2._player_role = "p2"
        for i, spec in enumerate(team2):
            self.battle2._team[f"p2: {i}_{spec['species']}"] = _make_penv_pokemon(spec)

        self._seen_by_p1 = {0}
        self._seen_by_p2 = {0}
        self._revealed_moves_p1 = {i: set() for i in range(6)}
        self._revealed_moves_p2 = {i: set() for i in range(6)}

    @staticmethod
    def _sync_own_side(battle: Battle, pe_side: PESide) -> None:
        active_idx = int(pe_side.active_index)
        own_mons = list(battle.team.values())
        for i, (mon, pe_mon) in enumerate(zip(own_mons, pe_side.pokemon)):
            mon._active = i == active_idx
            mon._current_hp = max(0, int(pe_mon.hp))
            mon._max_hp = max(1, int(pe_mon.maxhp))
            mon._status = Status.FNT if pe_mon.hp <= 0 else _PE_STATUS_TO_PENV.get(str(pe_mon.status).lower())
            for pmv in pe_mon.moves:
                mid = to_id_str(pmv.id)
                if mid in mon.moves:
                    mon.moves[mid]._current_pp = int(pmv.pp)
            mon._boosts = _boosts_dict(pe_side if mon._active else None)

        active_mon = own_mons[active_idx] if active_idx < len(own_mons) else None
        active_pe = pe_side.pokemon[active_idx] if active_idx < len(pe_side.pokemon) else None
        must_switch = bool(pe_side.force_switch) or (active_pe is not None and active_pe.hp <= 0)
        battle._force_switch = must_switch
        battle._trapped = bool(pe_side.force_trapped) and not must_switch
        battle._can_tera = False

        if must_switch or active_mon is None or active_pe is None or active_pe.hp <= 0:
            battle._available_moves = []
        else:
            avail = [
                active_mon.moves[to_id_str(pmv.id)]
                for pmv in active_pe.moves
                if to_id_str(pmv.id) != "none"
                and not pmv.disabled
                and pmv.pp > 0
                and to_id_str(pmv.id) in active_mon.moves
            ]
            battle._available_moves = avail or [Move("struggle", gen=GEN)]

        battle._available_switches = (
            [] if battle._trapped else [m for i, m in enumerate(own_mons) if i != active_idx and not m.fainted]
        )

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
            mon = battle._opponent_team.get(key)
            if mon is None:
                mon = Pokemon(gen=GEN, species=sp_id)
                mon._level = int(pe_mon.level)
            mon._active = idx == opp_active_idx
            mon._current_hp = max(0, int(pe_mon.hp))
            mon._max_hp = max(1, int(pe_mon.maxhp))
            mon._status = Status.FNT if pe_mon.hp <= 0 else _PE_STATUS_TO_PENV.get(str(pe_mon.status).lower())
            for mid in revealed_moves.get(idx, ()):
                if mid not in mon.moves:
                    try:
                        mon._moves[mid] = Move(mid, gen=GEN)
                    except Exception:
                        pass
            mon._boosts = _boosts_dict(opp_pe_side if mon._active else None)
            opp_dict[key] = mon
        battle._opponent_team = opp_dict

    @staticmethod
    def _sync_fields(battle: Battle, state: PEState, own_sc: PESideConditions, opp_sc: PESideConditions, turn: int) -> None:
        battle._turn = turn
        w = _PE_WEATHER_TO_PENV.get(str(state.weather).lower())
        battle._weather = {w: max(1, int(state.weather_turns_remaining or 1))} if w is not None else {}

        t = _PE_TERRAIN_TO_PENV.get(str(state.terrain).lower())
        battle._fields = {t: max(1, int(state.terrain_turns_remaining or 1))} if t is not None else {}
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
        self._sync_opp_side(self.battle1, self.state.side_two, self._seen_by_p1, self._revealed_moves_p2, "p2")
        self._sync_fields(self.battle1, self.state, self.state.side_one.side_conditions, self.state.side_two.side_conditions, self._turn)

        self._sync_own_side(self.battle2, self.state.side_two)
        self._sync_opp_side(self.battle2, self.state.side_one, self._seen_by_p2, self._revealed_moves_p1, "p1")
        self._sync_fields(self.battle2, self.state, self.state.side_two.side_conditions, self.state.side_one.side_conditions, self._turn)

    @staticmethod
    def _side_hp_fraction(pe_side: PESide) -> float:
        return sum(max(0, p.hp) / max(1, p.maxhp) for p in pe_side.pokemon) / max(1, len(pe_side.pokemon))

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
            if p.hp > 0 and to_id_str(p.id) != to_id_str(s2_active.id):
                return to_id_str(p.id)
        return "none"

    def _apply_pe_turn(self, c1: str, c2: str) -> None:
        assert self.state is not None
        s1_idx = int(self.state.side_one.active_index)
        s2_idx = int(self.state.side_two.active_index)
        try:
            outcomes = generate_instructions(self.state, c1, c2)
        except Exception:
            res = monte_carlo_tree_search(self.state, duration_ms=5)
            c1_fix = res.side_one[0].move_choice.replace("switch ", "") if res.side_one else "none"
            c2_fix = res.side_two[0].move_choice.replace("switch ", "") if res.side_two else "none"
            c1 = "none" if c1_fix == "No Move" else c1_fix
            c2 = "none" if c2_fix == "No Move" else c2_fix
            outcomes = generate_instructions(self.state, c1, c2)

        if c1 != "none" and c1 in {to_id_str(m.id) for m in self.state.side_one.pokemon[s1_idx].moves}:
            self._revealed_moves_p1[s1_idx].add(c1)
        if c2 != "none" and c2 in {to_id_str(m.id) for m in self.state.side_two.pokemon[s2_idx].moves}:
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
        team1, team2 = self.sampler.sample_team(6), self.sampler.sample_team(6)
        self.state = PEState(
            side_one=PESide(pokemon=[_make_pe_pokemon(m) for m in team1], active_index=PokemonIndex.P0),
            side_two=PESide(pokemon=[_make_pe_pokemon(m) for m in team2], active_index=PokemonIndex.P0),
            weather=PEWeather.NONE,
            terrain=PETerrain.NONE,
        )
        self._turn = 1
        self._build_battles(team1, team2)
        self._sync_all()
        assert self.battle1 is not None
        return self.extractor.extract(self.battle1), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self.state is not None and self.battle1 is not None and self.battle2 is not None
        prev_hp = self._side_hp_fraction(self.state.side_one) - self._side_hp_fraction(self.state.side_two)
        prev_alive = (self._alive_count(self.state.side_one) - self._alive_count(self.state.side_two)) / 6.0

        mask, labels, _ = self.extractor.get_action_mask_and_labels(self.battle1)
        legal = [i for i in range(ACTION_DIM) if mask[i] and labels[i] is not None]
        idx = int(action)
        penalty = 0.0
        if idx not in legal:
            penalty = -0.02
            idx = random.choice(legal) if legal else 0

        lbl = labels[idx] if legal else None
        c1 = (lbl[7:] if lbl.startswith("switch ") else lbl) if lbl else "none"

        was_force_switch = bool(self.battle1.force_switch)
        self._apply_pe_turn(c1, self._bot_choice())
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
            self._apply_pe_turn("none", self._bot_choice())
            self._sync_all()

        s1_alive = self._alive_count(self.state.side_one)
        s2_alive = self._alive_count(self.state.side_two)
        terminated = (s1_alive == 0) or (s2_alive == 0)
        truncated = (not terminated) and (self._turn > self.max_turns)

        new_hp = self._side_hp_fraction(self.state.side_one) - self._side_hp_fraction(self.state.side_two)
        new_alive = (s1_alive - s2_alive) / 6.0
        shaping = 0.35 * (new_hp - prev_hp) + 0.15 * (new_alive - prev_alive)

        if terminated:
            reward = (1.0 if s2_alive == 0 and s1_alive > 0 else (-1.0 if s1_alive == 0 and s2_alive > 0 else 0.0)) + shaping
        elif truncated:
            reward = float(np.clip(new_hp, -0.5, 0.5))
        else:
            reward = shaping

        return (
            self.extractor.extract(self.battle1),
            float(reward + penalty),
            terminated,
            truncated,
            {"turn": self._turn, "s1_alive": s1_alive, "s2_alive": s2_alive},
        )
