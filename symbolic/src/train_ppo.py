#!/usr/bin/env python3
"""Train and calibrate a stable-baselines3 PPO agent for Gen 9 Random Battles.

Uses RandbatsFeatureExtractor (216-d normalized float32 vector),
MaskedActorCriticPolicy (illegal-action masking inside the policy), and the
9-action space (4 moves + 5 bench switches) from rl_evaluator.py.

Execution modes:
  - live (--mode live, or auto when localhost:8000 is reachable): uses poke-env's
    SinglesEnv + SingleAgentWrapper against RandomPlayer / MaxBasePowerPlayer /
    SimpleHeuristicsPlayer.
  - offline (--mode offline, or auto fallback): uses OfflineRandbatsEnv from
    offline_env.py (poke-env Battle views stepped via poke-engine).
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
from poke_env.battle import Battle
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import (
    MaxBasePowerPlayer,
    Player,
    RandomPlayer,
    SimpleHeuristicsPlayer,
)
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from offline_env import DEFAULT_SETS_PATH, OfflineRandbatsEnv
from rl_evaluator import (
    ACTION_DIM,
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_STATS_PATH,
    MaskedActorCriticPolicy,
    PPOActionEvaluator,
    RandbatsFeatureExtractor,
    _logit,
    _sigmoid,
)

logger = logging.getLogger(__name__)

SYMBOLIC_DIR = Path(__file__).resolve().parent.parent
DEFAULT_METRICS_PATH = SYMBOLIC_DIR / "models" / "training_metrics.json"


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
            agent: spaces.Box(low=-1.5, high=1.5, shape=(extractor.obs_dim,), dtype=np.float32)
            for agent in self.possible_agents
        }

    def embed_battle(self, battle: Battle) -> np.ndarray:
        return self.extractor.extract(battle)

    def calc_reward(self, battle: Battle) -> float:
        return float(
            self.reward_computing_helper(battle, fainted_value=0.05, hp_value=0.05, victory_value=1.0)
        )


class PokeEnvRandbatsWrapper(gym.Env):
    """Gymnasium wrapper mapping the 9-action space onto poke-env's SingleAgentWrapper."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, opponent_kind: str = "mixed", stats_path: str | Path = DEFAULT_STATS_PATH) -> None:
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
        return self._maxbp_opp if r < 0.65 else self._heur_opp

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
# Vectorized environment setup, evaluation, and calibration
# ---------------------------------------------------------------------------

def _make_offline_thunk(opponent: str, stats_path: Path, sets_path: Path, seed: int, rank: int):
    def _init() -> gym.Env:
        random.seed(seed + rank)
        env = OfflineRandbatsEnv(opponent_kind=opponent, sets_path=sets_path, stats_path=stats_path)
        env.reset(seed=seed + rank)
        return Monitor(env)
    return _init


def make_vec_env(mode: str, opponent: str, stats_path: Path, sets_path: Path, n_envs: int, seed: int):
    resolved = "live" if (mode == "live" or (mode == "auto" and _showdown_server_reachable())) else "offline"
    if resolved == "live":
        logger.info("Using live poke-env SinglesEnv against %s opponent.", opponent)
        return DummyVecEnv([lambda: Monitor(PokeEnvRandbatsWrapper(opponent_kind=opponent, stats_path=stats_path))])

    logger.info("Using offline OfflineRandbatsEnv (n_envs=%d, opponent=%s).", n_envs, opponent)
    thunks = [_make_offline_thunk(opponent, stats_path, sets_path, seed, i) for i in range(n_envs)]
    return SubprocVecEnv(thunks, start_method="spawn") if n_envs > 1 else DummyVecEnv(thunks)


def evaluate_policy(
    model: PPO,
    opponent_kind: str,
    sets_path: Path,
    stats_path: Path,
    episodes: int = 30,
    seed_offset: int = 1000,
) -> dict[str, float]:
    """Run deterministic masked evaluation episodes against a baseline bot."""
    env = OfflineRandbatsEnv(opponent_kind=opponent_kind, sets_path=sets_path, stats_path=stats_path)
    wins = losses = draws = total_len = 0
    total_rew = 0.0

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
            action = int(np.argmax(np.where(env.action_masks(), logits, -1e9)))
            obs, rew, term, trunc, info = env.step(action)
            ep_rew += float(rew)
            steps += 1
            last_info = info
            done = term or trunc

        total_rew += ep_rew
        total_len += steps
        s1_a, s2_a = last_info.get("s1_alive", 0), last_info.get("s2_alive", 0)
        if s2_a == 0 and s1_a > 0:
            wins += 1
        elif s1_a == 0 and s2_a > 0:
            losses += 1
        elif ep_rew > 0.25:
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
    """Fit symmetric critic scaling (V(s) -> win_prob) and tune advantage_scale vs MCTS."""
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
                    logits = model.policy.get_distribution(obs_t).distribution.logits.squeeze(0).cpu().numpy()
                    val = float(model.policy.predict_values(obs_t).squeeze().cpu().item())
                ep_vals.append(val)
                action = int(np.argmax(np.where(env.action_masks(), logits, -1e9)))
                obs, _, term, trunc, info = env.step(action)
                last_info = info
                done = term or trunc

            s1_a, s2_a = last_info.get("s1_alive", 0), last_info.get("s2_alive", 0)
            y = 1.0 if (s2_a == 0 and s1_a > 0) else (0.0 if (s1_a == 0 and s2_a > 0) else 0.5)
            if y in (0.0, 1.0):
                values.extend(ep_vals)
                outcomes.extend([y] * len(ep_vals))
        env.close()

    v_t = torch.tensor(values, dtype=torch.float32)
    y_t = torch.tensor(outcomes, dtype=torch.float32)
    with torch.no_grad():
        brier_before = float(torch.mean((torch.sigmoid(2.0 * v_t) - y_t) ** 2).item())

    scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
    opt = torch.optim.Adam([scale], lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(scale * v_t, y_t).backward()
        opt.step()

    val_scale = float(max(1.2, min(3.0, scale.item())))
    val_bias = 0.0
    with torch.no_grad():
        brier_after = float(torch.mean((torch.sigmoid(val_scale * v_t) - y_t) ** 2).item())

    adv_scale = 0.5
    mcts_gap_mse = None
    game1_html = SYMBOLIC_DIR / "examples" / "game1.html"
    game1_team = SYMBOLIC_DIR / "examples" / "game1_p1_team.txt"
    if game1_html.is_file() and game1_team.is_file():
        try:
            import paths  # noqa: F401 - adds symbolic/ to sys.path for laplace
            from decisions import iter_decisions
            from grade import pool_mcts
            from laplace.agent.poke_engine_adapter import build_state
            from replay import load_battle

            r = load_battle(str(game1_html), str(game1_team))
            ev = PPOActionEvaluator(
                model_path=model_path,
                stats_path=stats_path,
                value_scale=val_scale,
                value_bias=val_bias,
                advantage_scale=1.0,
            )
            samples: list[tuple[float, float, float]] = []
            for d in iter_decisions(r.battle, r.lines, r.player, kinds=("turn",)):
                if d.point.action.engine_choice() is None:
                    continue
                m_scores = pool_mcts([build_state(d.battle, **d.build_kwargs) for _ in range(2)], ms=80)
                m_best = max(v["value"] for v in m_scores.values()) if m_scores else 0.5
                obs, mask, labels, _ = ev.extractor.extract_with_mask(d.battle)
                legal_idx = [i for i in range(ACTION_DIM) if mask[i] and labels[i] is not None]
                if not legal_idx:
                    continue
                obs_t, _ = model.policy.obs_to_tensor(obs)
                with torch.no_grad():
                    logits = model.policy.get_distribution(obs_t).distribution.logits.squeeze(0).cpu().numpy()
                    val = float(model.policy.predict_values(obs_t).squeeze().cpu().item())
                base_l = _logit(_sigmoid(val_scale * val + val_bias))
                max_l = max(float(logits[i]) for i in legal_idx)
                for i in legal_idx:
                    lbl = labels[i]
                    if lbl in m_scores:
                        samples.append((base_l, float(logits[i]) - max_l, max(0.0, m_best - float(m_scores[lbl]["value"]))))

            if samples:
                best_alpha, best_mse = 0.5, float("inf")
                for cand in np.linspace(0.15, 1.0, 35):
                    mse = float(
                        np.mean([
                            (max(0.0, _sigmoid(bl) - _sigmoid(bl + float(cand) * lg)) - mg) ** 2
                            for bl, lg, mg in samples
                        ])
                    )
                    if mse < best_mse:
                        best_mse, best_alpha = mse, float(cand)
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
    stats_path, sets_path = Path(args.stats), Path(args.sets)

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
        stages = [("mixed" if args.opponent == "curriculum" else args.opponent, args.timesteps)]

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
            logger.info("Curriculum stage %d/%d: opponent=%s, timesteps=%d", idx_stage + 1, len(stages), stage_opp, stage_steps)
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
                bot, args.eval_episodes, 100.0 * res["win_rate"], res["wins"], res["losses"], res["draws"], res["mean_reward"],
            )
    if args.calibrate:
        cal_data = calibrate_model(model, out_path, sets_path, stats_path, Path(args.calibration_out))
        metrics["calibration"] = cal_data
        logger.info("Saved calibration to %s: %s", args.calibration_out, cal_data)

    metrics_path = Path(args.metrics_out)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved training metrics to %s", metrics_path)


if __name__ == "__main__":
    main()
