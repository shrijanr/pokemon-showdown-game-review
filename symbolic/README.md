## Showdown Game Review Feedback


```replay.py```           replay + team sheet -> poke-env Battle for one player (may show up in docstrings as ```replay_loader.py```)

```decisions.py```        feeds the log; at every decision puts the Battle in live-game form (what the server's request would have set) + says what was played (may show up in docstrings as ```engine_state.py```)

```rl_evaluator.py```     RandbatsFeatureExtractor (poke-env Battle + gen9_stats.json -> 216-d vector) + PPOActionEvaluator (9-action masking, state_win_prob, action_scores, heuristic fallback)

```train_ppo.py```        Gymnasium PPO training loop, evaluation, and calibration -> models/ppo_randbats.zip

```offline_env.py```      standalone offline Gen 9 Randbats simulator (poke-env Battle + poke-engine) used by train_ppo.py when no local Showdown server is running

```grade.py```         laplace build_state -> MCTS -> played move vs engine pick (may show up in docstrings as ```replay_eval.py```)

```turns.py```            for a provided replay and team sheet, runs PPOActionEvaluator by default (`--evaluator ppo`, or `--evaluator mcts` for poke-engine MCTS) and writes `turns.jsonl` (`turn`, `played`, `preferred`, `state_win_prob`, `action_scores`)

```heuristics/```         per-turn features from the live Battle, one module each: `board` (Pokemon left, status, boosts, hazards), `speed` (who moves first), `damage` (KO calc both ways, accounting for priority and speed), `switches` (damage each switch-in takes / deals). `turns.py` writes them to each record's `heuristics`

```feedback.py```         5-shot prompt for Qwen2.5-Instruct: renders a record's heuristics + engine scores into a fact sheet with a verdict and rule-based key points, then generates 2-3 sentences of feedback (`explanation`, `verdict`). Shots live in `feedback_shots.py`

```server.py```           local HTTP bridge (`127.0.0.1:8765`) connecting the Chrome extension to `turns.py` and `examples/`

```laplace/```            knowledge.py and poke_engine_adapter.py from the laplace repo
```data/```               gen9 sets.json (Showdown) + randbats usage stats (pkmn/randbats)
```models/```             trained PPO checkpoint (`ppo_randbats.zip`), calibration (`ppo_calibration.json`), and benchmarks (`training_metrics.json`)
```examples/```           a simulated game (.log / .html / .json), p1's team sheet, a sample dump

### Generate played moves, win probabilities, and action scores for each turn:
```bash
python symbolic/src/turns.py symbolic/examples/game1.html symbolic/examples/game1_p1_team.txt
```

### Train and calibrate the PPO action evaluator checkpoint:
```bash
python symbolic/src/train_ppo.py --timesteps 200000 --n-envs 4
```

### Current Benchmarks & Scope Notes:
- 30-episode evaluation (`models/training_metrics.json`): `93.3%` vs `RandomPlayer`, `63.3%` vs `MaxBasePowerPlayer`, `23.3%` vs `SimpleHeuristicsPlayer` (Brier score `0.1238 -> 0.1141`).
- `evaluate_battle(battle, include_threats=True)` returns opponent role/move threat probabilities filtered from `data/gen9_stats.json`.
- **Tera scope note:** Evaluates a 9-action space (`4` moves + `5` switches); `"<move>-tera"` actions are normalized to `"<move>"` in `turns.py` (`"tera": true` recorded).

### Inspect the feedback prompt for one turn:
```bash
python symbolic/src/feedback.py symbolic/examples/turns.jsonl --turn 8
```
Set `FEEDBACK_MODEL` (e.g. `Qwen/Qwen2.5-1.5B-Instruct`) and `FEEDBACK_BATCH_SIZE` in `symbolic/.env` to override the defaults.

### Run the local HTTP bridge for the Chrome extension:
```bash
python symbolic/server.py
```
