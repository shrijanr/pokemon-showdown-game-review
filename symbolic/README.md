## Showdown Game Review Feedback


```loader.py```           replay + team sheet -> poke-env Battle for one player (may show up in docstrings as ```replay_loader.py```)

```decisions.py```        feeds the log; at every decision puts the Battle in live-game form (what the server's request would have set) + says what was played (may show up in docstrings as ```engine_state.py```)

```rl_evaluator.py```     RandbatsFeatureExtractor (poke-env Battle + gen9_stats.json -> 216-d vector) + PPOActionEvaluator (9-action masking, state_win_prob, action_scores, heuristic fallback)

```train_ppo.py```        Gymnasium wrappers (live poke-env SinglesEnv + offline poke-engine simulator) and stable-baselines3 PPO training loop -> models/ppo_randbats.zip

```evaluate.py```         laplace build_state -> MCTS -> played move vs engine pick (may show up in docstrings as ```replay_eval.py```)

```turns.py```            for a provided replay and team sheet, runs PPOActionEvaluator by default (`--evaluator ppo`, or `--evaluator mcts` for poke-engine MCTS) and writes `turns.jsonl` (`turn`, `played`, `preferred`, `state_win_prob`, `action_scores`)

```server.py```           local HTTP bridge (`127.0.0.1:8765`) connecting the Chrome extension to `turns.py` and `examples/`

```laplace/```            knowledge.py and poke_engine_adapter.py from the laplace repo
```data/```               gen9 sets.json (Showdown) + randbats usage stats (pkmn/randbats)
```models/```             trained PPO checkpoint (`ppo_randbats.zip`)
```examples/```           a simulated game (.log / .html / .json), p1's team sheet, a sample dump

### Generate played moves, win probabilities, and action scores for each turn:
```bash
python symbolic/src/turns.py symbolic/examples/game1.html symbolic/examples/game1_p1_team.txt
```

### Train the PPO action evaluator checkpoint:
```bash
python symbolic/src/train_ppo.py --timesteps 20000
```

### Run the local HTTP bridge for the Chrome extension:
```bash
python symbolic/server.py
```
