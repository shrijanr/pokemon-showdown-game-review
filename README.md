# Pokémon Showdown Game Review

The proposed design is a game review Google Chrome extension which provides post-game move by move feedback for the game Pokémon Showdown, similar to Chess.com’s Game Review. Our focus is on Scarlet/Violet (S/V, generation of pokemon), Singles Random Battles (one active Pokemon at a time, simulator generated teams). After a battle, users open a saved replay, and select the player to review. A review panel will show the action taken at each decision, along with a classification of the move’s quality, and an alternative move suggested by the evaluator with a short explanation.

Our main inspiration is Chess.com’s Game Review feature, which uses the Stockfish chess engine’s evaluation number to generate feedback for each move you play over the course of a game. This project will involve creating an engine similar to Stockfish, and feeding its output, among other things, to a language model that provides the feedback. There is existing related work, such as poke-env, a Python framework related to reinforcement learning on Pokémon Showdown, and PokéLLMon, an LLM-based battle agent that uses data and battle feedback to make decisions in game. We will reference and design our integration based on these existing works. Our main distinction is that our extension is to review a human player’s battle and explain its decisions via an extension, instead of building an agent whose purpose is to play battles.

Code repo: https://github.com/shrijanr/pokemon-showdown-game-review

## Front End:

The user will interact with a Chrome extension based on HTML, CSS, and JavaScript. The interface will be a Chrome side panel besides the Showdown replay.

![Pokémon Showdown replay alongside the Battle Review side panel in light and dark modes](assets/frontend-demo.png)

Intended interaction:

1. Open a saved Showdown replay and the extension
2. Paste the replay URL and select which player to review
3. Click review battle
4. Select a turn or use previous/next controls to read feedback
5. Compare the played action with the evaluator's suggested alternative/explanation

Each review card will have the turn and decision number, played action, suggested action, classification, and explanation. A turn may contain multiple decisions, so records will have their own identifiers. The feedback generation will be reviewed with knowledge of concrete Pokémon examples for game accuracy before they are used in the demo.

The interface will show error-checking states.

## Back End Architecture:

The backend separates battle-state processing, action evaluation, symbolic reasoning, and text generation. The extension will submit a replay reference and the selected player to a review endpoint. The backend will retrieve the replay, validate the format, form decision records, and provide feedback for the frontend to display.

The state tracker will preserve what was known before each decision (player side Pokemon and sets, field conditions, known opponent moves, etc.). This information will be provided by the poke-env battle object. Retrieved opponent sets will be treated as possibilities until their details are revealed. If the available replay data cannot reach a reliable assessment, its decision will be marked as unreviewed.

The evaluator will score player actions. A symbolic layer will compare the selected action with the best possible action, and supply supporting information from the given game state. The language model will turn these facts into an explanation, and avoid independently determining legal actions or assigning classifications.

The response will contain replay and player identifiers, review statuses, warnings, and decision records. Each record will contain its ID, turn, played action, suggested action, label, evidence, and explanation.

### System Diagram:

```mermaid
flowchart TB
    subgraph FE["1. Chrome Extension Frontend (Implemented)"]
        direction LR
        subgraph TAB["Browser Replay Tab"]
            LIVE_TAB["Live Replay Page (replay.pokemonshowdown.com / psim.us/r/)"]
            SAMPLE_TAB["Bundled Sample Viewer (sample-replay.html -> sample-replay-frame.html + sampleReplayHost.js)"]
            PS_PLAYER["Showdown Player (window.battle / Replays.battle via replay-embed.js)"]
            BRIDGE["Content Sync Bridge (content/replay-bridge.js [MAIN] <-> replay-content.js [ISOLATED])"]
            LIVE_TAB --> PS_PLAYER
            SAMPLE_TAB --> PS_PLAYER
            PS_PLAYER <-->|"GET_REPLAY_STATE / SEEK_TURN (+1) / REPLAY_TURN_CHANGED"| BRIDGE
        end

        subgraph PANEL["Chrome Side Panel (Manifest V3 - sidepanel.html / background.js)"]
            VAL["validation.js (URL normalization & player validation)"]
            SYNC["replaySync.js (focused replay detection & two-way tab sync)"]
            CTRL["sidepanel.js (UI state orchestration & navigation)"]
            SVC["reviewService.js + replayParser.js (turns.jsonl/API normalization & log fallback)"]
            REND["renderer.js (Turn/Decision, Played, Suggested, Label, Feedback, Sample indicator)"]
            VAL --> CTRL
            CTRL <--> SYNC
            CTRL --> SVC
            CTRL --> REND
        end

        BRIDGE <-->|"chrome.tabs / chrome.runtime messages"| SYNC
    end

    subgraph DATA["2. Replay Data & Local Bridge Layer (Implemented)"]
        direction LR
        PS_API["Showdown Replay API (replay.pokemonshowdown.com/<id>.json)"]
        LOCAL_SRV["Local HTTP Bridge (symbolic/server.py: /api/example, /api/review, /examples/game1.html)"]
        EX_FILES["Example Bundle (symbolic/examples/game1.html, game1_p1_team.txt, turns.jsonl)"]
        SMOGON["Gen 9 Random Battle Sets & Usage Stats (symbolic/data/gen9_sets.json, gen9_stats.json)"]
    end

    subgraph SYM["3. Symbolic & RL Evaluation Engine (Implemented in symbolic/src/)"]
        direction TB
        LOADER["replay.py (load_battle: replay + team sheet -> poke-env Battle & Illusion unmasking)"]
        DEC["decisions.py (iter_decisions: legal moves/switches, Choice/trapping -> turn / switch / revive)"]
        RL["rl_evaluator.py, train_ppo.py & offline_env.py (RandbatsFeatureExtractor + Masked PPOActionEvaluator -> models/ppo_randbats.zip)"]
        ADAPT["laplace/agent/poke_engine_adapter.py + knowledge.py (build_state: K determinized opponent worlds)"]
        MCTS["grade.py & turns.py (PPO evaluator default or poke-engine MCTS -> turns.jsonl: played, preferred, state_win_prob, action_scores)"]
        LOADER --> DEC
        DEC --> RL --> MCTS
        DEC --> ADAPT --> MCTS
    end

    subgraph LLM["4. Classification & LLM Explanation Layer (In Progress / Planned)"]
        direction TB
        CLASSIFY["Symbolic Classification Layer (Action score / win-prob gap -> Best / Good / Inaccuracy / Mistake + mechanics facts)"]
        GEN["Prompted Language Model + Output Validation (natural-language explanation; replaces <Evaluator feedback>)"]
        RESP["Structured Review JSON (replayId, player, status, warnings, decisions[])"]
        CLASSIFY --> GEN --> RESP
    end

    SVC -->|"Fetch replay log or /api/review"| PS_API
    SVC -->|"Load bundled turns.jsonl or /api/example"| EX_FILES
    SVC <-->|"Optional local bridge"| LOCAL_SRV
    LOCAL_SRV --> EX_FILES
    LOCAL_SRV -->|"Run turns.py"| MCTS

    PS_API --> LOADER
    EX_FILES --> LOADER
    SMOGON --> RL
    SMOGON --> ADAPT

    MCTS -->|"Action scores, state_win_prob & top pick"| CLASSIFY
    RESP -->|"Live review JSON response"| SVC
```

## Back End Details:

### Datasets:

- **Saved battle replays:**
  - Format: Showdown replay API, JSON formats, event logs
  - Use: These are produced by the Pokemon Showdown gen 9 random battles engine during its training on the ladder
- **Simulated battle records:**
  - Format: State-action-outcomes generated and paired with poke-env
  - Use: We can simulate any number of random battles and have them play against random bots to calibrate our model
- **Random Battle set information:**
  https://github.com/smogon/pokemon-showdown/blob/master/data/random-battles/gen9/sets.json
  - A public available JSON database containing our version of Pokemon’s pokemon species and metadata.

### Model and Training:

- **Action Eval Model**
  - Scores player decisions similar to Stockfish using an MLP actor-critic network trained with PPO (`stable-baselines3`) and `poke-env` in `symbolic/src/train_ppo.py`. The model was trained using a curriculum against random, max-base-power, and heuristic bots and saved to `symbolic/models/ppo_randbats.zip`.
- **State Eval**
  - At every decision point, `symbolic/src/rl_evaluator.py` turns the battle state and Gen 9 Random Battle usage stats (`gen9_stats.json`) into numerical features, masks out illegal moves and switches, and outputs an overall win probability along with a calibrated score for each legal move or switch. As a known scope limitation, Terastallization timing is not scored separately; moves played with Tera are matched to their base move.
- **Feedback Generation Integration**
  - `symbolic/src/turns.py` and `symbolic/server.py` run the PPO evaluator by default and output each turn's played move, preferred move, win probability, and action scores (along with optional opponent threat probabilities) for the symbolic classification and LLM explanation layer.

## Team Members:

### Shrijan Regmi - Google Chrome plugin

- **Completed:** Built the Manifest V3 Chrome side panel extension (`manifest.json`, `background.js`, `sidepanel.html`, `sidepanel.css`, and modular ES scripts) with replay URL validation (`replay.pokemonshowdown.com`, `psim.us/r/`), player selection, focused replay tab detection, and two-way turn synchronization with Showdown's replay viewer (`content/replay-bridge.js`, `content/replay-content.js`, `js/replaySync.js`). Implemented one-click sandboxed sample replay viewing connected to `symbolic/examples/game1.html` and `turns.jsonl`, Showdown team-sheet input, client-side replay parsing fallback, and integration with the local Python backend (`symbolic/server.py`). The side panel displays played and recommended actions, color-coded classifications, PPO-estimated win probabilities with visual comparison bars, and asynchronously generated Qwen feedback. Additionally implemented: persistent light and dark modes, custom pixel-art typography and icons, collapsible controls, and inline loading/error states. 
- **Work Left:** Connect `API_CONFIG.endpoint` in `js/reviewService.js` to the deployed backend API once the symbolic classification and LLM explanation layers are integrated, add optional team-sheet input if required by the live backend endpoint, replace the `<Evaluator feedback>` placeholder with grounded LLM explanations, and expand end-to-end tests against live backend responses.

### Mathew Dawit - Backend Model

- **Completed:** Built and trained the `poke-env` + `stable-baselines3` PPO action evaluator (`symbolic/src/rl_evaluator.py`, `symbolic/src/train_ppo.py`, `symbolic/src/offline_env.py`) to score legal moves and switches using Gen 9 Random Battle usage stats, calibrated win probabilities and action-score gaps (`symbolic/models/ppo_randbats.zip`), handled Tera move normalization and forced-switch edge cases, and wired the evaluator into `symbolic/src/turns.py`, `symbolic/server.py`, and `symbolic/examples/turns.jsonl`.
- **Work Left:** Connect the evaluator's win probabilities, action scores, and opponent threat summary to the symbolic classification and LLM explanation layers, and verify end-to-end once the LLM endpoint is integrated.

### Michael Obinomen - Load Replay Pipeline + Symbolic Layer w/ LLM Output

- **Completed:** Built the pipeline to convert post-game replays to turn-by-turn decisions that can be fed into the engine for scoring (`replay.py`, `actions.py`, `decisions.py`). Extended `server.py` to start an llm instance for feedback generation. Designed heuristics framework to guide llm output (`heuristics/*`), and the 5-shot prompts to pass on that data to the llm (`feedback.py`, `feedback_shots.py`). Added the interface to generate llm output either locally, or using a Colab server with a GPU for faster generation (`feedback_remote.py`). Added checks to drop bad sentences in the final output (`feedback_check.py`).
- **Work Left:** Add more heuristics to better account for unseen possibilities in the opponent's sets.
