## Showdown Game Review Feedback

```
replay_loader.py    replay + team sheet -> poke-env Battle for one player (not fed yet)
engine_state.py     feeds the log; at every decision puts the Battle in live-game form
                    (what the server's request would have set) + says what was played
replay_eval.py      laplace build_state -> MCTS -> played move vs engine pick
get_turns.py        for a provided replay and team sheet, returns the played move and preferred move of poke-engine for every turn where a 
                    decision could be made
laplace/            knowledge.py and poke_engine_adapter.py from the laplace repo
data/               gen9 sets.json (Showdown) + randbats usage stats (pkmn/randbats)
examples/           a simulated game (.log / .html / .json), p1's team sheet, a sample dump
```
### Generate played moves and highest scoring engine move for each turn:
```bash
./turns.py examples/1/game1.html examples/1/game1_p1_team.txt 
```

