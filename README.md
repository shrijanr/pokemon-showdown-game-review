# Pokémon Showdown Game Review

The proposed design is a game review Google Chrome extension which provides post-game
move by move feedback for the game Pokémon Showdown, similar to Chess.com’s Game
Review. Our focus is on Scarlet/Violet (S/V, generation of pokemon), Singles Random
Battles (one active Pokemon at a time, simulator generated teams). After a battle, users
open a saved replay, and select the player to review. A review panel will show the action
taken at each decision, along with a classification of the move’s quality, and an alternative
move suggested by the evaluator with a short explanation.

Our main inspiration is Chess.com’s Game Review feature, which uses the Stockfish chess
engine’s evaluation number to generate feedback for each move you play over the course of
a game. This project will involve creating an engine similar to Stockfish, and feeding its
output, among other things, to a language model that provides the feedback. There is
existing related work, such as poke-env, a Python framework related to reinforcement
learning on Pokémon Showdown, and PokéLLMon, an LLM-based battle agent that uses
data and battle feedback to make decisions in game. We will reference and design our
integration based on these existing works. Our main distinction is that our extension is to
review a human player’s battle and explain its decisions via an extension, instead of building
an agent whose purpose is to play battles.
