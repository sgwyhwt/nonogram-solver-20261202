# nonogram-solver-20261202

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/sgwyhwt/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/sgwyhwt/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver for make.fun's "Build the best nonogram solver" bounty. `main.ts` reads each `puzzle.txt` and writes a `solution.txt` grid satisfying every row and column clue, using exact line solving by dynamic programming, probing (trial assignments with common consequences), and depth-first search branching on the line with the fewest placements. Deterministic: fixed work budgets, no clock, no randomness. Practice set: 5/10 instances, 500,000 points (house baseline: 200,000).
