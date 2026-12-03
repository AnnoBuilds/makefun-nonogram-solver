[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/AnnoBuilds/makefun-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/AnnoBuilds/makefun-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver

An exact nonogram (paint-by-numbers) solver written for make.fun's
["Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202)
bounty ($150 in USDC).

`main.ts` (Node 22, standard library only, no network, no randomness) reads
every `/input/<id>/puzzle.txt` — width and height, then one clue line per row
and per column — and writes `/output/<id>/solution.txt`, one line per row of
`#` (filled) and `.` (empty). It answers a whole set of 10 puzzles in one
run, inside the 60-second wall budget, and two runs on the same input write
the same bytes.

## Method

1. **Exact line solving.** A forward/backward dynamic program over the block
   placements of one line finds every cell that is the same in all placements
   consistent with what is known so far.
2. **Propagation.** Solved lines mark the crossing lines dirty until a fixed
   point, a contradiction, or the grid is full.
3. **Probing (root only).** Every unknown cell is tried both ways under
   propagation; a value that contradicts is ruled out, and cells both trials
   agree on are kept. A pass that fixes almost nothing stops probing early.
4. **Belief propagation.** The same placement DP with per-cell weights (each
   line weighted by the other direction's marginals, iterated with damping)
   estimates every unknown cell's probability of being filled. It only
   guides the search order; no cell is ever fixed on a marginal alone,
   because one wrong fix can make a solvable puzzle unsolvable.
5. **Depth-first search** on an explicit stack. A stuck node branches on the
   placements of its most constrained line (counted with a high cap, only the
   lines with the fewest unknown cells are counted), ordered by agreement
   with the belief marginals, or on its most certain single cell.

Work is budgeted in line solves, never by the clock, so the run is
deterministic. One budget covers the whole set, split per puzzle in
proportion to its cell count with a floor, so one hard puzzle cannot starve
the rest.

## Local check

On the kit's practice set (10 puzzles, 15×17 to 65×69):

```
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

It solves 6 of 10 (all puzzles up to 49×40) in about 6 seconds, for a
practice score of 600,000 / 1,000,000 — above the house baseline
(line-guess 1.0.0), which scores 200,000 on the same set. The four 60–70
puzzles are not solved within the set's work budget.

## License

MIT — see [LICENSE](LICENSE).
