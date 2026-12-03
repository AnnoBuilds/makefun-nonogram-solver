// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
//
// Reads every /input/<id>/puzzle.txt (width height, then one clue line per row and
// per column; an empty line's clue is "0") and writes /output/<id>/solution.txt:
// one line per row of '#' (filled) and '.' (empty).
//
// Method (all my own code, standard algorithms):
//   1. Exact line solving: a forward/backward dynamic program over the block
//      placements of one line finds every cell that is the same in all
//      placements consistent with what is known so far.
//   2. Propagation: solved lines mark the crossing lines dirty until a fixed
//      point, a contradiction, or the grid is full.
//   3. Belief propagation: the same placement DP with per-cell weights
//      (each line weighted by the other direction's marginals, iterated with
//      damping) estimates every unknown cell's probability of being filled.
//   4. Depth-first search on an explicit stack: a stuck node branches on
//      its most certain unknown cell, likelier value first, so the search
//      walks mostly-correct assignments first and backtracks on mistakes.
// Work is budgeted in line solves, never by the clock, so two runs on the
// same input write the same bytes. Only the Node standard library is used,
// no network, no randomness.
//
// Budget: one work budget across the whole set, split per puzzle in
// proportion to its cell count, so one hard puzzle cannot starve the rest.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): Clue => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

/** Scratch space and the exact line routines (forward/backward placement DP). */
class LineKit {
  private emptyBefore: Int32Array;
  private filledBefore: Int32Array;
  private fwd: Uint8Array;
  private bwd: Uint8Array;
  private fillMark: Int32Array;
  private canEmpty: Uint8Array;
  private cf: Int32Array;
  private cb: Int32Array;
  private fracDiff: Float64Array;
  private wfw: Float64Array;
  private wbw: Float64Array;
  private wp: Float64Array;
  private wq: Float64Array;
  private prefP: Float64Array;
  private wdiff: Float64Array;

  constructor(maxL: number, maxK: number) {
    this.emptyBefore = new Int32Array(maxL + 1);
    this.filledBefore = new Int32Array(maxL + 1);
    this.fwd = new Uint8Array((maxK + 1) * (maxL + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxL + 2));
    this.fillMark = new Int32Array(maxL + 1);
    this.canEmpty = new Uint8Array(maxL);
    this.cf = new Int32Array((maxK + 1) * (maxL + 1));
    this.cb = new Int32Array((maxK + 1) * (maxL + 2));
    this.fracDiff = new Float64Array(maxL + 1);
    this.wfw = new Float64Array((maxK + 1) * (maxL + 1));
    this.wbw = new Float64Array((maxK + 1) * (maxL + 2));
    this.wp = new Float64Array(maxL);
    this.wq = new Float64Array(maxL);
    this.prefP = new Float64Array(maxL + 1);
    this.wdiff = new Float64Array(maxL + 1);
  }

  /** Prefix sums of EMPTY / FILLED over the line, for O(1) range tests. */
  private prefix(line: Int8Array): void {
    const L = line.length;
    for (let i = 0; i < L; i++) {
      this.emptyBefore[i + 1] = this.emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledBefore[i + 1] = this.filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
  }

  private noEmpty(a: number, b: number): boolean {
    return this.emptyBefore[b] - this.emptyBefore[a] === 0;
  }

  private noFilled(a: number, b: number): boolean {
    return this.filledBefore[b] - this.filledBefore[a] === 0;
  }

  /**
   * Exact line solve: writes into `out` the cells every placement of `clue`
   * consistent with `line` agrees on (UNKNOWN where placements disagree).
   * Returns false when no placement fits (contradiction).
   */
  solve(line: Int8Array, clue: Clue, out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    this.prefix(line);
    const W1 = L + 1;
    const W2 = L + 2;
    // Clear the tables: entries the loops below never write (fwd[j][0] and
    // bwd[j][L] for j < k) must read as 0, not as a previous line's leftovers.
    this.fwd.fill(0);
    this.bwd.fill(0);
    this.canEmpty.fill(0, 0, L);
    // fwd[j * W1 + i]: blocks 0..j-1 fit in [0, i).
    for (let i = 0; i <= L; i++) this.fwd[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = this.fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && this.noEmpty(s, i)) {
          if (j === 1) ok = this.fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && this.fwd[prev + s - 1] === 1;
        }
        this.fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (this.fwd[k * W1 + L] !== 1) return false;
    // bwd[j * W2 + i]: blocks j..k-1 fit in [i, L).
    for (let i = 0; i <= L; i++) this.bwd[k * W2 + i] = this.noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && this.bwd[base + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && this.noEmpty(i, e)) {
          if (j === k - 1) ok = this.bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && this.bwd[next + e + 1] === 1;
        }
        this.bwd[base + i] = ok ? 1 : 0;
      }
    }
    // A cell can be empty when the blocks split around it.
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      this.canEmpty[c] = 0;
      for (let j = 0; j <= k; j++) {
        if (this.fwd[j * W1 + c] === 1 && this.bwd[j * W2 + c + 1] === 1) {
          this.canEmpty[c] = 1;
          break;
        }
      }
    }
    // A cell can be filled when some block covers it: mark every valid start.
    this.fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        const left = j === 0
          ? this.fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && this.fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? this.bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && this.bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        this.fillMark[s]++;
        this.fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fillMark[c];
      const f = run > 0;
      const e = this.canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /**
   * Capped placement count of the line (at most `cap`), plus, in `frac`,
   * each cell's share of the counted placements that fill it. The shares
   * are approximate once counts hit the cap; they are only a branching
   * heuristic. Returns the total count (capped).
   */
  count(line: Int8Array, clue: Clue, cap: number, frac: Float64Array): number {
    const L = line.length;
    const k = clue.length;
    this.prefix(line);
    const W1 = L + 1;
    const W2 = L + 2;
    // Clear the tables (see solve): entries the loops never write must read 0.
    this.cf.fill(0);
    this.cb.fill(0);
    // cf[j * W1 + i]: ways to place blocks 0..j-1 in [0, i), capped at cap.
    for (let i = 0; i <= L; i++) this.cf[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? this.cf[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && this.noEmpty(s, i)) {
          let w = 0;
          if (j === 1) w = this.cf[s];
          else if (s >= 1 && line[s - 1] !== FILLED) w = this.cf[prev + s - 1];
          v += w;
          if (v > cap) v = cap;
        }
        this.cf[base + i] = v;
      }
    }
    const total = this.cf[k * W1 + L];
    if (total === 0) return 0;
    // cb[j * W2 + i]: ways to place blocks j..k-1 in [i, L), capped at cap.
    for (let i = 0; i <= L; i++) this.cb[k * W2 + i] = this.noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? this.cb[base + i + 1] : 0;
        const e = i + len;
        if (e <= L && this.noEmpty(i, e)) {
          let w = 0;
          if (j === k - 1) w = this.cb[k * W2 + e];
          else if (e < L && line[e] !== FILLED) w = this.cb[next + e + 1];
          v += w;
          if (v > cap) v = cap;
        }
        this.cb[base + i] = v;
      }
    }
    // Fill share per cell, via a difference array (one add per valid block
    // start, not per covered cell).
    this.fracDiff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        let before = 0;
        if (j === 0) before = this.cf[s];
        else if (s >= 1 && line[s - 1] !== FILLED) before = this.cf[j * W1 + s - 1];
        if (before === 0) continue;
        const e = s + len;
        let after = 0;
        if (j === k - 1) after = this.cb[k * W2 + e];
        else if (e < L && line[e] !== FILLED) after = this.cb[(j + 1) * W2 + e + 1];
        if (after === 0) continue;
        let ways = before * after;
        if (ways > cap) ways = cap;
        this.fracDiff[s] += ways;
        this.fracDiff[e] -= ways;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.fracDiff[c];
      frac[c] = run > cap ? 1 : run / total;
    }
    return total;
  }

  /**
   * Weighted line marginals: the same forward/backward placement DP, but a
   * placement's weight is the product of its cells' weights (w[c] for a
   * filled cell, 1 - w[c] for an empty one). Writes into `m` each cell's
   * share of the total placement weight that fills it. Known cells are
   * enforced by the line itself (a FILLED cell is filled in every
   * placement, an EMPTY one in none); w is only read for unknown cells, so
   * the caller keeps it inside (0, 1). Returns the total weight (0 when no
   * placement fits). Linear space: weights are clamped by the caller, so no
   * product underflows (the smallest is far above 1e-308).
   */
  weighted(line: Int8Array, clue: Clue, w: Float64Array, m: Float64Array): number {
    const L = line.length;
    const k = clue.length;
    this.prefix(line);
    const W1 = L + 1;
    const W2 = L + 2;
    // Clear the tables: entries the loops never write (wfw[j][0], wbw[j][L])
    // must read as 0, not as a previous line's leftovers.
    this.wfw.fill(0);
    this.wbw.fill(0);
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        this.wp[c] = 1;
        this.wq[c] = 0;
      } else if (line[c] === EMPTY) {
        this.wp[c] = 1;
        this.wq[c] = 1;
      } else {
        this.wp[c] = w[c];
        this.wq[c] = 1 - w[c];
      }
    }
    this.prefP[0] = 1;
    for (let i = 0; i < L; i++) this.prefP[i + 1] = this.prefP[i] * this.wp[i];
    // wfw[j * W1 + i]: weight of placing blocks 0..j-1 in [0, i).
    this.wfw[0] = 1;
    for (let i = 1; i <= L; i++) {
      this.wfw[i] = line[i - 1] === FILLED ? 0 : this.wfw[i - 1] * this.wq[i - 1]!;
    }
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? this.wfw[base + i - 1] * this.wq[i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && this.noEmpty(s, i)) {
          const baseBefore = j === 1
            ? this.wfw[s]
            : s >= 1 && line[s - 1] !== FILLED
              ? this.wfw[prev + s - 1] * this.wq[s - 1]!
              : 0;
          v += baseBefore * (this.prefP[i] / this.prefP[s]);
        }
        this.wfw[base + i] = v;
      }
    }
    const total = this.wfw[k * W1 + L];
    if (total === 0) return 0;
    // wbw[j * W2 + i]: weight of placing blocks j..k-1 in [i, L).
    this.wbw[k * W2 + L] = 1;
    for (let i = L - 1; i >= 0; i--) {
      this.wbw[k * W2 + i] = line[i] !== FILLED ? this.wbw[k * W2 + i + 1] * this.wq[i]! : 0;
    }
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let v = line[i] !== FILLED ? this.wbw[base + i + 1] * this.wq[i]! : 0;
        const e = i + len;
        if (e <= L && this.noEmpty(i, e)) {
          const baseAfter = j === k - 1
            ? this.wbw[k * W2 + e]
            : e < L && line[e] !== FILLED
              ? this.wbw[next + e + 1] * this.wq[e]!
              : 0;
          v += baseAfter * (this.prefP[e] / this.prefP[i]);
        }
        this.wbw[base + i] = v;
      }
    }
    // Fill share per cell, via a difference array.
    this.wdiff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!this.noEmpty(s, s + len)) continue;
        const before = j === 0
          ? this.wfw[s]
          : s >= 1 && line[s - 1] !== FILLED
            ? this.wfw[j * W1 + s - 1] * this.wq[s - 1]!
            : 0;
        if (before === 0) continue;
        const e = s + len;
        const after = j === k - 1
          ? this.wbw[k * W2 + e]
          : e < L && line[e] !== FILLED
            ? this.wbw[(j + 1) * W2 + e + 1] * this.wq[e]!
            : 0;
        if (after === 0) continue;
        const ways = before * (this.prefP[e] / this.prefP[s]) * after;
        this.wdiff[s] += ways;
        this.wdiff[e] -= ways;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += this.wdiff[c];
      m[c] = run / total;
    }
    return total;
  }

  /**
   * Enumerate the line's placements (at most `cap`), calling `visit` with a
   * scratch line of the placement (FILLED on blocks, EMPTY elsewhere).
   * Stops early when `visit` returns false. Returns placements found.
   */
  enumerate(
    line: Int8Array,
    clue: Clue,
    cap: number,
    visit: (placement: Int8Array) => boolean,
  ): number {
    const L = line.length;
    const k = clue.length;
    const starts = new Int32Array(k);
    const place = new Int8Array(L);
    let found = 0;
    // Minimum length blocks j..k-1 still need from a position.
    const minLen = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1] + clue[j]! + 1;
    const rec = (j: number, pos: number): boolean => {
      if (found >= cap) return false;
      if (j === k) {
        for (let i = pos; i < L; i++) if (line[i] === FILLED) return true;
        place.fill(EMPTY);
        for (let b = 0; b < k; b++) {
          const s = starts[b]!;
          for (let c = s; c < s + clue[b]!; c++) place[c] = FILLED;
        }
        found++;
        return visit(place);
      }
      const len = clue[j]!;
      const last = L - minLen[j] + 1;
      for (let s = pos; s <= last; s++) {
        let ok = true;
        for (let i = pos; i < s; i++) if (line[i] === FILLED) { ok = false; break; }
        if (ok) for (let i = s; i < s + len; i++) if (line[i] === EMPTY) { ok = false; break; }
        // The separator cell right after the block must not be FILLED.
        if (ok && s + len < L && line[s + len] === FILLED) ok = false;
        if (!ok) continue;
        starts[j] = s;
        if (!rec(j + 1, s + len + 1)) return false;
      }
      return true;
    };
    rec(0, 0);
    return found;
  }
}

class Solver {
  readonly puzzle: Puzzle;
  readonly width: number;
  readonly height: number;
  readonly budget: number;
  work = 0;
  outOfBudget = false;
  grid: Int8Array;
  solution: Int8Array | null = null;
  private kit: LineKit;
  private rowBuf: Int8Array;
  private rowOut: Int8Array;
  private colBuf: Int8Array;
  private colOut: Int8Array;
  private wbuf: Float64Array;
  private mbuf: Float64Array;
  private frac: Float64Array;
  private trialA: Int8Array;
  private trialB: Int8Array;
  private pR: Float64Array;
  private pC: Float64Array;
  private pComb: Float64Array;
  private rowDensity: Float64Array;
  private colDensity: Float64Array;

  constructor(puzzle: Puzzle, budget: number) {
    this.puzzle = puzzle;
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.budget = budget;
    const maxL = Math.max(puzzle.width, puzzle.height);
    let maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) if (c.length > maxK) maxK = c.length;
    this.kit = new LineKit(maxL, maxK);
    this.grid = new Int8Array(puzzle.width * puzzle.height);
    this.rowBuf = new Int8Array(puzzle.width);
    this.rowOut = new Int8Array(puzzle.width);
    this.colBuf = new Int8Array(puzzle.height);
    this.colOut = new Int8Array(puzzle.height);
    this.wbuf = new Float64Array(maxL);
    this.mbuf = new Float64Array(maxL);
    this.frac = new Float64Array(maxL);
    const n = puzzle.width * puzzle.height;
    this.trialA = new Int8Array(n);
    this.trialB = new Int8Array(n);
    this.pR = new Float64Array(n);
    this.pC = new Float64Array(n);
    this.pComb = new Float64Array(n);
    this.rowDensity = new Float64Array(puzzle.height);
    this.colDensity = new Float64Array(puzzle.width);
    for (let y = 0; y < puzzle.height; y++) {
      let sum = 0;
      for (const v of puzzle.rows[y]!) sum += v;
      this.rowDensity[y] = Math.min(0.95, Math.max(0.05, sum / puzzle.width));
    }
    for (let x = 0; x < puzzle.width; x++) {
      let sum = 0;
      for (const v of puzzle.cols[x]!) sum += v;
      this.colDensity[x] = Math.min(0.95, Math.max(0.05, sum / puzzle.height));
    }
  }

  /** Whether a fully known grid satisfies every clue. */
  private verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.puzzle;
    for (let y = 0; y < H; y++) {
      if (!lineMatches(grid.subarray(y * W, (y + 1) * W), rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x];
      if (!lineMatches(this.colBuf, cols[x]!)) return false;
    }
    return true;
  }

  /**
   * Propagate `grid` to a fixed point, solving dirty lines until none moves.
   * `rowDirty` / `colDirty` are consumed (flags cleared as lines are solved).
   */
  private propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Status {
    const { width: W, height: H, rows, cols } = this.puzzle;
    for (;;) {
      let moved = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'budget';
        if (!this.kit.solve(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x];
            colDirty[x] = 1;
            moved = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (++this.work > this.budget) return 'budget';
        if (!this.kit.solve(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y];
            rowDirty[y] = 1;
            moved = true;
          }
        }
      }
      if (!moved) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }
  /** One trial: `grid` copied to `out`, `cell` set to `value`, propagated. */
  private trial(grid: Int8Array, cell: number, value: number, out: Int8Array): Status {
    out.set(grid);
    out[cell] = value;
    const rowDirty = new Uint8Array(this.height);
    const colDirty = new Uint8Array(this.width);
    rowDirty[(cell / this.width) | 0] = 1;
    colDirty[cell % this.width] = 1;
    return this.propagate(out, rowDirty, colDirty);
  }

  /**
   * Probing on the root grid: every unknown cell tried both ways under
   * propagation; a contradicting value is ruled out, cells both trials agree
   * on are kept. Stops early when a pass fixes almost nothing (probing has
   * nothing to bite on) or the probe work cap is reached. Stops early when
   * solved, contradicted, or out of budget.
   */
  private probe(grid: Int8Array, workCap: number): Status {
    const { width: W, height: H } = this.puzzle;
    const n = W * H;
    const startWork = this.work;
    for (let pass = 0; pass < 10; pass++) {
      let unkBefore = 0;
      for (let i = 0; i < n; i++) if (grid[i] === UNKNOWN) unkBefore++;
      if (unkBefore === 0) return 'stuck';
      for (let cell = 0; cell < n; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        // Hitting the probe cap just stops probing; only the global budget ends the puzzle.
        if (this.work - startWork > workCap) return 'stuck';
        if (this.work > this.budget) return 'budget';
        const s1 = this.trial(grid, cell, FILLED, this.trialA);
        if (s1 === 'solved') {
          grid.set(this.trialA);
          return 'solved';
        }
        if (s1 === 'budget') return 'budget';
        const s2 = this.trial(grid, cell, EMPTY, this.trialB);
        if (s2 === 'solved') {
          grid.set(this.trialB);
          return 'solved';
        }
        if (s2 === 'budget') return 'budget';
        if (s1 === 'contradiction' && s2 === 'contradiction') return 'contradiction';
        if (s1 === 'contradiction') {
          grid.set(this.trialB);
        } else if (s2 === 'contradiction') {
          grid.set(this.trialA);
        } else {
          // Cells both trials agree on hold whatever `cell` turns out to be.
          const rowDirty = new Uint8Array(H);
          const colDirty = new Uint8Array(W);
          let any = false;
          for (let i = 0; i < n; i++) {
            if (grid[i] === UNKNOWN && this.trialA[i] !== UNKNOWN && this.trialA[i] === this.trialB[i]) {
              grid[i] = this.trialA[i];
              rowDirty[(i / W) | 0] = 1;
              colDirty[i % W] = 1;
              any = true;
            }
          }
          if (any) {
            const st = this.propagate(grid, rowDirty, colDirty);
            if (st !== 'stuck') return st;
          }
        }
      }
      let unkAfter = 0;
      for (let i = 0; i < n; i++) if (grid[i] === UNKNOWN) unkAfter++;
      // Only stop when a whole pass fixed nothing: a pass that fixes a few
      // cells can still unlock a cascade in the next pass.
      if (unkAfter === unkBefore) break;
    }
    return 'stuck';
  }

  /**
   * Belief propagation: each row's and column's placement distribution,
   * weighted by the other direction's marginals, iterated with damping.
   * Returns the combined marginal `pComb` (probability each unknown cell is
   * filled). A weighted line call costs about a line solve; it counts 2
   * against the work budget. Weights are clamped into (0, 1) so no product
   * underflows and no division by zero occurs.
   */
  private belief(grid: Int8Array, iterations: number): Float64Array {
    const { width: W, height: H, rows, cols } = this.puzzle;
    const n = W * H;
    const pR = this.pR;
    const pC = this.pC;
    const p = this.pComb;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const v = grid[i];
        if (v === FILLED) {
          pR[i] = 1;
          pC[i] = 1;
        } else if (v === EMPTY) {
          pR[i] = 0;
          pC[i] = 0;
        } else {
          pR[i] = this.rowDensity[y]!;
          pC[i] = this.colDensity[x]!;
        }
      }
    }
    for (let t = 0; t < iterations; t++) {
      for (let y = 0; y < H; y++) {
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x];
          this.rowBuf[x] = v;
          const q = pC[y * W + x]!;
          this.wbuf[x] = q < 0.01 ? 0.01 : q > 0.99 ? 0.99 : q;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work += 2;
        if (this.work > this.budget) {
          this.outOfBudget = true;
          return p;
        }
        if (this.kit.weighted(this.rowBuf, rows[y]!, this.wbuf, this.mbuf) === 0) continue;
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          if (grid[i] === UNKNOWN) pR[i] = 0.5 * pR[i]! + 0.5 * this.mbuf[x]!;
        }
      }
      for (let x = 0; x < W; x++) {
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x];
          this.colBuf[y] = v;
          const q = pR[y * W + x]!;
          this.wbuf[y] = q < 0.01 ? 0.01 : q > 0.99 ? 0.99 : q;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work += 2;
        if (this.work > this.budget) {
          this.outOfBudget = true;
          return p;
        }
        if (this.kit.weighted(this.colBuf, cols[x]!, this.wbuf, this.mbuf) === 0) continue;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (grid[i] === UNKNOWN) pC[i] = 0.5 * pC[i]! + 0.5 * this.mbuf[y]!;
        }
      }
    }
    for (let i = 0; i < n; i++) {
      if (grid[i] !== UNKNOWN) {
        p[i] = grid[i] === FILLED ? 1 : 0;
        continue;
      }
      const a = pR[i]!;
      const b = pC[i]!;
      const num = a * b;
      const den = num + (1 - a) * (1 - b);
      p[i] = den === 0 ? 0.5 : num / den;
    }
    return p;
  }

  /**
   * The line with the fewest consistent placements, and its fill shares.
   * Only the lines with the fewest unknown cells are counted (counting every
   * line at every node costs more than it saves); the count cap is high so
   * counts still separate the lines. Returns the most uncertain unknown
   * cell of that line too, for the single-cell fallback.
   */
  private chooseLine(grid: Int8Array): {
    isRow: boolean;
    index: number;
    count: number;
    cell: number;
    cellFrac: number;
  } {
    const { width: W, height: H, rows, cols } = this.puzzle;
    // Candidate lines: the 8 with the fewest unknown cells.
    const cand: { isRow: boolean; index: number; unknown: number }[] = [];
    const consider = (isRow: boolean, index: number, unknown: number): void => {
      if (unknown === 0) return;
      cand.push({ isRow, index, unknown });
      cand.sort((a, b) => a.unknown - b.unknown);
      if (cand.length > 8) cand.pop();
    };
    for (let y = 0; y < H; y++) {
      let unknown = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
      consider(true, y, unknown);
    }
    for (let x = 0; x < W; x++) {
      let unknown = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
      consider(false, x, unknown);
    }
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIndex = 0;
    let bestCell = -1;
    let bestFrac = 0.5;
    for (const c of cand) {
      if (c.isRow) {
        for (let x = 0; x < W; x++) this.rowBuf[x] = grid[c.index * W + x];
      } else {
        for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + c.index];
      }
      this.work += 2;
      if (this.work > this.budget) {
        this.outOfBudget = true;
        break;
      }
      const line = c.isRow ? this.rowBuf : this.colBuf;
      const clue = c.isRow ? rows[c.index]! : cols[c.index]!;
      const count = this.kit.count(line, clue, 1_000_000_000, this.frac);
      if (count < 2) continue;
      if (count < bestCount) {
        bestCount = count;
        bestIsRow = c.isRow;
        bestIndex = c.index;
        let bc = -1;
        let bd = Infinity;
        const len = c.isRow ? W : H;
        for (let i = 0; i < len; i++) {
          const cell = c.isRow ? c.index * W + i : i * W + c.index;
          if (grid[cell] !== UNKNOWN) continue;
          const d = Math.abs(this.frac[i]! - 0.5);
          if (d < bd) {
            bd = d;
            bc = cell;
            bestFrac = this.frac[i]!;
          }
        }
        bestCell = bc;
      }
    }
    return { isRow: bestIsRow, index: bestIndex, count: bestCount, cell: bestCell, cellFrac: bestFrac };
  }

  /**
   * Depth-first search from a propagated-or-stuck grid, on an explicit stack
   * (no recursion: a search can branch hundreds of cells deep, past the
   * default call stack). A node task propagates its grid; at the root it
   * also probes to a fixed point. A stuck node then branches on the
   * placements of its most constrained line, ordered by agreement with the
   * belief marginals, or on its most certain single cell. A branch task
   * hands out one child grid at a time. Every inference is exact, so the
   * search can only fail by running out of budget, never by ruling the
   * solution out.
   */
  private searchFrom(rootGrid: Int8Array): boolean {
    interface NodeTask { kind: 'node'; grid: Int8Array; rd: Uint8Array; cd: Uint8Array; depth: number }
    interface BranchTask {
      kind: 'branch';
      base: Int8Array;
      cell: number;
      order: number[];
      next: number;
      depth: number;
      isRow: boolean;
      index: number;
      placements: Int8Array[];
    }
    const { width: W, height: H } = this.puzzle;
    const stack: (NodeTask | BranchTask)[] = [{
      kind: 'node',
      grid: rootGrid,
      rd: new Uint8Array(H).fill(1),
      cd: new Uint8Array(W).fill(1),
      depth: 0,
    }];
    while (stack.length > 0) {
      const task = stack.pop()!;
      if (task.kind === 'branch') {
        if (task.placements.length > 0) {
          if (task.next >= task.placements.length) continue;
          const placement = task.placements[task.next]!;
          task.next++;
          stack.push(task);
          const g2 = task.base.slice();
          const rd = new Uint8Array(H);
          const cd = new Uint8Array(W);
          if (task.isRow) {
            for (let x = 0; x < W; x++) {
              if (g2[task.index * W + x] !== placement[x]) {
                g2[task.index * W + x] = placement[x];
                cd[x] = 1;
              }
            }
          } else {
            for (let y = 0; y < H; y++) {
              if (g2[y * W + task.index] !== placement[y]) {
                g2[y * W + task.index] = placement[y];
                rd[y] = 1;
              }
            }
          }
          stack.push({ kind: 'node', grid: g2, rd, cd, depth: task.depth + 1 });
          continue;
        }
        if (task.next >= task.order.length) continue;
        const v = task.order[task.next]!;
        task.next++;
        stack.push(task);
        const g2 = task.base.slice();
        g2[task.cell] = v;
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        rd[(task.cell / W) | 0] = 1;
        cd[task.cell % W] = 1;
        stack.push({ kind: 'node', grid: g2, rd, cd, depth: task.depth + 1 });
        continue;
      }
      if (this.outOfBudget || this.solution) return this.solution !== null;
      const st = this.propagate(task.grid, task.rd, task.cd);
      if (st === 'budget') {
        this.outOfBudget = true;
        return false;
      }
      if (st === 'contradiction') continue;
      if (st === 'solved') {
        this.solution = task.grid.slice();
        return true;
      }
      if (task.depth === 0) {
        // Settle the root: probe to a fixed point.
        const ps = this.probe(task.grid, 150_000);
        if (ps === 'solved') {
          this.solution = task.grid.slice();
          return true;
        }
        if (ps === 'contradiction') continue;
        if (ps === 'budget') {
          this.outOfBudget = true;
          return false;
        }
        // No belief decimation here: fixing a cell on a marginal alone is
        // unsound, and one wrong fix can make a solvable puzzle unsolvable
        // (measured: a 49x50 puzzle lost its solution to a single p>0.99 fix).
        // The search below stays exact, so it can only fail by running out of
        // budget, never by ruling the solution out.
      }
      // Branch: fresh marginals when shallow, else reuse the last ones.
      let p: Float64Array;
      if (task.depth <= 6) {
        p = this.belief(task.grid, 3);
        if (this.outOfBudget) return false;
      } else {
        p = this.pComb;
      }
      const choice = this.chooseLine(task.grid);
      if (this.outOfBudget) return false;
      if (choice.count >= 2 && choice.count <= 48) {
        const isRow = choice.isRow;
        const idx = choice.index;
        const line = new Int8Array(isRow ? W : H);
        if (isRow) {
          for (let x = 0; x < W; x++) line[x] = task.grid[idx * W + x];
        } else {
          for (let y = 0; y < H; y++) line[y] = task.grid[y * W + idx];
        }
        const clue = isRow ? this.puzzle.rows[idx]! : this.puzzle.cols[idx]!;
        const placements: Int8Array[] = [];
        this.kit.enumerate(line, clue, 48, (placement) => {
          placements.push(placement.slice());
          return true;
        });
        if (placements.length === 0) continue;
        // Order placements by agreement with the belief marginals.
        const scored = placements.map((pl) => {
          let score = 0;
          for (let i = 0; i < pl.length; i++) {
            const cell = isRow ? idx * W + i : i * W + idx;
            if (task.grid[cell] !== UNKNOWN) continue;
            let q = p[cell]!;
            if (q < 0.02) q = 0.02;
            else if (q > 0.98) q = 0.98;
            score += pl[i] === FILLED ? Math.log(q) : Math.log(1 - q);
          }
          return { pl, score };
        });
        scored.sort((a, b) => b.score - a.score);
        stack.push({
          kind: 'branch', base: task.grid, cell: -1, order: [], next: 0,
          depth: task.depth, isRow, index: idx,
          placements: scored.map((s) => s.pl),
        });
      } else {
        let best = choice.cell;
        let bestP = choice.cellFrac;
        if (best < 0) {
          // Fall back to the most certain cell from the marginals.
          let bestCert = -1;
          for (let i = 0; i < W * H; i++) {
            if (task.grid[i] !== UNKNOWN) continue;
            const cert = Math.abs(p[i]! - 0.5);
            if (cert > bestCert) {
              bestCert = cert;
              best = i;
              bestP = p[i]!;
            }
          }
        }
        if (best < 0) return false;
        const first = bestP >= 0.5 ? FILLED : EMPTY;
        stack.push({
          kind: 'branch', base: task.grid, cell: best,
          order: [first, 3 - first], next: 0, depth: task.depth,
          isRow: true, index: 0, placements: [],
        });
      }
    }
    return this.solution !== null;
  }

  /** Solve; the answer grid ends up in `solution` (or `grid` when unsolved). */
  solve(): boolean {
    if (this.budget <= 0) return false;
    const rowDirty = new Uint8Array(this.height).fill(1);
    const colDirty = new Uint8Array(this.width).fill(1);
    const st = this.propagate(this.grid, rowDirty, colDirty);
    if (st === 'solved') {
      this.solution = this.grid.slice();
      return true;
    }
    if (st !== 'stuck') return false;
    return this.searchFrom(this.grid);
  }
}

/** Whether a fully known line's block lengths equal its clue. */
function lineMatches(line: Int8Array, clue: Clue): boolean {
  let run = 0;
  let j = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) {
      run++;
    } else if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
      run = 0;
    }
  }
  if (run > 0) {
    if (j >= clue.length || clue[j] !== run) return false;
    j++;
  }
  return j === clue.length;
}

/** One work budget for the whole set, in line solves (deterministic). */
const TOTAL_WORK = 250_000;

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const puzzles: { id: string; puzzle: Puzzle }[] = [];
  for (const id of ids) {
    try {
      puzzles.push({ id, puzzle: parsePuzzle(readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8')) });
    } catch {
      // A broken instance is left unanswered rather than aborting the run.
    }
  }
  const cellsLeft: number[] = new Array(puzzles.length + 1).fill(0);
  for (let i = puzzles.length - 1; i >= 0; i--) {
    cellsLeft[i] = cellsLeft[i + 1]! + puzzles[i]!.puzzle.width * puzzles[i]!.puzzle.height;
  }
  let remaining = TOTAL_WORK;
  for (let i = 0; i < puzzles.length; i++) {
    const { id, puzzle } = puzzles[i]!;
    const cells = puzzle.width * puzzle.height;
    let cap = remaining <= 0
      ? 0
      : Math.min(remaining, Math.max(120_000, Math.floor((remaining * cells) / cellsLeft[i]!)));
    const solver = new Solver(puzzle, cap);
    solver.solve();
    remaining -= solver.work;
    const grid = solver.solution ?? solver.grid;
    const rows: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let line = '';
      for (let x = 0; x < puzzle.width; x++) line += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      rows.push(line);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
