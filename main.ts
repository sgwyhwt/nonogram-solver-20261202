// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
//
// Reads /input/i001..i010/puzzle.txt and writes /output/<id>/solution.txt.
// One deterministic run: no clock, no randomness, no environment input beyond
// the input/output directory locations. Search is cut off by a fixed node
// budget, never by wall time, so two executions write identical bytes.
//
// Method: exact line solving by dynamic programming (for every line, the
// forward/backward placement tables give the cells that are filled or empty
// in *every* placement consistent with what is known), propagated to a
// fixed point over rows and columns, probing (trying each unknown cell
// both ways: a value that contradicts forces the other, and cells forced
// the same way by both trials are forced too), then depth-first search
// that probes the most constrained line at every node and branches on
// the line with the fewest placements, trying each in left-to-right
// order. An unsolved puzzle still gets a well-formed grid
// (unknown cells written as '.'), so the entry always answers every
// instance in the stated format.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? "/input";
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
const INSTANCES = 10;

// Deterministic work budgets (nodes = one recursive search step).
const NODES_PER_PUZZLE = 1000;
const NODES_TOTAL = 8000;
const PROBES_PER_PUZZLE = 12000;
const PROBES_TOTAL = 80000;
const NODE_PROBES_PER_PUZZLE = 8000;
const NODE_PROBES_TOTAL = 60000;
// Most placements a branching line may have before we fall back to
// branching on a single cell instead. Kept small: enumerating (and
// recursing on) thousands of placements per node is what explodes.
const PLACEMENT_CAP = 128;

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split("\n").map((l) => l.trim()).filter((l) => l.length > 0);
  const [w, h] = lines[0].split(/\s+/).map(Number);
  const clueOf = (line: string): Clue => {
    const nums = line.split(/\s+/).map(Number);
    if (nums.length === 1 && nums[0] === 0) return [];
    return nums;
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < h; y++) rows.push(clueOf(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clueOf(lines[1 + h + x]));
  return { width: w, height: h, rows, cols };
}

// Solve one line exactly by DP, reusing caller-owned scratch buffers.
//
// cells: length n, UNKNOWN / FILLED / EMPTY per cell.
// clue: block lengths.
// forced: output, per cell: 0 = not forced, FILLED, EMPTY.
// scratch: preallocated workspace, see LineScratch.
// Returns false when no placement is consistent with the known cells.
class LineScratch {
  f: Uint8Array;
  g: Uint8Array;
  filledOk: Uint8Array;
  emptyOk: Uint8Array;
  badFill: Int32Array;
  badEmpty: Int32Array;
  diff: Int32Array;

  constructor(nMax: number, kMax: number) {
    const w = nMax + 1;
    this.f = new Uint8Array((kMax + 1) * w);
    this.g = new Uint8Array((kMax + 1) * w);
    this.filledOk = new Uint8Array(nMax);
    this.emptyOk = new Uint8Array(nMax);
    this.badFill = new Int32Array(nMax + 1);
    this.badEmpty = new Int32Array(nMax + 1);
    this.diff = new Int32Array(nMax + 1);
  }
}

function lineSolve(
  cells: Int8Array,
  clue: Clue,
  forced: Int8Array,
  s: LineScratch,
): boolean {
  const n = cells.length;
  const k = clue.length;
  const W = n + 1;
  const { f, g, filledOk, emptyOk, badFill, badEmpty, diff } = s;
  for (let j = 0; j < n; j++) {
    filledOk[j] = cells[j] !== EMPTY ? 1 : 0;
    emptyOk[j] = cells[j] !== FILLED ? 1 : 0;
  }
  badFill[0] = 0;
  badEmpty[0] = 0;
  for (let j = 0; j < n; j++) {
    badFill[j + 1] = badFill[j] + (filledOk[j] ? 0 : 1);
    badEmpty[j + 1] = badEmpty[j] + (emptyOk[j] ? 0 : 1);
  }
  const rangeFillOk = (a: number, b: number): boolean => badFill[b] - badFill[a] === 0;
  const rangeEmptyOk = (a: number, b: number): boolean => badEmpty[b] - badEmpty[a] === 0;

  // f[i][j]: first i blocks fit in the first j cells (cells 0..j-1).
  for (let j = 0; j <= n; j++) f[j] = rangeEmptyOk(0, j) ? 1 : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const row = i * W;
    const prev = (i - 1) * W;
    f[row] = 0;
    for (let j = 1; j <= n; j++) {
      let v = 0;
      if (f[row + j - 1] && emptyOk[j - 1]) v = 1;
      // Place block i-1 at [j-b, j-1]: the cell before it (j-b-1) must be
      // the separating gap, and the first i-1 blocks must fit before it.
      else if (j >= b && rangeFillOk(j - b, j)) {
        if (j - b === 0) {
          if (i - 1 === 0) v = 1;
        } else if (emptyOk[j - b - 1] && f[prev + (j - b - 1)]) {
          v = 1;
        }
      }
      f[row + j] = v;
    }
  }
  if (!f[k * W + n]) return false;

  // g[i][j]: blocks i..k-1 fit in cells j..n-1.
  for (let j = 0; j <= n; j++) g[k * W + j] = rangeEmptyOk(j, n) ? 1 : 0;
  for (let i = k - 1; i >= 0; i--) {
    const b = clue[i];
    const row = i * W;
    const next = (i + 1) * W;
    g[row + n] = 0;
    for (let j = n - 1; j >= 0; j--) {
      let v = 0;
      if (emptyOk[j] && g[row + j + 1]) v = 1;
      else if (j + b <= n && rangeFillOk(j, j + b)) {
        // Block i at [j, j+b): when it ends the line there must be no
        // blocks left; otherwise the next cell is the separating gap.
        if (j + b === n) {
          if (g[next + n]) v = 1;
        } else if (emptyOk[j + b] && g[next + j + b + 1]) {
          v = 1;
        }
      }
      g[row + j] = v;
    }
  }

  // A cell can be empty when some split of the blocks leaves it as a gap.
  // A cell can be filled when some block covers it in a feasible placement.
  diff.fill(0, 0, n + 1);
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    const frow = i * W;
    const grow = (i + 1) * W;
    for (let st = 0; st + b <= n; st++) {
      // Prefix: first i blocks before st, with st-1 as the separating gap.
      if (st === 0) {
        if (i !== 0) continue;
      } else if (!(emptyOk[st - 1] && f[frow + st - 1])) {
        continue;
      }
      if (!rangeFillOk(st, st + b)) continue;
      const after = st + b;
      // Suffix: when the block ends the line there must be no blocks
      // left; otherwise the next cell is the separating gap.
      if (after === n) {
        if (!g[grow + n]) continue;
      } else if (!(emptyOk[after] && g[grow + after + 1])) {
        continue;
      }
      diff[st] += 1;
      diff[after] -= 1;
    }
  }
  let cover = 0;
  for (let j = 0; j < n; j++) {
    cover += diff[j];
    const canFill = cover > 0;
    let canEmpty = false;
    if (emptyOk[j]) {
      for (let i = 0; i <= k; i++) {
        if (f[i * W + j] && g[i * W + j + 1]) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    forced[j] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  return true;
}

// Enumerate every placement of a line consistent with its known cells,
// leftmost first, calling fn for each. fn returns true to stop early.
// Each placement is a full assignment (FILLED / EMPTY per cell), passed
// in a reused buffer that fn must not keep. Returns -1 when the count
// exceeds cap, -2 when fn stopped the enumeration early, otherwise the
// number of placements visited.
function forEachPlacement(
  cells: Int8Array,
  clue: Clue,
  cap: number,
  fn: (placement: Int8Array) => boolean,
): number {
  const n = cells.length;
  const k = clue.length;
  const cur = new Int8Array(n).fill(EMPTY);
  let count = 0;
  let stopped = false;
  let over = false;

  const rec = (i: number, pos: number): void => {
    if (stopped || over) return;
    if (i === k) {
      for (let j = pos; j < n; j++) {
        if (cells[j] === FILLED) return;
        cur[j] = EMPTY;
      }
      count++;
      if (count > cap) {
        over = true;
        return;
      }
      if (fn(cur)) stopped = true;
      return;
    }
    const b = clue[i];
    for (let s = pos; s + b <= n; s++) {
      let ok = true;
      for (let j = pos; j < s; j++) {
        if (cells[j] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      for (let j = s; j < s + b; j++) {
        if (cells[j] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      const after = s + b;
      if (after < n && cells[after] === FILLED) continue;
      for (let j = pos; j < s; j++) cur[j] = EMPTY;
      for (let j = s; j < after; j++) cur[j] = FILLED;
      if (after < n) cur[after] = EMPTY;
      rec(i + 1, after + 1);
      if (stopped || over) return;
    }
  };
  rec(0, 0);
  if (over) return -1;
  if (stopped) return -2;
  return count;
}

class Solver {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
  grid: Int8Array;
  nodes = 0;
  budget: number;
  aborted = false;

  // Line-solve scratch.
  lineCells = new Int8Array(128);
  forced = new Int8Array(128);
  scratch: LineScratch;
  cntFilledOk = new Uint8Array(128);
  cntEmptyOk = new Uint8Array(128);
  cntBadFill = new Int32Array(129);
  cntBadEmpty = new Int32Array(129);
  cntTable = new Int32Array(128 * 129);
  queue: number[] = [];
  inQueue: Uint8Array;
  // Deterministic probing budget (attempts = one trial assignment).
  probes = 0;
  probeBudget: number;
  // Attempts spent probing inside search nodes (separate pool).
  nodeProbes = 0;
  nodeProbeBudget: number;
  // Work accounting: line solves performed (deterministic work unit).
  lineSolves = 0;
  // Set when a capped propagate() stopped early (not a contradiction).
  propagateAborted = false;

  constructor(puzzle: Puzzle, budget: number, probeBudget: number, nodeProbeBudget: number) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.grid = new Int8Array(puzzle.width * puzzle.height);
    this.budget = budget;
    this.probeBudget = probeBudget;
    this.nodeProbeBudget = nodeProbeBudget;
    this.inQueue = new Uint8Array(puzzle.width + puzzle.height);
    let kMax = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) kMax = Math.max(kMax, c.length);
    this.scratch = new LineScratch(Math.max(puzzle.width, puzzle.height), kMax);
    const nMax = Math.max(puzzle.width, puzzle.height);
    this.cntTable = new Int32Array((kMax + 1) * (nMax + 1));
  }

  lineIndexRow(y: number): number {
    return y;
  }
  lineIndexCol(x: number): number {
    return this.height + x;
  }

  // Copy a line's cells into this.lineCells; returns its clue and length.
  readLine(line: number): { clue: Clue; n: number } {
    const W = this.width;
    const H = this.height;
    if (line < H) {
      for (let x = 0; x < W; x++) this.lineCells[x] = this.grid[line * W + x];
      return { clue: this.rows[line], n: W };
    }
    const x = line - H;
    for (let y = 0; y < H; y++) this.lineCells[y] = this.grid[y * W + x];
    return { clue: this.cols[x], n: H };
  }

  // Copy a line's cells into scratch, solve it, and apply forced values.
  // Returns false on contradiction. Changed cells enqueue their crossing line.
  solveLineInto(line: number): boolean {
    this.lineSolves++;
    const W = this.width;
    const H = this.height;
    let clue: Clue;
    let n: number;
    if (line < H) {
      clue = this.rows[line];
      n = W;
      for (let x = 0; x < W; x++) this.lineCells[x] = this.grid[line * W + x];
    } else {
      const x = line - H;
      clue = this.cols[x];
      n = H;
      for (let y = 0; y < H; y++) this.lineCells[y] = this.grid[y * W + x];
    }
    if (!lineSolve(this.lineCells.subarray(0, n), clue, this.forced.subarray(0, n), this.scratch)) {
      return false;
    }
    for (let j = 0; j < n; j++) {
      const v = this.forced[j];
      if (v === UNKNOWN) continue;
      let idx: number;
      let cross: number;
      if (line < H) {
        idx = line * W + j;
        cross = this.lineIndexCol(j);
      } else {
        idx = j * W + (line - H);
        cross = this.lineIndexRow(j);
      }
      if (this.grid[idx] === UNKNOWN) {
        this.grid[idx] = v;
        if (!this.inQueue[cross]) {
          this.inQueue[cross] = 1;
          this.queue.push(cross);
        }
      } else if (this.grid[idx] !== v) {
        return false;
      }
    }
    return true;
  }

  // Propagate forced cells from the seed lines to a fixed point.
  // With cap > 0, stops after that many line solves and reports it via
  // propagateAborted (a stop is not a contradiction: the grid is left
  // partially propagated and the caller must restore a snapshot).
  propagate(seeds: number[], cap = 0): boolean {
    this.queue.length = 0;
    this.inQueue.fill(0);
    this.propagateAborted = false;
    const startSolves = this.lineSolves;
    for (const s of seeds) {
      if (!this.inQueue[s]) {
        this.inQueue[s] = 1;
        this.queue.push(s);
      }
    }
    let head = 0;
    while (head < this.queue.length) {
      if (cap > 0 && this.lineSolves - startSolves > cap) {
        this.propagateAborted = true;
        return false;
      }
      const line = this.queue[head++];
      this.inQueue[line] = 0;
      if (!this.solveLineInto(line)) return false;
    }
    return true;
  }

  allLines(): number[] {
    const out: number[] = [];
    for (let i = 0; i < this.width + this.height; i++) out.push(i);
    return out;
  }

  isSolved(): boolean {
    for (let i = 0; i < this.grid.length; i++) {
      if (this.grid[i] === UNKNOWN) return false;
    }
    return true;
  }

  unknownCountLine(line: number): number {
    const W = this.width;
    const H = this.height;
    let c = 0;
    if (line < H) {
      for (let x = 0; x < W; x++) if (this.grid[line * W + x] === UNKNOWN) c++;
    } else {
      const x = line - H;
      for (let y = 0; y < H; y++) if (this.grid[y * W + x] === UNKNOWN) c++;
    }
    return c;
  }

  // Apply a full placement to a line; returns the crossing lines whose
  // cells changed, for re-propagation.
  applyPlacement(line: number, placement: Int8Array): number[] {
    const W = this.width;
    const H = this.height;
    const changed: number[] = [];
    if (line < H) {
      for (let x = 0; x < W; x++) {
        const idx = line * W + x;
        if (this.grid[idx] === UNKNOWN) {
          this.grid[idx] = placement[x];
          changed.push(this.lineIndexCol(x));
        }
      }
    } else {
      const x = line - H;
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        if (this.grid[idx] === UNKNOWN) {
          this.grid[idx] = placement[y];
          changed.push(this.lineIndexRow(y));
        }
      }
    }
    return changed;
  }

  // Probe the unknown cells of the most constrained line (fewest
  // unknowns), one pass: a value that contradicts forces the other, and
  // cells forced the same way by both trials are forced too. Returns
  // false on contradiction. Bounded by the node-probing attempt pool.
  probeBranchLine(): boolean {
    if (this.nodeProbes >= this.nodeProbeBudget) return true;
    const total = this.width + this.height;
    let best = -1;
    let bestCount = Infinity;
    for (let line = 0; line < total; line++) {
      const c = this.unknownCountLine(line);
      if (c > 0 && c < bestCount) {
        bestCount = c;
        best = line;
        if (c === 1) break;
      }
    }
    if (best < 0) return true;
    const { clue, n } = this.readLine(best);
    // Copy: readLine uses shared scratch that propagate() clobbers.
    const cells = this.lineCells.slice(0, n);
    // Probe only a few cells per node: the line can hold many unknowns.
    // Each trial propagation is capped in line solves, so one node can
    // never burn much work on probing.
    const callStartSolves = this.lineSolves;
    let probedCells = 0;
    for (let j = 0; j < n; j++) {
      if (cells[j] !== UNKNOWN) continue;
      if (probedCells >= 8) break;
      if (this.lineSolves - callStartSolves > 400) break;
      probedCells++;
      if (this.nodeProbes >= this.nodeProbeBudget) return true;
      const idx =
        best < this.height ? best * this.width + j : j * this.width + (best - this.height);
      const seeds = [
        this.lineIndexRow(best < this.height ? best : j),
        this.lineIndexCol(best < this.height ? j : best - this.height),
      ];
      const grids: (Int8Array | null)[] = [null, null];
      const bad: boolean[] = [false, false];
      let solved = false;
      for (let t = 0; t < 2; t++) {
        if (this.nodeProbes >= this.nodeProbeBudget) return true;
        this.nodeProbes++;
        const snapshot = this.grid.slice();
        this.grid[idx] = t === 0 ? FILLED : EMPTY;
        const ok = this.propagate(seeds, 150);
        if (this.propagateAborted) {
          // Trial ran out of work: no information, stop probing here.
          this.grid.set(snapshot);
          return true;
        }
        if (!ok) {
          bad[t] = true;
          this.grid.set(snapshot);
        } else if (this.isSolved()) {
          solved = true;
          break;
        } else {
          grids[t] = this.grid.slice();
          this.grid.set(snapshot);
        }
      }
      if (solved) return true;
      if (bad[0] && bad[1]) return false;
      if (bad[0] || bad[1]) {
        this.grid[idx] = bad[0] ? EMPTY : FILLED;
        if (!this.propagate(seeds)) return false;
        continue;
      }
      if (grids[0] === null || grids[1] === null) return true;
      const ga = grids[0];
      const gb = grids[1];
      const changedSeeds: number[] = [];
      const seen = new Uint8Array(this.width + this.height);
      for (let m = 0; m < this.grid.length; m++) {
        if (this.grid[m] === UNKNOWN && ga[m] !== UNKNOWN && ga[m] === gb[m]) {
          this.grid[m] = ga[m];
          const cy = Math.floor(m / this.width);
          const cx = m % this.width;
          const r = this.lineIndexRow(cy);
          const c = this.lineIndexCol(cx);
          if (!seen[r]) {
            seen[r] = 1;
            changedSeeds.push(r);
          }
          if (!seen[c]) {
            seen[c] = 1;
            changedSeeds.push(c);
          }
        }
      }
      if (changedSeeds.length > 0) {
        if (!this.propagate(changedSeeds)) return false;
      }
    }
    return true;
  }

  search(): boolean {
    if (this.aborted) return false;
    if (this.isSolved()) return true;
    this.nodes++;
    if (this.nodes > this.budget) {
      this.aborted = true;
      return false;
    }
    if (!this.probeBranchLine()) return false;
    if (this.isSolved()) return true;
    // Branch on the line with the fewest placements (counted with a cap,
    // among lines with at most 32 unknowns); tie-break by fewer unknowns.
    let best = -1;
    let bestPlacements = Infinity;
    let bestUnknowns = Infinity;
    const total = this.width + this.height;
    for (let line = 0; line < total; line++) {
      const u = this.unknownCountLine(line);
      if (u === 0 || u > 32) continue;
      const { clue, n } = this.readLine(line);
      const c = this.countPlacements(this.lineCells.subarray(0, n), clue, PLACEMENT_CAP);
      if (c < bestPlacements || (c === bestPlacements && u < bestUnknowns)) {
        bestPlacements = c;
        bestUnknowns = u;
        best = line;
      }
    }
    if (best < 0) {
      let bc = Infinity;
      for (let line = 0; line < total; line++) {
        const c = this.unknownCountLine(line);
        if (c > 0 && c < bc) {
          bc = c;
          best = line;
        }
      }
      if (best < 0) return true;
    }

    const { clue, n } = this.readLine(best);
    // Copy: readLine uses shared scratch that propagate() clobbers.
    const cells = this.lineCells.slice(0, n);
    const snapshot = this.grid.slice();
    // Count placements first (cheap DP): only enumerate when the line
    // has few placements; otherwise branch on a single cell.
    const placementCount = this.countPlacements(cells, clue, PLACEMENT_CAP);
    if (placementCount > 0 && placementCount <= PLACEMENT_CAP) {
      const tried = forEachPlacement(cells, clue, PLACEMENT_CAP, (p) => {
        this.grid.set(snapshot);
        const changed = this.applyPlacement(best, p);
        if (this.propagate(changed) && this.search()) return true;
        if (this.aborted) return true;
        return false;
      });
      if (this.aborted) {
        this.grid.set(snapshot);
        return false;
      }
      if (tried === -2) {
        // A placement led to a solution; the grid already holds it.
        return true;
      }
      if (tried >= 0) {
        this.grid.set(snapshot);
        return false;
      }
    }

    // Too many placements: branch on the line's first unknown cell.
    let cell = -1;
    for (let j = 0; j < n; j++) {
      if (cells[j] === UNKNOWN) {
        cell = j;
        break;
      }
    }
    if (cell < 0) return false;
    for (const v of [FILLED, EMPTY]) {
      this.grid.set(snapshot);
      let idx: number;
      let cross: number;
      if (best < this.height) {
        idx = best * this.width + cell;
        cross = this.lineIndexCol(cell);
      } else {
        idx = cell * this.width + (best - this.height);
        cross = this.lineIndexRow(cell);
      }
      this.grid[idx] = v;
      if (this.propagate([cross]) && this.search()) return true;
      if (this.aborted) {
        this.grid.set(snapshot);
        return false;
      }
    }
    this.grid.set(snapshot);
    return false;
  }

  // Count placements of a line, capped at cap+1. O(k*n).
  countPlacements(cells: Int8Array, clue: Clue, cap: number): number {
    const n = cells.length;
    const k = clue.length;
    const W = n + 1;
    const CAP = cap + 1;
    const filledOk = this.cntFilledOk;
    const emptyOk = this.cntEmptyOk;
    const badFill = this.cntBadFill;
    const badEmpty = this.cntBadEmpty;
    const cnt = this.cntTable;
    for (let j = 0; j < n; j++) {
      filledOk[j] = cells[j] !== EMPTY ? 1 : 0;
      emptyOk[j] = cells[j] !== FILLED ? 1 : 0;
    }
    badFill[0] = 0;
    badEmpty[0] = 0;
    for (let j = 0; j < n; j++) {
      badFill[j + 1] = badFill[j] + (filledOk[j] ? 0 : 1);
      badEmpty[j + 1] = badEmpty[j] + (emptyOk[j] ? 0 : 1);
    }
    const rangeFillOk = (a: number, b: number): boolean => badFill[b] - badFill[a] === 0;
    const rangeEmptyOk = (a: number, b: number): boolean => badEmpty[b] - badEmpty[a] === 0;
    for (let j = 0; j <= n; j++) cnt[j] = rangeEmptyOk(0, j) ? 1 : 0;
    for (let i = 1; i <= k; i++) {
      const b = clue[i - 1];
      const row = i * W;
      const prev = (i - 1) * W;
      cnt[row] = 0;
      for (let j = 1; j <= n; j++) {
        let v = emptyOk[j - 1] ? cnt[row + j - 1] : 0;
        if (j >= b && rangeFillOk(j - b, j)) {
          let pre = 0;
          if (j - b === 0) pre = i - 1 === 0 ? 1 : 0;
          else if (emptyOk[j - b - 1]) pre = cnt[prev + (j - b - 1)];
          v += pre;
        }
        cnt[row + j] = v > CAP ? CAP : v;
      }
    }
    return cnt[k * W + n];
  }

  // Trial-and-error on single cells: for each unknown cell, try both
  // values with propagation. A value that contradicts forces the other,
  // and a cell forced to the same value by both trials is forced too
  // ("common consequences"). Returns false when the puzzle is unsolvable
  // from this state, and leaves a solved grid in place when a trial
  // solves it outright.
  probe(): boolean {
    let progress = true;
    while (progress) {
      progress = false;
      for (let idx = 0; idx < this.grid.length; idx++) {
        if (this.grid[idx] !== UNKNOWN) continue;
        if (this.probes >= this.probeBudget) return true;
        const y = Math.floor(idx / this.width);
        const x = idx % this.width;
        const seeds = [this.lineIndexRow(y), this.lineIndexCol(x)];
        const grids: (Int8Array | null)[] = [null, null];
        const bad: boolean[] = [false, false];
        let solved = false;
        for (let t = 0; t < 2; t++) {
          if (this.probes >= this.probeBudget) return true;
          this.probes++;
          const snapshot = this.grid.slice();
          this.grid[idx] = t === 0 ? FILLED : EMPTY;
          const ok = this.propagate(seeds);
          if (!ok) {
            bad[t] = true;
            this.grid.set(snapshot);
          } else if (this.isSolved()) {
            solved = true;
            break;
          } else {
            grids[t] = this.grid.slice();
            this.grid.set(snapshot);
          }
        }
        if (solved) return true;
        if (bad[0] && bad[1]) return false;
        if (bad[0] || bad[1]) {
          this.grid[idx] = bad[0] ? EMPTY : FILLED;
          if (!this.propagate(seeds)) return false;
          progress = true;
          continue;
        }
        if (grids[0] === null || grids[1] === null) return true;
        const ga = grids[0];
        const gb = grids[1];
        const changedSeeds: number[] = [];
        const seen = new Uint8Array(this.width + this.height);
        for (let j = 0; j < this.grid.length; j++) {
          if (this.grid[j] === UNKNOWN && ga[j] !== UNKNOWN && ga[j] === gb[j]) {
            this.grid[j] = ga[j];
            const cy = Math.floor(j / this.width);
            const cx = j % this.width;
            const r = this.lineIndexRow(cy);
            const c = this.lineIndexCol(cx);
            if (!seen[r]) {
              seen[r] = 1;
              changedSeeds.push(r);
            }
            if (!seen[c]) {
              seen[c] = 1;
              changedSeeds.push(c);
            }
          }
        }
        if (changedSeeds.length > 0) {
          if (!this.propagate(changedSeeds)) return false;
          progress = true;
        }
      }
    }
    return true;
  }

  solve(): boolean {
    if (!this.propagate(this.allLines())) return false;
    if (this.isSolved()) return true;
    if (!this.probe()) return false;
    if (this.isSolved()) return true;
    return this.search();
  }

  toText(): string {
    const W = this.width;
    const H = this.height;
    const out: string[] = [];
    for (let y = 0; y < H; y++) {
      let row = "";
      for (let x = 0; x < W; x++) {
        row += this.grid[y * W + x] === FILLED ? "#" : ".";
      }
      out.push(row);
    }
    return out.join("\n") + "\n";
  }
}

function idOf(k: number): string {
  return "i" + String(k + 1).padStart(3, "0");
}

function main(): void {
  let nodesLeft = NODES_TOTAL;
  let probesLeft = PROBES_TOTAL;
  let nodeProbesLeft = NODE_PROBES_TOTAL;
  for (let k = 0; k < INSTANCES; k++) {
    const id = idOf(k);
    const inFile = join(INPUT_DIR, id, "puzzle.txt");
    const outDir = join(OUTPUT_DIR, id);
    mkdirSync(outDir, { recursive: true });
    const outFile = join(outDir, "solution.txt");
    if (!existsSync(inFile)) continue;
    const puzzle = parsePuzzle(readFileSync(inFile, "utf8"));
    // Work budgets by size: large random grids resist line solving and
    // probing, so they get small budgets and fail fast instead of eating
    // the set's one wall budget; small and medium grids get full budgets.
    const big = puzzle.width * puzzle.height > 3000;
    const budget = Math.min(big ? 300 : NODES_PER_PUZZLE, nodesLeft);
    const probeBudget = Math.min(big ? 3000 : PROBES_PER_PUZZLE, probesLeft);
    const nodeProbeBudget = Math.min(big ? 2000 : NODE_PROBES_PER_PUZZLE, nodeProbesLeft);
    const solver = new Solver(puzzle, budget, probeBudget, nodeProbeBudget);
    solver.solve();
    nodesLeft -= solver.nodes;
    if (nodesLeft < 0) nodesLeft = 0;
    probesLeft -= solver.probes;
    if (probesLeft < 0) probesLeft = 0;
    nodeProbesLeft -= solver.nodeProbes;
    if (nodeProbesLeft < 0) nodeProbesLeft = 0;
    writeFileSync(outFile, solver.toText(), "utf8");
  }
}

main();
